from __future__ import annotations
import json
import psycopg
from src.common.config import settings


def run_reconciliation(
    conn: psycopg.Connection, txn_ids: list[str] | None = None
) -> dict[str, int]:
    """Audit double-entry balance, hold release after settlement, and auth-vs-settled amounts."""
    filter_clause = "WHERE txn_id = ANY(%s::uuid[])" if txn_ids else ""
    params = (txn_ids,) if txn_ids else ()

    with conn.transaction():
        with conn.cursor() as cur:
            # 1. Double-entry invariant: SUM(DEBIT) == SUM(CREDIT) per (txn_id, entry_type)
            cur.execute(
                f"""
                SELECT txn_id, entry_type,
                       SUM(CASE WHEN direction='DEBIT' THEN amount_cents ELSE 0 END) AS debits,
                       SUM(CASE WHEN direction='CREDIT' THEN amount_cents ELSE 0 END) AS credits
                FROM ledger_entries
                {filter_clause}
                GROUP BY txn_id, entry_type
                HAVING SUM(CASE WHEN direction='DEBIT' THEN amount_cents ELSE 0 END)
                    <> SUM(CASE WHEN direction='CREDIT' THEN amount_cents ELSE 0 END)
                """,
                params,
            )
            unbalanced = cur.fetchall()
            for txn_id, entry_type, debits, credits in unbalanced:
                cur.execute(
                    """
                    INSERT INTO reconciliation_discrepancies (
                        txn_id, discrepancy_type, authorized_cents, settled_cents, details
                    ) VALUES (%s, 'UNBALANCED_DOUBLE_ENTRY', %s, %s, %s::jsonb)
                    ON CONFLICT (txn_id, discrepancy_type) WHERE resolved = FALSE DO NOTHING
                    """,
                    (str(txn_id), debits, credits, json.dumps({"entry_type": entry_type})),
                )

            # 2. Authorized vs. Settled amount comparison
            cur.execute(
                f"""
                WITH auths AS (
                    SELECT txn_id, SUM(amount_cents) AS auth_cents
                    FROM ledger_entries
                    WHERE entry_type = 'AUTH_HOLD' AND direction = 'DEBIT'
                      {"AND txn_id = ANY(%s::uuid[])" if txn_ids else ""}
                    GROUP BY txn_id
                ),
                settles AS (
                    SELECT txn_id, SUM(amount_cents) AS settled_cents
                    FROM ledger_entries
                    WHERE entry_type = 'SETTLEMENT' AND direction = 'CREDIT'
                      {"AND txn_id = ANY(%s::uuid[])" if txn_ids else ""}
                    GROUP BY txn_id
                )
                SELECT COALESCE(a.txn_id, s.txn_id) AS txn_id, a.auth_cents, s.settled_cents
                FROM auths a FULL OUTER JOIN settles s ON a.txn_id = s.txn_id
                WHERE (a.auth_cents IS NULL AND s.settled_cents IS NOT NULL)
                   OR (a.auth_cents IS NOT NULL AND s.settled_cents IS NOT NULL AND a.auth_cents <> s.settled_cents)
                """,
                (txn_ids, txn_ids) if txn_ids else (),
            )
            mismatches = cur.fetchall()
            amt_mismatch_cnt, orphan_settle_cnt = 0, 0
            for txn_id, auth_cents, settled_cents in mismatches:
                if auth_cents is None:
                    dtype = "SETTLEMENT_WITHOUT_AUTH"
                    orphan_settle_cnt += 1
                else:
                    dtype = "AMOUNT_MISMATCH"
                    amt_mismatch_cnt += 1
                cur.execute(
                    """
                    INSERT INTO reconciliation_discrepancies (
                        txn_id, discrepancy_type, authorized_cents, settled_cents
                    ) VALUES (%s, %s, %s, %s)
                    ON CONFLICT (txn_id, discrepancy_type) WHERE resolved = FALSE DO NOTHING
                    """,
                    (str(txn_id), dtype, auth_cents, settled_cents),
                )

            # 3. Verify settled transactions have net zero remaining AUTH_HOLD balance
            cur.execute(
                f"""
                WITH settled_txns AS (
                    SELECT DISTINCT txn_id
                    FROM ledger_entries
                    WHERE entry_type = 'SETTLEMENT'
                      {"AND txn_id = ANY(%s::uuid[])" if txn_ids else ""}
                ),
                hold_net AS (
                    SELECT l.txn_id,
                           SUM(
                               CASE
                                   WHEN l.entry_type = 'AUTH_HOLD' AND l.direction = 'DEBIT' THEN l.amount_cents
                                   WHEN l.entry_type = 'AUTH_RELEASE' AND l.direction = 'CREDIT' THEN -l.amount_cents
                                   ELSE 0
                               END
                           ) AS remaining_hold_cents
                    FROM ledger_entries l
                    JOIN settled_txns s ON s.txn_id = l.txn_id
                    WHERE l.entry_type IN ('AUTH_HOLD', 'AUTH_RELEASE')
                    GROUP BY l.txn_id
                )
                SELECT txn_id, remaining_hold_cents
                FROM hold_net
                WHERE remaining_hold_cents <> 0
                """,
                params,
            )
            unreleased = cur.fetchall()
            for txn_id, rem_cents in unreleased:
                cur.execute(
                    """
                    INSERT INTO reconciliation_discrepancies (
                        txn_id, discrepancy_type, authorized_cents, settled_cents
                    ) VALUES (%s, 'UNRELEASED_HOLD_AFTER_SETTLEMENT', %s, 0)
                    ON CONFLICT (txn_id, discrepancy_type) WHERE resolved = FALSE DO NOTHING
                    """,
                    (str(txn_id), rem_cents),
                )

    return {
        "unbalanced_double_entry": len(unbalanced),
        "amount_mismatches": amt_mismatch_cnt,
        "settlement_without_auth": orphan_settle_cnt,
        "unreleased_holds": len(unreleased),
    }


if __name__ == "__main__":
    with psycopg.connect(settings.postgres_dsn) as conn:
        print("[reconciler] report:", run_reconciliation(conn))
