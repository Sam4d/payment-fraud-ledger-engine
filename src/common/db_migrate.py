from __future__ import annotations

from pathlib import Path

import psycopg

from src.common.config import settings


def patch_init_sql(sql_path: Path = Path("infra/postgres/init/01_schema.sql")) -> None:
    if not sql_path.exists():
        return
    txt = sql_path.read_text(encoding="utf-8")
    if "'AUTH_HOLD'" in txt and "'AUTH_RELEASE'" not in txt:
        txt = txt.replace("'AUTH_HOLD'", "'AUTH_HOLD', 'AUTH_RELEASE'")
    if "UNRELEASED_HOLD_AFTER_SETTLEMENT" not in txt and "'AMOUNT_MISMATCH'" in txt:
        txt = txt.replace(
            "'AMOUNT_MISMATCH'",
            "'AMOUNT_MISMATCH', 'UNRELEASED_HOLD_AFTER_SETTLEMENT'",
        )
    if "uq_outbox_aggregate_topic" not in txt:
        txt += (
            "\nCREATE UNIQUE INDEX IF NOT EXISTS uq_outbox_aggregate_topic "
            "ON outbox_events (aggregate_id, topic);\n"
        )
    sql_path.write_text(txt, encoding="utf-8")


def migrate_live_db(dsn: str | None = None) -> None:
    target_dsn = dsn or settings.postgres_dsn
    with psycopg.connect(target_dsn) as conn:
        with conn.cursor() as cur:
            # 1. Widen entry_type check constraint on ledger_entries if present
            cur.execute(
                """
                SELECT con.conname
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.conrelid
                WHERE rel.relname = 'ledger_entries'
                  AND con.contype = 'c'
                  AND pg_get_constraintdef(con.oid) ILIKE '%entry_type%'
                """
            )
            for (conname,) in cur.fetchall():
                cur.execute(f'ALTER TABLE ledger_entries DROP CONSTRAINT IF EXISTS "{conname}"')
            cur.execute(
                """
                ALTER TABLE ledger_entries
                ADD CONSTRAINT chk_ledger_entry_type
                CHECK (entry_type IN ('AUTH_HOLD', 'AUTH_RELEASE', 'SETTLEMENT', 'CHARGEBACK', 'CHARGEBACK_FEE'))
                """
            )

            # 2. Widen discrepancy_type check constraint if present
            cur.execute(
                """
                SELECT con.conname
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.conrelid
                WHERE rel.relname = 'reconciliation_discrepancies'
                  AND con.contype = 'c'
                  AND pg_get_constraintdef(con.oid) ILIKE '%discrepancy_type%'
                """
            )
            for (conname,) in cur.fetchall():
                cur.execute(
                    f'ALTER TABLE reconciliation_discrepancies DROP CONSTRAINT IF EXISTS "{conname}"'
                )

            cur.execute(
                """
                ALTER TABLE reconciliation_discrepancies
                ADD CONSTRAINT chk_discrepancy_type
                CHECK (discrepancy_type IN (
                    'UNBALANCED_DOUBLE_ENTRY', 'AMOUNT_MISMATCH', 'EXPIRED_AUTH_HOLD',
                    'SETTLEMENT_WITHOUT_AUTH', 'UNRELEASED_HOLD_AFTER_SETTLEMENT'
                ))
                """
            )

            # 3. Deduplicate any historic duplicate outbox rows, then enforce unique index
            cur.execute(
                """
                DELETE FROM outbox_events a
                USING outbox_events b
                WHERE a.ctid > b.ctid
                  AND a.aggregate_id = b.aggregate_id
                  AND a.topic = b.topic
                """
            )
            cur.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_outbox_aggregate_topic
                ON outbox_events (aggregate_id, topic)
                """
            )


if __name__ == "__main__":
    patch_init_sql()
    migrate_live_db()
    print("Schema SQL and live PostgreSQL database migrated.")
