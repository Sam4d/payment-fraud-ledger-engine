"""Deterministic 90-day synthetic payment generator with 1:400 fraud & 30-day chargeback lag."""

from __future__ import annotations

import argparse
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

MS_PER_MIN = 60_000
MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000

# Common MCCs: groceries, dining, fuel, retail, travel, electronics, digital goods, crypto/wire
NORMAL_MCCS = np.array(["5411", "5812", "5541", "5311", "4111", "5912", "5732", "5816"])
NORMAL_MCC_PROBS = np.array([0.24, 0.20, 0.14, 0.14, 0.08, 0.08, 0.07, 0.05])

HIGH_RISK_MCCS_PRE_DRIFT = np.array(["5732", "5816", "6051", "7995"])   # electronics, digital, crypto, gaming
HIGH_RISK_MCCS_POST_DRIFT = np.array(["4829", "5967", "5944", "6051"])  # wire transfer, direct mktg, jewelry, crypto


def generate_dataset(
    n_txns: int = 600_000,
    n_days: int = 90,
    n_cards: int = 25_000,
    n_merchants: int = 2_500,
    fraud_rate: float = 0.0025,
    seed: int = 42,
    output_path: Path = Path("data/transactions_90d.parquet"),
) -> pd.DataFrame:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Anchor timeline: 90-day window ending 2026-10-01 UTC
    end_ts_ms = int(pd.Timestamp("2026-10-01T00:00:00Z").timestamp() * 1000)
    start_ts_ms = end_ts_ms - n_days * MS_PER_DAY
    drift_ts_ms = start_ts_ms + 75 * MS_PER_DAY  # Days 76-90 have concept drift

    card_pool = np.array([f"card_{i:06d}" for i in range(n_cards)])
    merchant_pool = np.array([f"merch_{i:05d}" for i in range(n_merchants)])

    # Zipfian weights for realistic hot cards and hot merchants
    card_weights = 1.0 / np.power(np.arange(1, n_cards + 1), 0.72)
    card_weights /= card_weights.sum()
    merchant_weights = 1.0 / np.power(np.arange(1, n_merchants + 1), 0.85)
    merchant_weights /= merchant_weights.sum()

    # Per-card baseline spend (log-normal mean in cents, ~$15 to ~$180)
    card_base_log_amt = rng.normal(loc=8.2, scale=0.65, size=n_cards)

    n_fraud_target = int(round(n_txns * fraud_rate))
    n_legit = n_txns - n_fraud_target

    # --- 1. Legitimate Transactions (vectorized) ---
    legit_card_idx = rng.choice(n_cards, size=n_legit, p=card_weights)
    legit_merch_idx = rng.choice(n_merchants, size=n_legit, p=merchant_weights)

    # Uniform days + diurnal hour-of-day pattern (busier daytime, quieter 2am-5am)
    legit_days = rng.integers(0, n_days, size=n_legit)
    hour_probs = np.array([
        0.015, 0.010, 0.008, 0.008, 0.010, 0.018,
        0.032, 0.048, 0.058, 0.062, 0.064, 0.068,
        0.072, 0.068, 0.064, 0.062, 0.064, 0.068,
        0.066, 0.058, 0.048, 0.038, 0.028, 0.023,
    ])
    hour_probs /= hour_probs.sum()
    legit_hours = rng.choice(24, size=n_legit, p=hour_probs)
    legit_sub_hour_ms = rng.integers(0, MS_PER_HOUR, size=n_legit)
    legit_ts_ms = start_ts_ms + legit_days * MS_PER_DAY + legit_hours * MS_PER_HOUR + legit_sub_hour_ms

    legit_amts = np.exp(card_base_log_amt[legit_card_idx] + rng.normal(0.0, 0.45, size=n_legit))
    legit_amts = np.clip(legit_amts, 100, 250_000).astype(np.int64)

    legit_mccs = rng.choice(NORMAL_MCCS, size=n_legit, p=NORMAL_MCC_PROBS)
    legit_cp = rng.random(n_legit) < 0.62
    legit_country = np.where(rng.random(n_legit) < 0.965, "US", rng.choice(["CA", "GB", "MX", "DE"], size=n_legit))

    legit_df = pd.DataFrame({
        "card_token": card_pool[legit_card_idx],
        "merchant_id": merchant_pool[legit_merch_idx],
        "mcc": legit_mccs,
        "amount_cents": legit_amts,
        "currency": "USD",
        "card_present": legit_cp,
        "country_code": legit_country,
        "event_ts_ms": legit_ts_ms.astype(np.int64),
        "is_fraud": np.zeros(n_legit, dtype=np.int8),
        "fraud_archetype": "none",
    })

    # --- 2. Fraud Archetypes (1:400 total) ---
    fraud_rows: list[dict] = []

    # Archetype A (45%): Card-testing velocity bursts (4-8 rapid txns in < 3 mins)
    n_card_test = int(n_fraud_target * 0.45)
    created = 0
    while created < n_card_test:
        burst_len = int(min(rng.integers(4, 9), n_card_test - created))
        c_idx = int(rng.integers(0, n_cards))
        base_ts = int(rng.integers(start_ts_ms + MS_PER_DAY, end_ts_ms - MS_PER_HOUR))
        is_drifted = base_ts >= drift_ts_ms
        m_choices = HIGH_RISK_MCCS_POST_DRIFT if is_drifted else HIGH_RISK_MCCS_PRE_DRIFT

        for step in range(burst_len):
            ts = base_ts + step * int(rng.integers(4_000, 25_000))
            # Drift shifts card-testing amounts from $1-$15 up to $25-$95
            amt = int(rng.integers(2_500, 9_500)) if is_drifted else int(rng.integers(100, 1_500))
            fraud_rows.append({
                "card_token": card_pool[c_idx],
                "merchant_id": merchant_pool[int(rng.integers(0, n_merchants))],
                "mcc": str(rng.choice(m_choices)),
                "amount_cents": amt,
                "currency": "USD",
                "card_present": False,
                "country_code": str(rng.choice(["US", "RO", "NG", "RU", "BR"], p=[0.40, 0.15, 0.15, 0.15, 0.15])),
                "event_ts_ms": ts,
                "is_fraud": 1,
                "fraud_archetype": "card_testing",
            })
        created += burst_len

    # Archetype B (35%): Account takeover (large ticket spike, CNP, cross-border/high-risk MCC)
    n_ato = int(n_fraud_target * 0.35)
    for _ in range(n_ato):
        c_idx = int(rng.integers(0, n_cards))
        ts = int(rng.integers(start_ts_ms + MS_PER_DAY, end_ts_ms - MS_PER_HOUR))
        is_drifted = ts >= drift_ts_ms
        m_choices = HIGH_RISK_MCCS_POST_DRIFT if is_drifted else HIGH_RISK_MCCS_PRE_DRIFT
        base_spend = np.exp(card_base_log_amt[c_idx])
        amt = int(np.clip(base_spend * rng.uniform(5.0, 16.0), 15_000, 450_000))
        fraud_rows.append({
            "card_token": card_pool[c_idx],
            "merchant_id": merchant_pool[int(rng.integers(0, n_merchants))],
            "mcc": str(rng.choice(m_choices)),
            "amount_cents": amt,
            "currency": "USD",
            "card_present": False,
            "country_code": str(rng.choice(["US", "GB", "NG", "RU", "CN"], p=[0.30, 0.15, 0.20, 0.20, 0.15])),
            "event_ts_ms": ts,
            "is_fraud": 1,
            "fraud_archetype": "account_takeover",
        })

    # Archetype C (20%): Compromised merchant ring (burst of distinct cards hitting 1 merchant in < 6h)
    n_ring = n_fraud_target - len(fraud_rows)
    created = 0
    while created < n_ring:
        ring_len = int(min(rng.integers(8, 18), n_ring - created))
        m_idx = int(rng.integers(n_merchants // 2, n_merchants))  # normally quiet merchant suddenly spikes
        base_ts = int(rng.integers(start_ts_ms + MS_PER_DAY, end_ts_ms - 6 * MS_PER_HOUR))
        is_drifted = base_ts >= drift_ts_ms
        mcc = str(rng.choice(HIGH_RISK_MCCS_POST_DRIFT if is_drifted else HIGH_RISK_MCCS_PRE_DRIFT))
        for _ in range(ring_len):
            ts = base_ts + int(rng.integers(0, 6 * MS_PER_HOUR))
            fraud_rows.append({
                "card_token": card_pool[int(rng.integers(0, n_cards))],
                "merchant_id": merchant_pool[m_idx],
                "mcc": mcc,
                "amount_cents": int(rng.integers(8_000, 95_000)),
                "currency": "USD",
                "card_present": False,
                "country_code": str(rng.choice(["US", "CA", "GB", "BR"], p=[0.55, 0.15, 0.15, 0.15])),
                "event_ts_ms": ts,
                "is_fraud": 1,
                "fraud_archetype": "merchant_ring",
            })
        created += ring_len

    fraud_df = pd.DataFrame(fraud_rows)
    fraud_df["is_fraud"] = fraud_df["is_fraud"].astype(np.int8)
    fraud_df["amount_cents"] = fraud_df["amount_cents"].astype(np.int64)
    fraud_df["event_ts_ms"] = fraud_df["event_ts_ms"].astype(np.int64)

    # --- 3. Merge, Sort Chronologically & Assign UUIDs + 30-Day Chargeback Lag ---
    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df.sort_values("event_ts_ms", kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Deterministic UUIDs
    raw_bytes = rng.bytes(16 * len(df))
    df.insert(0, "txn_id", [str(uuid.UUID(bytes=raw_bytes[i * 16 : (i + 1) * 16], version=4)) for i in range(len(df))])

    # Right-skewed chargeback maturation lag: median ~14 days, P95 ~30 days
    fraud_mask = df["is_fraud"] == 1
    n_fraud = int(fraud_mask.sum())
    lag_days = np.clip(rng.gamma(shape=3.8, scale=4.1, size=n_fraud), 1.0, 45.0)
    lag_ms = (lag_days * MS_PER_DAY).astype(np.int64)

    df["chargeback_ts_ms"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[fraud_mask, "chargeback_ts_ms"] = df.loc[fraud_mask, "event_ts_ms"].to_numpy() + lag_ms
    df["day_index"] = ((df["event_ts_ms"] - start_ts_ms) // MS_PER_DAY).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression="snappy")

    elapsed = time.perf_counter() - t0
    actual_rate = n_fraud / len(df)
    print(f"Generated {len(df):,} transactions in {elapsed:.2f}s -> {output_path}")
    print(f"Fraud count: {n_fraud:,} ({actual_rate:.4%}, ratio ~ 1:{int(round(1/actual_rate))})")
    print("Archetypes:", df.loc[fraud_mask, "fraud_archetype"].value_counts().to_dict())
    print(
        f"Chargeback lag (days): median={np.median(lag_days):.1f}d, "
        f"P90={np.percentile(lag_days, 90):.1f}d, P95={np.percentile(lag_days, 95):.1f}d"
    )
    pre_ct = df[(df["fraud_archetype"] == "card_testing") & (df["day_index"] < 75)]["amount_cents"].mean()
    post_ct = df[(df["fraud_archetype"] == "card_testing") & (df["day_index"] >= 75)]["amount_cents"].mean()
    print(f"Drift check (card_testing mean amount): Days 0-74=${pre_ct/100:.2f} -> Days 75-89=${post_ct/100:.2f}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-txns", type=int, default=600_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/transactions_90d.parquet"))
    args = parser.parse_args()
    generate_dataset(n_txns=args.n_txns, seed=args.seed, output_path=args.out)
