from __future__ import annotations
import argparse, time
from pathlib import Path
import duckdb, numpy as np, pandas as pd
from src.features.schema import COUNTRY_MAP, FEATURE_COLUMNS, MCC_MAP

def compute_offline_features(df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(":memory:")
    con.register("txns", df)
    query = """
    SELECT
        txn_id, card_token, merchant_id, mcc, country_code,
        amount_cents, card_present, event_ts_ms, is_fraud,
        fraud_archetype, chargeback_ts_ms, day_index,
        COUNT(*) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 60000 PRECEDING AND 1 PRECEDING) AS card_cnt_1m,
        COALESCE(SUM(amount_cents) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 60000 PRECEDING AND 1 PRECEDING), 0) AS card_sum_1m,
        COUNT(*) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 3600000 PRECEDING AND 1 PRECEDING) AS card_cnt_1h,
        COALESCE(SUM(amount_cents) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 3600000 PRECEDING AND 1 PRECEDING), 0) AS card_sum_1h,
        COUNT(*) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 86400000 PRECEDING AND 1 PRECEDING) AS card_cnt_24h,
        COALESCE(SUM(amount_cents) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 86400000 PRECEDING AND 1 PRECEDING), 0) AS card_sum_24h,
        COUNT(DISTINCT merchant_id) OVER (PARTITION BY card_token ORDER BY event_ts_ms RANGE BETWEEN 86400000 PRECEDING AND 1 PRECEDING) AS card_uniq_merch_24h,
        COUNT(*) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 60000 PRECEDING AND 1 PRECEDING) AS merch_cnt_1m,
        COALESCE(SUM(amount_cents) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 60000 PRECEDING AND 1 PRECEDING), 0) AS merch_sum_1m,
        COUNT(*) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 3600000 PRECEDING AND 1 PRECEDING) AS merch_cnt_1h,
        COALESCE(SUM(amount_cents) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 3600000 PRECEDING AND 1 PRECEDING), 0) AS merch_sum_1h,
        COUNT(*) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 86400000 PRECEDING AND 1 PRECEDING) AS merch_cnt_24h,
        COALESCE(SUM(amount_cents) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 86400000 PRECEDING AND 1 PRECEDING), 0) AS merch_sum_24h,
        COUNT(DISTINCT card_token) OVER (PARTITION BY merchant_id ORDER BY event_ts_ms RANGE BETWEEN 86400000 PRECEDING AND 1 PRECEDING) AS merch_uniq_card_24h
    FROM txns
    ORDER BY event_ts_ms ASC, txn_id ASC
    """
    out = con.execute(query).df()
    con.close()

    out["log_amount"] = np.log1p(out["amount_cents"].astype(np.float64))
    out["card_present"] = out["card_present"].astype(np.float64)
    out["mcc_code"] = out["mcc"].map(MCC_MAP).fillna(0).astype(np.float64)
    out["country_code_id"] = out["country_code"].map(COUNTRY_MAP).fillna(0).astype(np.float64)
    out["hour_of_day"] = ((out["event_ts_ms"] // 3_600_000) % 24).astype(np.float64)

    card_avg_24h = np.where(
        out["card_cnt_24h"] > 0,
        out["card_sum_24h"].astype(np.float64) / np.maximum(out["card_cnt_24h"], 1),
        0.0,
    )
    out["amt_to_card_avg_24h"] = out["amount_cents"].astype(np.float64) / (card_avg_24h + 100.0)
    out["card_vel_ratio_1m_1h"] = out["card_cnt_1m"].astype(np.float64) / (out["card_cnt_1h"].astype(np.float64) + 1.0)
    for col in FEATURE_COLUMNS:
        out[col] = out[col].astype(np.float64)
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", type=Path, default=Path("data/transactions_90d.parquet"))
    p.add_argument("--out", dest="out", type=Path, default=Path("data/features_90d.parquet"))
    args = p.parse_args()
    t0 = time.perf_counter()
    feat_df = compute_offline_features(pd.read_parquet(args.inp))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(args.out, index=False, compression="snappy")
    print(f"Computed {len(FEATURE_COLUMNS)} features for {len(feat_df):,} rows in {time.perf_counter() - t0:.2f}s -> {args.out}")
