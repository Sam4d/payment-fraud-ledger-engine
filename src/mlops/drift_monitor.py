from __future__ import annotations
import json
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.common.config import settings
from src.features.schema import FEATURE_COLUMNS
from src.ml.expected_loss import EMLConfig, evaluate_portfolio_loss

MONITORED_FEATURES = [
    "amount_cents", "mcc_code", "country_code_id",
    "card_cnt_1m", "card_sum_1h", "amt_to_card_avg_24h", "calibrated_prob",
]


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI > 0.20 indicates significant drift)."""
    eps = 1e-6
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(np.min(ref)), float(np.max(ref)) + eps, n_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_pct = np.histogram(ref, bins=edges)[0] / max(len(ref), 1)
    cur_pct = np.histogram(cur, bins=edges)[0] / max(len(cur), 1)
    ref_pct = np.clip(ref_pct, eps, 1.0)
    cur_pct = np.clip(cur_pct, eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _save_evidently_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame, out_html: Path) -> None:
    cols = MONITORED_FEATURES
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        snapshot = Report([DataDriftPreset()]).run(reference_data=ref_df[cols], current_data=cur_df[cols])
        snapshot.save_html(str(out_html))
    except Exception:
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.report import Report
        rep = Report(metrics=[DataDriftPreset()])
        rep.run(reference_data=ref_df[cols], current_data=cur_df[cols])
        rep.save_html(str(out_html))


def run_drift_monitor(
    features_path: Path = Path("data/features_90d.parquet"),
    bundle_path: Path = Path("artifacts/champion_bundle.joblib"),
    out_dir: Path = Path("artifacts"),
    psi_threshold: float = 0.20,
    eml_degradation_pct: float = 0.15,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(features_path)
    bundle = joblib.load(bundle_path)
    booster = lgb.Booster(model_str=bundle["model_str"])
    calibrator = bundle["calibrator"]

    # Reference = pre-drift Holdout (Days 60-74); Current = drifted Production (Days 75-89)
    ref_df = df[(df["day_index"] >= 60) & (df["day_index"] < 75)].copy()
    cur_df = df[df["day_index"] >= 75].copy()

    for frame in (ref_df, cur_df):
        raw = booster.predict(frame[FEATURE_COLUMNS].to_numpy(np.float64), num_threads=2)
        frame["calibrated_prob"] = np.clip(calibrator.predict(raw), 0.0, 1.0)

    # 1. Feature & score PSI (overall + fraud-segment PSI to catch subtle 1:400 concept drift)
    psi_overall = {c: round(compute_psi(ref_df[c].to_numpy(), cur_df[c].to_numpy()), 4) for c in MONITORED_FEATURES}
    ref_f, cur_f = ref_df[ref_df["is_fraud"] == 1], cur_df[cur_df["is_fraud"] == 1]
    psi_fraud = {c: round(compute_psi(ref_f[c].to_numpy(), cur_f[c].to_numpy()), 4) for c in MONITORED_FEATURES}

    # 2. Matured-label Concept Drift (PR-AUC + EML dollar loss)
    cfg = EMLConfig(
        chargeback_fee_cents=settings.chargeback_fee_cents,
        interchange_rate=settings.interchange_rate,
        false_decline_churn_cents=settings.false_decline_churn_cents,
    )
    ref_pr_auc = float(average_precision_score(ref_df["is_fraud"], ref_df["calibrated_prob"]))
    cur_pr_auc = float(average_precision_score(cur_df["is_fraud"], cur_df["calibrated_prob"]))
    ref_eml = evaluate_portfolio_loss(ref_df["is_fraud"].to_numpy(), ref_df["calibrated_prob"].to_numpy(), ref_df["amount_cents"].to_numpy(), policy="eml", cfg=cfg)
    cur_eml = evaluate_portfolio_loss(cur_df["is_fraud"].to_numpy(), cur_df["calibrated_prob"].to_numpy(), cur_df["amount_cents"].to_numpy(), policy="eml", cfg=cfg)

    eml_increase = (cur_eml["total_loss_usd"] - ref_eml["total_loss_usd"]) / max(ref_eml["total_loss_usd"], 1.0)
    max_psi = max(max(psi_overall.values()), max(psi_fraud.values()))
    retrain_triggered = (max_psi > psi_threshold) or (eml_increase > eml_degradation_pct)

    html_path = out_dir / "drift_report.html"
    _save_evidently_report(ref_df, cur_df, html_path)

    summary = {
        "psi_overall": psi_overall,
        "psi_fraud_segment": psi_fraud,
        "max_psi": round(max_psi, 4),
        "ref_pr_auc": round(ref_pr_auc, 4),
        "cur_pr_auc": round(cur_pr_auc, 4),
        "ref_eml_loss_usd": round(ref_eml["total_loss_usd"], 2),
        "cur_eml_loss_usd": round(cur_eml["total_loss_usd"], 2),
        "eml_degradation_pct": round(eml_increase * 100.0, 2),
        "retrain_triggered": bool(retrain_triggered),
        "evidently_report_html": str(html_path),
    }
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_drift_monitor()
