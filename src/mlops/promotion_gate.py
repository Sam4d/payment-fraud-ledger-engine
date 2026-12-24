from __future__ import annotations
import json, time, urllib.request
from pathlib import Path
import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.common.config import settings
from src.features.schema import FEATURE_COLUMNS
from src.ml.calibration import calibration_metrics, fit_isotonic_calibrator
from src.ml.expected_loss import EMLConfig, evaluate_portfolio_loss
from src.ml.train import benchmark_single_row_p99


def _resolve_mlflow_uri() -> str:
    try:
        urllib.request.urlopen(f"{settings.mlflow_tracking_uri}/health", timeout=2)
        return settings.mlflow_tracking_uri
    except Exception:
        return "sqlite:///mlflow.db"


def evaluate_bundle(booster: lgb.Booster, calibrator, df: pd.DataFrame, cfg: EMLConfig) -> dict[str, float]:
    X = df[FEATURE_COLUMNS].to_numpy(np.float64)
    y = df["is_fraud"].to_numpy(np.int8)
    amt = df["amount_cents"].to_numpy(np.int64)
    probs = np.clip(calibrator.predict(booster.predict(X, num_threads=1)), 0.0, 1.0)
    cal = calibration_metrics(y, probs)
    eml = evaluate_portfolio_loss(y, probs, amt, policy="eml", cfg=cfg)
    p99 = benchmark_single_row_p99(lambda r: booster.predict(r, num_threads=1), X, n_iters=500)
    return {
        "pr_auc": float(average_precision_score(y, probs)),
        "ece": cal["ece"],
        "eml_loss_usd": eml["total_loss_usd"],
        "fraud_capture_rate": eml["fraud_capture_rate"],
        "p99_ms": p99,
    }


def run_retrain_and_promotion_gate(
    features_path: Path = Path("data/features_90d.parquet"),
    champion_path: Path = Path("artifacts/champion_bundle.joblib"),
) -> dict:
    df = pd.read_parquet(features_path)
    cfg = EMLConfig(
        chargeback_fee_cents=settings.chargeback_fee_cents,
        interchange_rate=settings.interchange_rate,
        false_decline_churn_cents=settings.false_decline_churn_cents,
    )

    # Retraining splits after drift detection:
    # Train on Days 10-79 (includes early post-drift days 75-79), Calibrate on 80-82, Eval on 83-89
    train_df = df[(df["day_index"] >= 10) & (df["day_index"] < 80)]
    cal_df = df[(df["day_index"] >= 80) & (df["day_index"] < 83)]
    eval_df = df[df["day_index"] >= 83]

    # 1. Evaluate current Champion on the post-drift eval window
    champ_bundle = joblib.load(champion_path)
    champ_booster = lgb.Booster(model_str=champ_bundle["model_str"])
    champ_booster.params["num_threads"] = 1
    champ_metrics = evaluate_bundle(champ_booster, champ_bundle["calibrator"], eval_df, cfg)

    # 2. Train Challenger with recency weighting (up-weight recent drifted days)
    X_tr, y_tr = train_df[FEATURE_COLUMNS].to_numpy(np.float64), train_df["is_fraud"].to_numpy(np.int8)
    recency_w = np.where(train_df["day_index"].to_numpy() >= 75, 4.0, 1.0)
    X_cal, y_cal = cal_df[FEATURE_COLUMNS].to_numpy(np.float64), cal_df["is_fraud"].to_numpy(np.int8)

    params = {
        "objective": "binary", "metric": "average_precision",
        "learning_rate": 0.04, "num_leaves": 31, "min_child_samples": 50,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "reg_alpha": 1.0, "reg_lambda": 4.0, "num_threads": 4, "seed": 42, "verbose": -1,
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=recency_w, feature_name=FEATURE_COLUMNS)
    dcal = lgb.Dataset(X_cal, label=y_cal, reference=dtrain, feature_name=FEATURE_COLUMNS)
    chall_booster = lgb.train(
        params, dtrain, num_boost_round=500, valid_sets=[dcal],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    chall_str = chall_booster.model_to_string()
    chall_serving = lgb.Booster(model_str=chall_str)
    chall_serving.params["num_threads"] = 1
    chall_cal = fit_isotonic_calibrator(chall_serving.predict(X_cal, num_threads=1), y_cal)
    chall_metrics = evaluate_bundle(chall_serving, chall_cal, eval_df, cfg)

    # 3. Automated Promotion Gates
    gates = {
        "eml_loss_improved": chall_metrics["eml_loss_usd"] < champ_metrics["eml_loss_usd"],
        "pr_auc_non_regression": chall_metrics["pr_auc"] >= (champ_metrics["pr_auc"] - 0.005),
        "calibration_ece_ok": chall_metrics["ece"] < 0.005,
        "latency_p99_ok": chall_metrics["p99_ms"] < 5.0,
    }
    promoted = all(gates.values())

    # 4. Log & register Challenger / Champion aliases in MLflow
    mlflow_uri = _resolve_mlflow_uri()
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("payment-fraud-scoring")
    new_version = f"lgbm_v2_retrained_{int(time.time())}"
    chall_path = champion_path.parent / "challenger_bundle.joblib"
    bundle_obj = {
        "model_str": chall_str, "calibrator": chall_cal,
        "feature_columns": FEATURE_COLUMNS, "model_version": new_version,
        "metrics": chall_metrics,
    }
    joblib.dump(bundle_obj, chall_path)

    with mlflow.start_run(run_name=new_version) as run:
        mlflow.log_metrics({f"champ_{k}": v for k, v in champ_metrics.items()})
        mlflow.log_metrics({f"chall_{k}": v for k, v in chall_metrics.items()})
        mlflow.log_param("promoted_to_champion", promoted)
        mlflow.log_artifact(str(chall_path))
        model_info = mlflow.lightgbm.log_model(chall_serving, name="model")
        reg = mlflow.register_model(model_info.model_uri, settings.model_name)
        client = mlflow.tracking.MlflowClient()
        client.set_registered_model_alias(settings.model_name, "challenger", reg.version)
        if promoted:
            client.set_registered_model_alias(settings.model_name, "champion", reg.version)
            joblib.dump(bundle_obj, champion_path)

    result = {
        "mlflow_uri": mlflow_uri,
        "champion_metrics": {k: round(v, 5) for k, v in champ_metrics.items()},
        "challenger_metrics": {k: round(v, 5) for k, v in chall_metrics.items()},
        "gates": gates,
        "promoted": promoted,
        "active_model_version": new_version if promoted else champ_bundle["model_version"],
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run_retrain_and_promotion_gate()
