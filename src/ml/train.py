from __future__ import annotations
import json, time
from pathlib import Path
import joblib, lightgbm as lgb, mlflow, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common.config import settings
from src.features.schema import FEATURE_COLUMNS
from src.ml.calibration import calibration_metrics, fit_isotonic_calibrator
from src.ml.expected_loss import EMLConfig, decide_transaction, evaluate_portfolio_loss
from src.ml.explain import extract_top_reason_codes


def benchmark_single_row_p99(predict_fn, X_sample: np.ndarray, n_iters: int = 1000) -> float:
    latencies_ms = np.empty(n_iters, dtype=np.float64)
    n = len(X_sample)
    for i in range(n_iters):
        row = X_sample[i % n : (i % n) + 1]
        t0 = time.perf_counter()
        predict_fn(row)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0
    return float(np.percentile(latencies_ms, 99))


def train_and_evaluate(
    features_path: Path = Path("data/features_90d.parquet"),
    artifact_dir: Path = Path("artifacts"),
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(features_path)

    # Strict temporal splits respecting 30-day chargeback maturation (Days 75-89 held for drift)
    train_df = df[df["day_index"] < 40]
    cal_df = df[(df["day_index"] >= 40) & (df["day_index"] < 50)]
    val_df = df[(df["day_index"] >= 50) & (df["day_index"] < 60)]
    test_df = df[(df["day_index"] >= 60) & (df["day_index"] < 75)]

    X_train, y_train = train_df[FEATURE_COLUMNS].to_numpy(np.float64), train_df["is_fraud"].to_numpy(np.int8)
    X_cal, y_cal = cal_df[FEATURE_COLUMNS].to_numpy(np.float64), cal_df["is_fraud"].to_numpy(np.int8)
    X_val, y_val = val_df[FEATURE_COLUMNS].to_numpy(np.float64), val_df["is_fraud"].to_numpy(np.int8)
    X_test, y_test = test_df[FEATURE_COLUMNS].to_numpy(np.float64), test_df["is_fraud"].to_numpy(np.int8)
    amt_test = test_df["amount_cents"].to_numpy(np.int64)

    print(f"Splits | Train: {len(train_df):,} | Cal: {len(cal_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # --- 1. Train LightGBM ---
    lgb_params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "num_threads": 4,
        "seed": 42,
        "verbose": -1,
    }
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLUMNS)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=FEATURE_COLUMNS)
    booster = lgb.train(
        lgb_params, dtrain, num_boost_round=600, valid_sets=[dval],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    # Single-threaded copy for fair hot-path latency benchmark
    model_str = booster.model_to_string()
    serving_booster = lgb.Booster(model_str=model_str)
    serving_booster.params["num_threads"] = 1

    # --- 2. Isotonic Calibration ---
    raw_cal = serving_booster.predict(X_cal, num_threads=1)
    calibrator = fit_isotonic_calibrator(raw_cal, y_cal)

    raw_test = serving_booster.predict(X_test, num_threads=1)
    cal_test = calibrator.predict(raw_test)

    lgb_pr_auc = float(average_precision_score(y_test, cal_test))
    lgb_roc_auc = float(roc_auc_score(y_test, cal_test))
    pre_cal = calibration_metrics(y_test, raw_test)
    post_cal = calibration_metrics(y_test, cal_test)

    # --- 3. Deep Tabular MLP Baseline ---
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=2048, max_iter=12, n_iter_no_change=4, early_stopping=True, random_state=42)),
    ])
    mlp.fit(X_train, y_train)
    mlp_test = mlp.predict_proba(X_test)[:, 1]
    mlp_pr_auc = float(average_precision_score(y_test, mlp_test))
    mlp_roc_auc = float(roc_auc_score(y_test, mlp_test))

    # --- 4. Latency Benchmarks (Single-Row P99) ---
    lgb_p99 = benchmark_single_row_p99(lambda r: serving_booster.predict(r, num_threads=1), X_test)
    shap_p99 = benchmark_single_row_p99(lambda r: serving_booster.predict(r, pred_contrib=True, num_threads=1), X_test)
    mlp_p99 = benchmark_single_row_p99(lambda r: mlp.predict_proba(r), X_test)

    # --- 5. Expected Monetary Loss vs. Static F1 Threshold ---
    val_probs = calibrator.predict(serving_booster.predict(X_val, num_threads=1))
    best_f1, best_thr = -1.0, 0.5
    for thr in np.linspace(0.02, 0.80, 79):
        score = f1_score(y_val, (val_probs >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_thr = float(score), float(thr)

    cfg = EMLConfig(
        chargeback_fee_cents=settings.chargeback_fee_cents,
        interchange_rate=settings.interchange_rate,
        false_decline_churn_cents=settings.false_decline_churn_cents,
    )
    eml_res = evaluate_portfolio_loss(y_test, cal_test, amt_test, policy="eml", cfg=cfg)
    f1_res = evaluate_portfolio_loss(y_test, cal_test, amt_test, policy="static", static_threshold=best_thr, cfg=cfg)
    savings_usd = f1_res["total_loss_usd"] - eml_res["total_loss_usd"]

    # --- 6. Save Champion Bundle & Log to MLflow ---
    bundle_path = artifact_dir / "champion_bundle.joblib"
    joblib.dump(
        {
            "model_str": model_str,
            "calibrator": calibrator,
            "feature_columns": FEATURE_COLUMNS,
            "model_version": "lgbm_v1_champion",
            "metrics": {
                "pr_auc": lgb_pr_auc, "roc_auc": lgb_roc_auc,
                "ece": post_cal["ece"], "brier": post_cal["brier"],
                "eml_loss_usd": eml_res["total_loss_usd"],
                "f1_loss_usd": f1_res["total_loss_usd"],
                "eml_savings_usd": savings_usd,
                "lgb_p99_ms": lgb_p99, "shap_p99_ms": shap_p99,
            },
        },
        bundle_path,
    )

    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("payment-fraud-scoring")
        with mlflow.start_run(run_name="lgbm_calibrated_v1"):
            mlflow.log_params({k: v for k, v in lgb_params.items() if k != "verbose"})
            mlflow.log_metrics({
                "lgb_pr_auc": lgb_pr_auc, "lgb_roc_auc": lgb_roc_auc,
                "mlp_pr_auc": mlp_pr_auc, "mlp_roc_auc": mlp_roc_auc,
                "ece_pre_cal": pre_cal["ece"], "ece_post_cal": post_cal["ece"],
                "brier_pre_cal": pre_cal["brier"], "brier_post_cal": post_cal["brier"],
                "eml_loss_usd": eml_res["total_loss_usd"], "f1_loss_usd": f1_res["total_loss_usd"],
                "eml_savings_usd": savings_usd,
                "lgb_p99_ms": lgb_p99, "shap_p99_ms": shap_p99, "mlp_p99_ms": mlp_p99,
            })
            mlflow.log_artifact(str(bundle_path))
    except Exception as exc:
        print(f"[MLflow warning] Tracking skipped ({exc}); bundle saved locally at {bundle_path}")

    # --- 7. Print Benchmark Summary & Sample TreeSHAP Explanation ---
    print("\n=== MODEL BENCHMARK (Holdout Days 60-74) ===")
    print(f"LightGBM (Calibrated) | PR-AUC={lgb_pr_auc:.4f} | ROC-AUC={lgb_roc_auc:.4f} | P99={lgb_p99:.3f}ms | SHAP P99={shap_p99:.3f}ms")
    print(f"Deep Tabular MLP      | PR-AUC={mlp_pr_auc:.4f} | ROC-AUC={mlp_roc_auc:.4f} | P99={mlp_p99:.3f}ms")
    print(f"\n=== CALIBRATION ===")
    print(f"Pre-cal  | ECE={pre_cal['ece']:.6f} | Brier={pre_cal['brier']:.6f}")
    print(f"Post-cal | ECE={post_cal['ece']:.6f} | Brier={post_cal['brier']:.6f}")
    print(f"\n=== EXPECTED MONETARY LOSS (Holdout 15d) ===")
    print(f"Static F1 (thr={best_thr:.2f}) | Loss=${f1_res['total_loss_usd']:,.2f} | Fraud Capture={f1_res['fraud_capture_rate']:.1%} | Decline={f1_res['decline_rate']:.2%}")
    print(f"Dynamic EML Policy    | Loss=${eml_res['total_loss_usd']:,.2f} | Fraud Capture={eml_res['fraud_capture_rate']:.1%} | Decline={eml_res['decline_rate']:.2%} | Challenge={eml_res['challenge_rate']:.2%}")
    print(f"Net EML Savings       | ${savings_usd:,.2f}")

    fraud_idx = int(np.argmax(cal_test * (y_test == 1)))
    action, el_app, el_dec = decide_transaction(float(cal_test[fraud_idx]), int(amt_test[fraud_idx]), cfg)
    reasons = extract_top_reason_codes(serving_booster, X_test[fraud_idx])
    print("\n=== SAMPLE FRAUD DECISION + TREESHAP REASON CODES ===")
    print(json.dumps({
        "amount_usd": amt_test[fraud_idx] / 100.0,
        "calibrated_prob": round(float(cal_test[fraud_idx]), 4),
        "decision": action,
        "expected_loss_approve_usd": round(el_app / 100.0, 2),
        "expected_loss_decline_usd": round(el_dec / 100.0, 2),
        "reason_codes": [r.model_dump() for r in reasons],
    }, indent=2))


if __name__ == "__main__":
    train_and_evaluate()
