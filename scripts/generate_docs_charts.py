from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from src.features.schema import FEATURE_COLUMNS

OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#111827",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

INK = "#111827"
RED = "#D92B2B"
SLATE = "#6B7280"
LIGHT = "#D1D5DB"

# 01. Model Accuracy vs. Single-Row P99 Latency
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=220)
models = ["Calibrated\nLightGBM", "Deep Tabular\nMLP"]
pr_aucs = [0.9819, 0.9719]
p99s = [0.231, 1.115]

b1 = ax1.bar(models, pr_aucs, color=[RED, LIGHT], width=0.50)
ax1.set_ylim(0.95, 1.00)
ax1.set_title("PR-AUC (Holdout Days 60-74)", loc="left", fontsize=11, fontweight="bold", color=INK)
ax1.set_ylabel("PR-AUC", color=INK)
for bar, v in zip(b1, pr_aucs):
    ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.0015, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold", color=INK)

b2 = ax2.bar(models, p99s, color=[RED, LIGHT], width=0.50)
ax2.set_ylim(0, 1.40)
ax2.set_title("Single-Row Inference P99 (ms)", loc="left", fontsize=11, fontweight="bold", color=INK)
ax2.set_ylabel("Latency (ms, lower is better)", color=INK)
for bar, v in zip(b2, p99s):
    ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.3f} ms", ha="center", fontsize=10, fontweight="bold", color=INK)

fig.suptitle("01  MODEL BENCHMARK: PRECISION-RECALL VS. INFERENCE LATENCY", x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(OUT / "model_latency_benchmark.png")
plt.close()

# 02. Expected Monetary Loss vs. Static F1 Threshold
fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=220)
policies = ["Static F1 Threshold\n(thr = 0.14)", "Dynamic EML Policy\n(Amount-Aware)"]
losses = [2046.18, 545.21]
bars = ax.barh(policies, losses, color=[SLATE, RED], height=0.45)
ax.invert_yaxis()
ax.set_xlim(0, 2600)
ax.set_xlabel("Realized 15-Day Holdout Loss (USD)", color=INK)
ax.set_title("02  DECISION POLICY: $1,500.97 NET SAVINGS (-73.4% LOSS)", loc="left", fontsize=11.5, fontweight="bold", color=INK)
for bar, v, cap in zip(bars, losses, ["97.0% fraud capture", "98.7% fraud capture"]):
    ax.text(v + 45, bar.get_y() + bar.get_height() / 2, f"${v:,.2f}  ({cap})", va="center", fontsize=10, fontweight="bold", color=INK)
plt.tight_layout()
plt.savefig(OUT / "eml_cost_comparison.png")
plt.close()

# 03. Isotonic Calibration Reliability Curve
df = pd.read_parquet(ROOT / "data" / "features_90d.parquet")
bundle = joblib.load(ROOT / "artifacts" / "champion_bundle.joblib")
booster = lgb.Booster(model_str=bundle["model_str"])
test_df = df[(df["day_index"] >= 60) & (df["day_index"] < 75)]
X_test = test_df[FEATURE_COLUMNS].to_numpy(np.float64)
y_test = test_df["is_fraud"].to_numpy(np.int8)
raw_p = booster.predict(X_test, num_threads=2)
cal_p = np.clip(bundle["calibrator"].predict(raw_p), 0.0, 1.0)

f_raw, m_raw = calibration_curve(y_test, raw_p, n_bins=10, strategy="uniform")
f_cal, m_cal = calibration_curve(y_test, cal_p, n_bins=10, strategy="uniform")

fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=220)
ax.plot([0, 1], [0, 1], "--", color=SLATE, linewidth=1.1, label="Ideal Diagonal (y = x)")
ax.plot(m_raw, f_raw, "o-", color=LIGHT, linewidth=1.8, markersize=5, label="Raw LightGBM (ECE = 0.000116)")
ax.plot(m_cal, f_cal, "s-", color=RED, linewidth=2.2, markersize=6, label="Isotonic Calibrated (ECE = 0.000094)")
ax.set_xlabel("Mean Predicted Fraud Probability", color=INK)
ax.set_ylabel("Observed Empirical Fraud Rate", color=INK)
ax.set_title("03  OUT-OF-TIME PROBABILITY CALIBRATION (RELIABILITY CURVE)", loc="left", fontsize=11, fontweight="bold", color=INK)
ax.legend(frameon=False, loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "calibration_reliability.png")
plt.close()

# 04. 30-Day Chargeback Lag & Concept Drift Shift
fraud_df = df[df["is_fraud"] == 1].copy()
lag_days = (fraud_df["chargeback_ts_ms"] - fraud_df["event_ts_ms"]) / 86_400_000.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=220)
ax1.hist(lag_days, bins=24, color=INK, alpha=0.88, edgecolor="white")
ax1.axvline(30, color=RED, linestyle="--", linewidth=1.8, label="30-Day Maturation Cutoff")
ax1.set_title("Chargeback Maturation Lag (Median 14.8d)", loc="left", fontsize=10.5, fontweight="bold", color=INK)
ax1.set_xlabel("Days from Auth to Chargeback", color=INK)
ax1.set_ylabel("Fraud Count", color=INK)
ax1.legend(frameon=False, fontsize=8.5)

ct = fraud_df[fraud_df["fraud_archetype"] == "card_testing"]
pre_amt = ct[ct["day_index"] < 75]["amount_cents"] / 100.0
post_amt = ct[ct["day_index"] >= 75]["amount_cents"] / 100.0
ax2.hist(pre_amt, bins=16, color=SLATE, alpha=0.75, label=f"Days 0-74 (mean ${pre_amt.mean():.2f})")
ax2.hist(post_amt, bins=16, color=RED, alpha=0.82, label=f"Days 75-89 Drift (mean ${post_amt.mean():.2f})")
ax2.set_title("Injected Concept Drift (Card-Testing)", loc="left", fontsize=10.5, fontweight="bold", color=INK)
ax2.set_xlabel("Transaction Amount (USD)", color=INK)
ax2.legend(frameon=False, fontsize=8.5)

fig.suptitle("04  DELAYED CHARGEBACK LABELS & DRIFT REGIME SHIFT", x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(OUT / "chargeback_lag_drift.png")
plt.close()

# 05. End-to-End Hot-Path P99 Latency Budget Waterfall (< 38 ms Target)
stages = [
    "FastAPI + Pydantic v2 + orjson",
    "Redis Pipelined Lua EVALSHA",
    "NumPy 22-Feature Assembly",
    "LightGBM + Isotonic + C++ TreeSHAP",
    "PostgreSQL ACID Auth + Outbox",
    "Safety Headroom (to 38 ms SLA)",
]
ms_vals = [4.0, 6.0, 0.8, 2.8, 14.0, 10.4]
starts = np.cumsum([0.0] + ms_vals[:-1])
colors = [INK, INK, INK, RED, INK, LIGHT]

fig, ax = plt.subplots(figsize=(9.2, 4.0), dpi=220)
for idx, (st, w, left, col) in enumerate(zip(stages, ms_vals, starts, colors)):
    ax.barh(st, w, left=left, color=col, height=0.50)
    label = f"+{w:.1f} ms" if idx < 5 else f"{w:.1f} ms buffer"
    ax.text(left + w + 0.4, idx, label, va="center", fontsize=9.5, fontweight="bold", color=INK)

ax.axvline(38.0, color=RED, linestyle="--", linewidth=1.8, label="38.0 ms P99 SLA Ceiling")
ax.invert_yaxis()
ax.set_xlim(0, 44)
ax.set_xlabel("Cumulative P99 Latency Budget (ms)", color=INK)
ax.set_title("05  HOT-PATH P99 LATENCY BUDGET WATERFALL (27.6 MS ALLOCATED / 38.0 MS SLA)", loc="left", fontsize=11, fontweight="bold", color=INK)
ax.legend(frameon=False, loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "latency_budget_breakdown.png")
plt.close()

print("Generated 5 Swiss-style PNG charts in docs/assets/")
