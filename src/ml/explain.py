from __future__ import annotations
import lightgbm as lgb
import numpy as np
from src.common.schemas import ReasonCode
from src.features.schema import FEATURE_COLUMNS

REASON_CATALOG: dict[str, tuple[str, str]] = {
    "card_cnt_1m": ("RC01_CARD_VEL_1M", "High card transaction frequency in last 1 minute"),
    "card_sum_1m": ("RC02_CARD_SPEND_1M", "Elevated card spend velocity in last 1 minute"),
    "card_cnt_1h": ("RC03_CARD_VEL_1H", "High card transaction count in last 1 hour"),
    "card_sum_1h": ("RC04_CARD_SPEND_1H", "Elevated card spend in last 1 hour"),
    "card_cnt_24h": ("RC05_CARD_VEL_24H", "Unusual 24-hour card activity volume"),
    "card_sum_24h": ("RC06_CARD_SPEND_24H", "High cumulative 24-hour card spend"),
    "card_uniq_merch_24h": ("RC07_CARD_MERCH_SPREAD", "Card used across many distinct merchants in 24h"),
    "merch_cnt_1m": ("RC08_MERCH_VEL_1M", "Merchant experiencing 1-minute velocity spike"),
    "merch_cnt_1h": ("RC09_MERCH_VEL_1H", "Merchant experiencing 1-hour velocity spike"),
    "merch_cnt_24h": ("RC10_MERCH_VEL_24H", "Abnormal 24-hour merchant transaction volume"),
    "merch_uniq_card_24h": ("RC11_MERCH_CARD_RING", "Spike in distinct cards hitting merchant in 24h"),
    "amt_to_card_avg_24h": ("RC12_TICKET_SPIKE", "Transaction amount far exceeds card's 24h average"),
    "card_vel_ratio_1m_1h": ("RC13_BURST_ACCELERATION", "Sudden burst acceleration (1m vs 1h ratio)"),
    "amount_cents": ("RC14_HIGH_AMOUNT", "Elevated transaction dollar amount"),
    "log_amount": ("RC14_HIGH_AMOUNT", "Elevated transaction dollar amount"),
    "card_present": ("RC15_CARD_NOT_PRESENT", "Card-not-present (CNP) transaction risk"),
    "mcc_code": ("RC16_HIGH_RISK_MCC", "High-risk merchant category code"),
    "country_code_id": ("RC17_CROSS_BORDER", "Elevated cross-border / geo risk"),
    "hour_of_day": ("RC18_OFF_HOURS", "Unusual transaction hour of day"),
}


def extract_top_reason_codes(
    booster: lgb.Booster,
    x_row: np.ndarray,
    top_k: int = 3,
) -> list[ReasonCode]:
    """Compute exact TreeSHAP via LightGBM C++ pred_contrib (< 1.5ms) and map to reason codes."""
    x_2d = x_row.reshape(1, -1) if x_row.ndim == 1 else x_row
    contribs = booster.predict(x_2d, pred_contrib=True)[0][:-1]  # drop final bias term
    order = np.argsort(contribs)[::-1]

    reasons: list[ReasonCode] = []
    seen_codes: set[str] = set()
    for idx in order:
        val = float(contribs[idx])
        if val <= 0.0:
            break
        feat = FEATURE_COLUMNS[int(idx)]
        code, desc = REASON_CATALOG.get(feat, (f"RC99_{feat.upper()}", f"Elevated risk signal from {feat}"))
        if code in seen_codes:
            continue
        seen_codes.add(code)
        reasons.append(ReasonCode(code=code, feature=feat, shap_value=round(val, 4), description=desc))
        if len(reasons) >= top_k:
            break
    return reasons
