from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from src.common.schemas import DecisionAction


@dataclass(frozen=True)
class EMLConfig:
    chargeback_fee_cents: int = 2500      # $25 fixed network/ops fee
    interchange_rate: float = 0.02        # 2.0% margin lost on false decline
    false_decline_churn_cents: int = 800  # $8 customer friction/churn cost
    challenge_band_ratio: float = 0.25    # +-25% band around indifference p* -> 3DS CHALLENGE
    challenge_friction_cents: int = 150   # $1.50 3DS drop-off cost


def decide_transaction(
    calibrated_prob: float,
    amount_cents: int,
    cfg: EMLConfig = EMLConfig(),
) -> tuple[DecisionAction, float, float]:
    """Return (action, E[Loss_approve], E[Loss_decline]) in cents."""
    el_approve = calibrated_prob * (amount_cents + cfg.chargeback_fee_cents)
    el_decline = (1.0 - calibrated_prob) * (cfg.interchange_rate * amount_cents + cfg.false_decline_churn_cents)

    # Indifference probability p*(A) where E[Loss_approve] == E[Loss_decline]
    denom = amount_cents * (1.0 + cfg.interchange_rate) + cfg.chargeback_fee_cents + cfg.false_decline_churn_cents
    p_star = (cfg.interchange_rate * amount_cents + cfg.false_decline_churn_cents) / denom

    low_band = p_star * (1.0 - cfg.challenge_band_ratio)
    high_band = p_star * (1.0 + cfg.challenge_band_ratio)

    if calibrated_prob >= high_band:
        action = DecisionAction.DECLINE
    elif calibrated_prob >= low_band:
        action = DecisionAction.CHALLENGE
    else:
        action = DecisionAction.APPROVE
    return action, float(el_approve), float(el_decline)


def evaluate_portfolio_loss(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts_cents: np.ndarray,
    policy: str = "eml",
    static_threshold: float = 0.5,
    cfg: EMLConfig = EMLConfig(),
) -> dict[str, float]:
    """Compute realized dollar loss on holdout transactions under EML vs. static threshold."""
    if policy == "eml":
        denom = amounts_cents * (1.0 + cfg.interchange_rate) + cfg.chargeback_fee_cents + cfg.false_decline_churn_cents
        p_star = (cfg.interchange_rate * amounts_cents + cfg.false_decline_churn_cents) / denom
        decline_mask = probs >= p_star * (1.0 + cfg.challenge_band_ratio)
        challenge_mask = (probs >= p_star * (1.0 - cfg.challenge_band_ratio)) & (~decline_mask)
        approve_mask = ~(decline_mask | challenge_mask)
    else:
        decline_mask = probs >= static_threshold
        challenge_mask = np.zeros_like(decline_mask, dtype=bool)
        approve_mask = ~decline_mask

    # Realized losses:
    # - Approved fraud -> full amount + chargeback fee
    # - Declined legit -> interchange margin + churn friction
    # - Challenged legit -> 3DS friction; Challenged fraud -> blocked (80% caught by 3DS)
    fn_loss = np.sum((approve_mask & (y_true == 1)) * (amounts_cents + cfg.chargeback_fee_cents))
    fp_loss = np.sum((decline_mask & (y_true == 0)) * (cfg.interchange_rate * amounts_cents + cfg.false_decline_churn_cents))
    ch_legit_loss = np.sum((challenge_mask & (y_true == 0)) * cfg.challenge_friction_cents)
    ch_fraud_loss = np.sum((challenge_mask & (y_true == 1)) * 0.20 * (amounts_cents + cfg.chargeback_fee_cents))

    total_cents = float(fn_loss + fp_loss + ch_legit_loss + ch_fraud_loss)
    return {
        "total_loss_usd": total_cents / 100.0,
        "fraud_miss_loss_usd": float(fn_loss + ch_fraud_loss) / 100.0,
        "false_decline_loss_usd": float(fp_loss + ch_legit_loss) / 100.0,
        "decline_rate": float(np.mean(decline_mask)),
        "challenge_rate": float(np.mean(challenge_mask)),
        "fraud_capture_rate": float(np.sum((decline_mask | challenge_mask) & (y_true == 1)) / max(np.sum(y_true == 1), 1)),
    }
