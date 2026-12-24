from __future__ import annotations
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
from src.common.config import settings
from src.common.schemas import DecisionAction, ReasonCode
from src.ml.expected_loss import EMLConfig, decide_transaction
from src.ml.explain import extract_top_reason_codes


class FraudModelEngine:
    def __init__(self, bundle_path: Path = Path("artifacts/champion_bundle.joblib")) -> None:
        bundle = joblib.load(bundle_path)
        self.booster = lgb.Booster(model_str=bundle["model_str"])
        self.booster.params["num_threads"] = 1
        self.calibrator = bundle["calibrator"]
        self.model_version: str = bundle.get("model_version", "lgbm_v1_champion")
        self.eml_cfg = EMLConfig(
            chargeback_fee_cents=settings.chargeback_fee_cents,
            interchange_rate=settings.interchange_rate,
            false_decline_churn_cents=settings.false_decline_churn_cents,
        )

    def score(
        self, x_vec: np.ndarray, amount_cents: int
    ) -> tuple[DecisionAction, float, float, float, float, list[ReasonCode]]:
        x_2d = x_vec.reshape(1, -1)
        raw_score = float(self.booster.predict(x_2d, num_threads=1)[0])
        cal_prob = float(np.clip(self.calibrator.predict([raw_score])[0], 0.0, 1.0))
        action, el_app, el_dec = decide_transaction(cal_prob, amount_cents, self.eml_cfg)
        reasons = extract_top_reason_codes(self.booster, x_2d, top_k=3)
        return action, raw_score, cal_prob, el_app, el_dec, reasons
