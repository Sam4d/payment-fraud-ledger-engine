from __future__ import annotations
import shutil
from pathlib import Path
from src.mlops.drift_monitor import run_drift_monitor
from src.mlops.promotion_gate import run_retrain_and_promotion_gate


def test_drift_triggers_retrain_and_promotion_gate(tmp_path: Path) -> None:
    tmp_champ = tmp_path / "champion_bundle.joblib"
    shutil.copy2(Path("artifacts/champion_bundle.joblib"), tmp_champ)

    drift = run_drift_monitor(bundle_path=tmp_champ, out_dir=tmp_path)
    assert drift["retrain_triggered"] is True, f"Expected drift trigger on Days 75-89, got {drift}"
    assert Path(drift["evidently_report_html"]).exists()

    gate_res = run_retrain_and_promotion_gate(champion_path=tmp_champ)
    assert gate_res["gates"]["calibration_ece_ok"] is True
    assert gate_res["gates"]["latency_p99_ok"] is True
    assert gate_res["promoted"] is True, f"Expected challenger to beat drifted champion: {gate_res}"
