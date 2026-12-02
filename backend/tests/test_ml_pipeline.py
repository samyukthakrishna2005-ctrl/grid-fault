"""Tests for GridFault Phase 2 ML training, inference, and explainability pipeline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.features import FAULT_RISK_FEATURES
from backend.app.ml.inference import DEFAULT_ARTIFACTS_DIR, GridFaultMLService, classify_risk_tier
from backend.app.ml.train import DEFAULT_DATA_PATH, train_all_models

VALID_RISK_TIERS = {"Low", "Moderate", "High", "Critical"}


@pytest.fixture(scope="module")
def telemetry_df() -> pd.DataFrame:
    assert DEFAULT_DATA_PATH.exists(), f"Missing dataset at {DEFAULT_DATA_PATH}"
    return pd.read_parquet(DEFAULT_DATA_PATH)


def test_training_creates_artifacts_and_metrics(tmp_path: Path) -> None:
    metrics = train_all_models(data_path=DEFAULT_DATA_PATH, artifacts_dir=tmp_path, seed=42)

    load_path = tmp_path / "load_forecaster.joblib"
    fault_path = tmp_path / "fault_classifier.joblib"
    metrics_path = tmp_path / "metrics.json"

    assert load_path.exists()
    assert fault_path.exists()
    assert metrics_path.exists()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(saved["load_forecasting"]["multi_horizon_test"].keys()) == {"24h", "48h", "72h"}
    for horizon_key, m in saved["load_forecasting"]["multi_horizon_test"].items():
        assert m["mae"] > 0.0, f"Invalid MAE for {horizon_key}"
        assert m["rmse"] >= m["mae"], f"RMSE should be >= MAE for {horizon_key}"
        assert 0.0 < m["mape"] < 25.0, f"Unexpected MAPE for {horizon_key}: {m['mape']}"

    clf_metrics = saved["fault_risk_classification"]["test_metrics"]
    assert clf_metrics["roc_auc"] >= 0.80, f"Expected strong ROC-AUC, got {clf_metrics['roc_auc']}"
    assert 0.0 <= clf_metrics["brier_score"] <= 0.25


def test_artifact_loading_and_multi_horizon_forecast_shapes(telemetry_df: pd.DataFrame) -> None:
    service = GridFaultMLService(artifacts_dir=DEFAULT_ARTIFACTS_DIR)
    service.load_artifacts()

    assert service.metrics, "Expected loaded metrics.json to be non-empty"

    for feeder_id in ("FDR-01", "FDR-03"):
        for horizon in (24, 48, 72):
            result = service.forecast_load(telemetry_df, feeder_id=feeder_id, horizon_hours=horizon)
            assert result["feeder_id"] == feeder_id
            assert result["horizon_hours"] == horizon
            points = result["points"]
            assert len(points) == horizon
            assert [p["step_hour"] for p in points] == list(range(1, horizon + 1))

            for pt in points:
                assert pt["predicted_load_mw"] > 0.0
                assert pt["lower_mw"] <= pt["predicted_load_mw"] <= pt["upper_mw"]

            summary = result["summary"]
            assert summary["min_mw"] <= summary["mean_mw"] <= summary["peak_mw"]


def test_fault_probability_bounds_and_risk_tiers(telemetry_df: pd.DataFrame) -> None:
    service = GridFaultMLService(artifacts_dir=DEFAULT_ARTIFACTS_DIR)
    service.load_artifacts()

    # Check tier helper boundaries
    assert classify_risk_tier(0.0) == "Low"
    assert classify_risk_tier(14.9) == "Low"
    assert classify_risk_tier(15.0) == "Moderate"
    assert classify_risk_tier(40.0) == "High"
    assert classify_risk_tier(70.0) == "Critical"

    fdr_df = (
        telemetry_df[telemetry_df["feeder_id"] == "FDR-03"]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    nominal_idx = int(fdr_df.index[(fdr_df["fault_within_4h"] == 0) & (fdr_df["fault_occurred"] == 0)][50])
    precursor_indices = fdr_df.index[(fdr_df["fault_within_4h"] == 1) & (fdr_df["fault_occurred"] == 0)].tolist()
    assert precursor_indices, "Expected pre-fault rows in telemetry dataset"

    nominal_pred = service.predict_fault_risk(fdr_df.iloc[: nominal_idx + 1], feeder_id="FDR-03")
    assert 0.0 <= nominal_pred["fault_probability"] <= 1.0
    assert 0.0 <= nominal_pred["fault_probability_pct"] <= 100.0
    assert nominal_pred["risk_tier"] in VALID_RISK_TIERS

    precursor_probs = []
    for idx in precursor_indices[:5]:
        pred = service.predict_fault_risk(fdr_df.iloc[: int(idx) + 1], feeder_id="FDR-03")
        assert 0.0 <= pred["fault_probability"] <= 1.0
        assert 0.0 <= pred["fault_probability_pct"] <= 100.0
        assert pred["risk_tier"] in VALID_RISK_TIERS
        assert len(pred["driver_summaries"]) == 5
        assert isinstance(pred["alert_message"], str) and len(pred["alert_message"]) > 10
        precursor_probs.append(pred["fault_probability"])

    assert max(precursor_probs) > nominal_pred["fault_probability"]


def test_explainability_pred_contrib_additivity(telemetry_df: pd.DataFrame) -> None:
    service = GridFaultMLService(artifacts_dir=DEFAULT_ARTIFACTS_DIR)
    service.load_artifacts()

    fdr_df = (
        telemetry_df[telemetry_df["feeder_id"] == "FDR-04"]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    target_idx = int(fdr_df.index[fdr_df["fault_within_4h"] == 1][0])
    result = service.predict_fault_risk(
        fdr_df.iloc[: target_idx + 1],
        feeder_id="FDR-04",
        top_k_drivers=5,
    )

    contributions = result["contributions"]
    assert len(contributions) == len(FAULT_RISK_FEATURES)
    assert len(result["top_drivers"]) == 5

    # Verify top drivers are ordered by descending absolute calibrated contribution.
    abs_vals = [abs(item["calibrated_contribution"]) for item in contributions]
    assert abs_vals == sorted(abs_vals, reverse=True)

    # Exact SHAP-style additivity check in raw log-odds space.
    raw_sum = sum(item["raw_contribution"] for item in contributions) + result["raw_base_value"]
    assert math.isclose(raw_sum, result["raw_margin"], abs_tol=1e-4)

    # Exact additivity check in Platt-calibrated log-odds space.
    cal_sum = sum(item["calibrated_contribution"] for item in contributions) + result["calibrated_base_value"]
    assert math.isclose(cal_sum, result["calibrated_margin"], abs_tol=1e-4)

    # Verify calibrated margin maps directly to returned probability via sigmoid.
    expected_prob = 1.0 / (1.0 + math.exp(-cal_sum))
    assert math.isclose(expected_prob, result["fault_probability"], abs_tol=1e-5)
