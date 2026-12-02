"""Integration tests for GridFault FastAPI endpoints, engines, and SQLite persistence."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db import init_db, list_mitigation_logs, list_simulation_runs
from backend.app.main import app
from backend.app.services.simulator import load_telemetry_frame


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_gridfault.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    init_db(db_url)
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_cors(client: TestClient) -> None:
    resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert body["dataset_rows"] == 8640
    assert body["feeders_count"] == 4
    assert body["database_backend"] == "sqlite"
    assert "access-control-allow-origin" in {k.lower() for k in resp.headers.keys()}


def test_feeders_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/feeders")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 4
    feeder_ids = [f["feeder_id"] for f in body["feeders"]]
    assert feeder_ids == ["FDR-01", "FDR-02", "FDR-03", "FDR-04"]
    for feeder in body["feeders"]:
        assert 0.0 <= feeder["fault_probability_pct"] <= 100.0
        assert feeder["risk_tier"] in {"Low", "Moderate", "High", "Critical"}
        assert feeder["voltage_pu"] > 0.5
    assert "load_forecasting" in body["model_metrics"]


def test_forecast_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/forecast", params={"feeder_id": "FDR-02", "horizon_hours": 48, "history_hours": 24})
    assert resp.status_code == 200
    body = resp.json()
    assert body["feeder_id"] == "FDR-02"
    assert body["horizon_hours"] == 48
    assert len(body["points"]) == 48
    assert len(body["recent_history"]) == 24
    for pt in body["points"]:
        assert pt["lower_mw"] <= pt["predicted_load_mw"] <= pt["upper_mw"]

    not_found = client.get("/api/v1/forecast", params={"feeder_id": "FDR-99", "horizon_hours": 24})
    assert not_found.status_code == 404


def test_stress_endpoint(client: TestClient) -> None:
    resp_all = client.get("/api/v1/stress")
    assert resp_all.status_code == 200
    all_body = resp_all.json()
    assert all_body["count"] == 4

    df = load_telemetry_frame()
    fault_ts = str(df[(df["feeder_id"] == "FDR-03") & (df["fault_occurred"] == 1)].iloc[0]["timestamp"])
    resp_one = client.get("/api/v1/stress", params={"feeder_id": "FDR-03", "timestamp": fault_ts})
    assert resp_one.status_code == 200
    one_body = resp_one.json()
    assert one_body["count"] == 1
    diag = one_body["feeders"][0]
    assert diag["feeder_id"] == "FDR-03"
    assert 0.0 <= diag["stress_index"] <= 100.0
    assert isinstance(diag["threshold_breaches"], list)


def test_simulate_endpoint_and_db_persistence(client: TestClient) -> None:
    # 1. Heatwave + load surge stress test
    stress_payload = {
        "feeder_id": "FDR-03",
        "ambient_temp_delta_c": 12.0,
        "load_surge_pct": 35.0,
        "load_transfer_pct": 0.0,
        "notes": "API heatwave + surge test",
    }
    resp1 = client.post("/api/v1/simulate", json=stress_payload)
    assert resp1.status_code == 200
    sim1 = resp1.json()
    assert sim1["deltas"]["thermal_ratio_delta"] > 0.0
    assert sim1["deltas"]["transformer_temp_delta_c"] > 0.0
    assert sim1["deltas"]["voltage_pu_delta"] < 0.0
    assert sim1["simulated"]["fault_probability_pct"] >= sim1["baseline"]["fault_probability_pct"]

    # 2. Feeder load transfer test with target feeder N-1 check
    transfer_payload = {
        "feeder_id": "FDR-03",
        "ambient_temp_delta_c": 0.0,
        "load_surge_pct": 0.0,
        "load_transfer_pct": 25.0,
        "target_feeder_id": "FDR-01",
        "notes": "API N-1 load transfer test",
    }
    resp2 = client.post("/api/v1/simulate", json=transfer_payload)
    assert resp2.status_code == 200
    sim2 = resp2.json()
    assert sim2["deltas"]["thermal_ratio_delta"] < 0.0
    assert sim2["target_feeder_impact"] is not None
    assert sim2["target_feeder_impact"]["target_feeder_id"] == "FDR-01"

    # Verify runs persisted to SQLite
    runs = list_simulation_runs(feeder_id="FDR-03")
    assert len(runs) == 2
    audit_resp = client.get("/api/v1/simulations", params={"feeder_id": "FDR-03"})
    assert audit_resp.status_code == 200
    assert audit_resp.json()["count"] == 2


def test_mitigate_endpoint_and_db_persistence(client: TestClient) -> None:
    payload = {
        "feeder_id": "FDR-03",
        "ambient_temp_delta_c": 10.0,
        "load_surge_pct": 30.0,
        "sort_by": "composite",
        "auto_execute_top": True,
        "operator_id": "pytest-operator",
    }
    resp = client.post("/api/v1/mitigate", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["feeder_id"] == "FDR-03"
    assert body["persisted_count"] == 3
    assert body["recommended_action"] is not None
    assert body["executed_action"] is not None
    assert body["executed_action"]["status"] == "executed"

    action_types = {a["action_type"] for a in body["actions"]}
    assert {"capacitor_bank_switching", "feeder_load_transfer", "scheduled_load_shedding"} <= action_types

    logs = list_mitigation_logs(feeder_id="FDR-03")
    assert len(logs) == 3
    executed_logs = [item for item in logs if item["status"] == "executed"]
    assert len(executed_logs) == 1

    audit_resp = client.get("/api/v1/mitigations", params={"feeder_id": "FDR-03"})
    assert audit_resp.status_code == 200
    assert audit_resp.json()["count"] == 3


def test_explain_endpoint_and_additivity(client: TestClient) -> None:
    df = load_telemetry_frame()
    pre_fault_ts = str(df[(df["feeder_id"] == "FDR-04") & (df["fault_within_4h"] == 1)].iloc[0]["timestamp"])

    resp = client.get("/api/v1/explain", params={"feeder_id": "FDR-04", "timestamp": pre_fault_ts, "top_k": 6})
    assert resp.status_code == 200
    body = resp.json()
    assert body["feeder_id"] == "FDR-04"
    assert 0.0 <= body["fault_probability_pct"] <= 100.0
    assert body["risk_tier"] in {"Low", "Moderate", "High", "Critical"}
    assert len(body["top_drivers"]) == 6
    assert len(body["driver_summaries"]) == 6

    cal_sum = sum(c["calibrated_contribution"] for c in body["contributions"]) + body["calibrated_base_value"]
    assert math.isclose(cal_sum, body["calibrated_margin"], abs_tol=1e-4)
