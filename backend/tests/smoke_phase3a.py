"""Smoke test script verifying Phase 3A persistence, Digital-Twin simulator, and Mitigation engine."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db import (
    init_db,
    list_mitigation_logs,
    list_simulation_runs,
    list_telemetry_snapshots,
    save_telemetry_snapshot,
)
from backend.app.services.mitigation import log_and_execute_mitigation, recommend_mitigations
from backend.app.services.simulator import load_telemetry_frame, simulate_scenario


def main() -> None:
    df = load_telemetry_frame()

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "smoke_gridfault.db"
        db_url = f"sqlite:///{db_path.as_posix()}"
        init_db(db_url)

        # 1. Verify telemetry snapshot persistence.
        sample_row = df[df["feeder_id"] == "FDR-03"].iloc[-1]
        inserted = save_telemetry_snapshot(
            {
                "timestamp_utc": str(sample_row["timestamp"]),
                "feeder_id": str(sample_row["feeder_id"]),
                "substation_id": str(sample_row["substation_id"]),
                "voltage_kv": float(sample_row["voltage_kv"]),
                "current_a": float(sample_row["current_a"]),
                "active_power_mw": float(sample_row["active_power_mw"]),
                "reactive_power_mvar": float(sample_row["reactive_power_mvar"]),
                "power_factor": float(sample_row["power_factor"]),
                "thd_pct": float(sample_row["thd_pct"]),
                "neutral_current_a": float(sample_row["neutral_current_a"]),
                "phase_imbalance_pct": float(sample_row["phase_imbalance_pct"]),
                "ambient_temp_c": float(sample_row["ambient_temp_c"]),
                "transformer_temp_c": float(sample_row["transformer_temp_c"]),
                "health_score": float(sample_row["health_score"]),
                "fault_probability_pct": 12.5,
                "risk_tier": "Low",
            },
            database_url=db_url,
        )
        assert inserted == 1
        assert len(list_telemetry_snapshots(feeder_id="FDR-03", database_url=db_url)) == 1

        # Pick an elevated pre-fault timestamp on FDR-03 for realistic mitigation testing.
        pre_fault_rows = df[(df["feeder_id"] == "FDR-03") & (df["fault_within_4h"] == 1) & (df["fault_occurred"] == 0)]
        assert not pre_fault_rows.empty
        stress_ts = str(pre_fault_rows.iloc[0]["timestamp"])

        # 2. Verify Digital-Twin heatwave + surge scenario.
        stress_sim = simulate_scenario(
            feeder_id="FDR-03",
            ambient_temp_delta_c=12.0,
            load_surge_pct=35.0,
            load_transfer_pct=0.0,
            timestamp=stress_ts,
            df=df,
            persist=True,
            database_url=db_url,
            notes="Smoke test heatwave + load surge",
        )
        assert stress_sim["deltas"]["thermal_ratio_delta"] > 0.0
        assert stress_sim["deltas"]["transformer_temp_delta_c"] > 0.0
        assert stress_sim["deltas"]["voltage_pu_delta"] < 0.0
        assert 0.0 <= stress_sim["simulated"]["fault_probability_pct"] <= 100.0

        # 3. Verify Digital-Twin feeder-to-feeder load transfer scenario.
        transfer_sim = simulate_scenario(
            feeder_id="FDR-03",
            ambient_temp_delta_c=0.0,
            load_surge_pct=0.0,
            load_transfer_pct=25.0,
            target_feeder_id="FDR-01",
            timestamp=stress_ts,
            df=df,
            persist=True,
            database_url=db_url,
            notes="Smoke test 25% load transfer to FDR-01",
        )
        assert transfer_sim["deltas"]["thermal_ratio_delta"] < 0.0
        assert transfer_sim["deltas"]["transformer_temp_delta_c"] < 0.0
        assert transfer_sim["target_feeder_impact"] is not None
        assert len(list_simulation_runs(feeder_id="FDR-03", database_url=db_url)) == 2

        # 4. Verify Automated Mitigation optimizer ranking and execution logging.
        plan = recommend_mitigations(
            feeder_id="FDR-03",
            ambient_temp_delta_c=10.0,
            load_surge_pct=30.0,
            timestamp=stress_ts,
            sort_by="composite",
            df=df,
            persist_top_n=3,
            database_url=db_url,
        )
        action_types = {a["action_type"] for a in plan["actions"]}
        assert {"capacitor_bank_switching", "feeder_load_transfer", "scheduled_load_shedding"} <= action_types
        top_action = plan["recommended_action"]
        assert top_action is not None

        executed = log_and_execute_mitigation(
            top_action,
            status="executed",
            operator_id="smoke-operator",
            database_url=db_url,
        )
        assert executed["status"] == "executed"
        logs = list_mitigation_logs(feeder_id="FDR-03", database_url=db_url)
        assert len(logs) == 3

        print("Phase 3A smoke test PASSED:")
        print(
            f"  [Simulator Heatwave+Surge] FDR-03 @ {stress_ts}: "
            f"thermal_ratio {stress_sim['baseline']['thermal_ratio']:.3f} -> {stress_sim['simulated']['thermal_ratio']:.3f}, "
            f"tx_temp {stress_sim['baseline']['transformer_temp_c']:.2f}C -> {stress_sim['simulated']['transformer_temp_c']:.2f}C, "
            f"v_pu {stress_sim['baseline']['voltage_pu']:.4f} -> {stress_sim['simulated']['voltage_pu']:.4f}, "
            f"risk {stress_sim['baseline']['fault_probability_pct']:.2f}% -> {stress_sim['simulated']['fault_probability_pct']:.2f}%"
        )
        print(
            f"  [Simulator Load Transfer 25% -> FDR-01]: "
            f"thermal_ratio {transfer_sim['baseline']['thermal_ratio']:.3f} -> {transfer_sim['simulated']['thermal_ratio']:.3f}, "
            f"tx_temp {transfer_sim['baseline']['transformer_temp_c']:.2f}C -> {transfer_sim['simulated']['transformer_temp_c']:.2f}C, "
            f"N-1 safe={transfer_sim['guardrails']['n_minus_1_safe']}"
        )
        print("  [Mitigation Top 3 Ranked Actions]:")
        for item in plan["actions"][:3]:
            print(
                f"    #{item['rank']} {item['title']} | "
                f"risk_reduction={item['fault_risk_reduction_pct']:+.2f}%, "
                f"cooling={item['cooling_delta_c']:+.2f}C, "
                f"cost=${item['estimated_cost_usd']:.2f}, "
                f"guardrails={item['guardrails_passed']}"
            )
        print(f"  [DB Audit] sim_runs=2, mitigation_logs={len(logs)}, telemetry_snapshots=1")


if __name__ == "__main__":
    main()
