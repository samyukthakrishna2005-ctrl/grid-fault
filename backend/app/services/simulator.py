"""Digital-Twin what-if simulation service for distribution feeders and transformers."""

from __future__ import annotations

import math
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.db import save_simulation_run
from backend.app.ml.features import FEEDER_DEFAULT_RATED_CURRENT, NOMINAL_KV, normalize_telemetry_df
from backend.app.ml.inference import GridFaultMLService, get_ml_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TELEMETRY_PATH = PROJECT_ROOT / "backend" / "data" / "grid_telemetry.parquet"

# Typical distribution feeder reactance in ohms at 13.8 kV for reactive voltage-support sensitivity.
FEEDER_REACTANCE_OHMS = 0.48
VOLTAGE_PU_MIN = 0.95
VOLTAGE_PU_MAX = 1.05
THERMAL_RATIO_SAFE_MAX = 0.95
TRANSFORMER_TEMP_WARN_C = 85.0
TRANSFORMER_TEMP_LIMIT_C = 105.0


@lru_cache(maxsize=2)
def load_telemetry_frame(data_path: str = str(DEFAULT_TELEMETRY_PATH)) -> pd.DataFrame:
    """Load and normalize the GridFault telemetry Parquet dataset."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry parquet file not found at {path}")
    return normalize_telemetry_df(pd.read_parquet(path))


def _select_feeder_window(
    df: pd.DataFrame,
    feeder_id: str,
    timestamp: str | None = None,
    window_hours: int = 24,
) -> pd.DataFrame:
    """Return trailing telemetry window for feeder_id ending at timestamp (or latest)."""
    norm_df = normalize_telemetry_df(df)
    fdf = norm_df[norm_df["feeder_id"] == feeder_id].sort_values("timestamp").reset_index(drop=True)
    if fdf.empty:
        raise ValueError(f"Unknown feeder_id={feeder_id!r}")

    if timestamp is not None:
        target_ts = pd.Timestamp(timestamp)
        if target_ts.tzinfo is None:
            target_ts = target_ts.tz_localize("UTC")
        else:
            target_ts = target_ts.tz_convert("UTC")
        sub = fdf[fdf["timestamp"] <= target_ts]
        if sub.empty:
            raise ValueError(f"No telemetry at or before timestamp={timestamp!r} for {feeder_id}")
        fdf = sub.reset_index(drop=True)

    return fdf.tail(max(window_hours, 6)).reset_index(drop=True)


def _compute_health_score(
    transformer_temp_c: float,
    thd_pct: float,
    phase_imbalance_pct: float,
    voltage_pu: float,
    baseline_health: float,
    baseline_tx_temp: float,
    baseline_thd: float,
    baseline_imbalance: float,
    baseline_voltage_pu: float,
) -> float:
    """Propagate physical stress deltas into composite asset health_score in [5, 100]."""
    def _stress(temp_c: float, thd: float, imb: float, v_pu: float) -> float:
        return (
            max(temp_c - 75.0, 0.0) * 0.65
            + max(thd - 4.0, 0.0) * 2.2
            + max(imb - 4.0, 0.0) * 1.4
            + max(0.96 - v_pu, 0.0) * 120.0
        )

    base_s = _stress(baseline_tx_temp, baseline_thd, baseline_imbalance, baseline_voltage_pu)
    sim_s = _stress(transformer_temp_c, thd_pct, phase_imbalance_pct, voltage_pu)
    return float(np.clip(baseline_health - (sim_s - base_s), 5.0, 100.0))


def _state_snapshot(row: pd.Series, risk: dict[str, Any]) -> dict[str, Any]:
    """Build standardized electrical, thermal, and ML risk snapshot dictionary."""
    rated_a = float(row.get("rated_current_a", FEEDER_DEFAULT_RATED_CURRENT.get(str(row["feeder_id"]), 500.0)))
    voltage_kv = float(row["voltage_kv"])
    current_a = float(row["current_a"])
    return {
        "feeder_id": str(row["feeder_id"]),
        "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
        "rated_current_a": round(rated_a, 2),
        "thermal_ratio": round(current_a / rated_a, 4),
        "transformer_temp_c": round(float(row["transformer_temp_c"]), 2),
        "ambient_temp_c": round(float(row["ambient_temp_c"]), 2),
        "voltage_kv": round(voltage_kv, 4),
        "voltage_pu": round(voltage_kv / NOMINAL_KV, 4),
        "current_a": round(current_a, 2),
        "active_power_mw": round(float(row["active_power_mw"]), 4),
        "reactive_power_mvar": round(float(row["reactive_power_mvar"]), 4),
        "power_factor": round(float(row["power_factor"]), 4),
        "thd_pct": round(float(row["thd_pct"]), 3),
        "neutral_current_a": round(float(row["neutral_current_a"]), 2),
        "phase_imbalance_pct": round(float(row["phase_imbalance_pct"]), 3),
        "health_score": round(float(row["health_score"]), 2),
        "fault_probability_pct": float(risk["fault_probability_pct"]),
        "risk_tier": str(risk["risk_tier"]),
        "top_drivers": risk["top_drivers"],
        "alert_message": risk["alert_message"],
    }


def simulate_scenario(
    feeder_id: str,
    ambient_temp_delta_c: float = 0.0,
    load_surge_pct: float = 0.0,
    load_transfer_pct: float = 0.0,
    target_feeder_id: str | None = None,
    capacitor_bank_mvar: float = 0.0,
    ltc_tap_pu: float = 0.0,
    cooling_boost_c: float = 0.0,
    timestamp: str | None = None,
    df: pd.DataFrame | None = None,
    ml_service: GridFaultMLService | None = None,
    persist: bool = True,
    database_url: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Run a counterfactual Digital-Twin simulation and return baseline vs. simulated grid state."""
    if load_transfer_pct < 0.0 or load_transfer_pct > 75.0:
        raise ValueError(f"load_transfer_pct must be in [0, 75], got {load_transfer_pct}")
    if load_surge_pct < -60.0 or load_surge_pct > 150.0:
        raise ValueError(f"load_surge_pct must be in [-60, 150], got {load_surge_pct}")

    telemetry = load_telemetry_frame() if df is None else normalize_telemetry_df(df)
    service = get_ml_service() if ml_service is None else ml_service

    window = _select_feeder_window(telemetry, feeder_id=feeder_id, timestamp=timestamp, window_hours=24)
    base_row = window.iloc[-1].copy()
    base_risk = service.predict_fault_risk(window, feeder_id=feeder_id, top_k_drivers=5)
    baseline = _state_snapshot(base_row, base_risk)

    rated_a = float(base_row["rated_current_a"])
    base_v_kv = float(base_row["voltage_kv"])
    base_v_pu = base_v_kv / NOMINAL_KV
    base_i_a = float(base_row["current_a"])
    base_ratio = base_i_a / rated_a
    base_mw = float(base_row["active_power_mw"])
    base_mvar = float(base_row["reactive_power_mvar"])
    base_amb = float(base_row["ambient_temp_c"])
    base_tx_temp = float(base_row["transformer_temp_c"])
    base_thd = float(base_row["thd_pct"])
    base_imb = float(base_row["phase_imbalance_pct"])
    base_neutral = float(base_row["neutral_current_a"])
    base_health = float(base_row["health_score"])

    # Net active power multiplier combines load surge and feeder-to-feeder offload transfer.
    net_load_factor = max(0.10, (1.0 + load_surge_pct / 100.0) * (1.0 - load_transfer_pct / 100.0))
    sim_mw = base_mw * net_load_factor
    sim_mvar = max(0.05, base_mvar * net_load_factor - capacitor_bank_mvar)
    sim_mva = math.hypot(sim_mw, sim_mvar)
    sim_pf = float(np.clip(sim_mw / max(sim_mva, 1e-6), 0.55, 0.999))

    # Coupled AC voltage-current fixed-point solve (3 iterations).
    d_v_cap = (capacitor_bank_mvar * FEEDER_REACTANCE_OHMS) / NOMINAL_KV
    d_v_ltc = ltc_tap_pu * NOMINAL_KV
    sim_v_kv = base_v_kv
    sim_i_a = base_i_a * net_load_factor
    for _ in range(3):
        sim_i_a = float(np.clip((sim_mva * 1000.0) / (math.sqrt(3.0) * max(sim_v_kv, 6.0)), 10.0, 1500.0))
        sim_ratio_tmp = sim_i_a / rated_a
        d_v_load = -0.28 * (sim_ratio_tmp - base_ratio)
        sim_v_kv = float(np.clip(base_v_kv + d_v_load + d_v_cap + d_v_ltc, 6.0, NOMINAL_KV * 1.08))

    sim_v_pu = sim_v_kv / NOMINAL_KV
    sim_ratio = sim_i_a / rated_a
    sim_amb = base_amb + ambient_temp_delta_c

    # 4-hour thermal response combining steady-state winding/oil rise with cooling boost.
    base_steady_rise = 16.0 + 28.0 * (base_ratio ** 1.7)
    sim_steady_rise = 16.0 + 28.0 * (sim_ratio ** 1.7) - cooling_boost_c
    thermal_horizon_factor = 1.0 - math.exp(-4.0 / 2.5)  # ~0.798 over 4h horizon
    target_tx_temp = base_tx_temp + ambient_temp_delta_c + (sim_steady_rise - base_steady_rise)
    sim_tx_temp = float(np.clip(base_tx_temp + thermal_horizon_factor * (target_tx_temp - base_tx_temp), 5.0, 160.0))

    sim_thd = float(np.clip(base_thd + 1.3 * (sim_ratio - base_ratio) - 0.12 * capacitor_bank_mvar, 0.5, 25.0))
    sim_imb = float(np.clip(base_imb + 0.9 * (sim_ratio - base_ratio), 0.2, 45.0))
    sim_neutral = float(
        np.clip(base_neutral + 0.028 * (sim_i_a - base_i_a) + 0.45 * (sim_imb - base_imb), 0.5, 250.0)
    )
    sim_health = _compute_health_score(
        transformer_temp_c=sim_tx_temp,
        thd_pct=sim_thd,
        phase_imbalance_pct=sim_imb,
        voltage_pu=sim_v_pu,
        baseline_health=base_health,
        baseline_tx_temp=base_tx_temp,
        baseline_thd=base_thd,
        baseline_imbalance=base_imb,
        baseline_voltage_pu=base_v_pu,
    )

    sim_window = window.copy()
    last_idx = sim_window.index[-1]
    sim_window.loc[last_idx, "voltage_kv"] = sim_v_kv
    sim_window.loc[last_idx, "current_a"] = sim_i_a
    sim_window.loc[last_idx, "load_ratio"] = sim_ratio
    sim_window.loc[last_idx, "active_power_mw"] = sim_mw
    sim_window.loc[last_idx, "load_mw"] = sim_mw
    sim_window.loc[last_idx, "reactive_power_mvar"] = sim_mvar
    sim_window.loc[last_idx, "power_factor"] = sim_pf
    sim_window.loc[last_idx, "thd_pct"] = sim_thd
    sim_window.loc[last_idx, "neutral_current_a"] = sim_neutral
    sim_window.loc[last_idx, "phase_imbalance_pct"] = sim_imb
    sim_window.loc[last_idx, "ambient_temp_c"] = sim_amb
    sim_window.loc[last_idx, "transformer_temp_c"] = sim_tx_temp
    sim_window.loc[last_idx, "health_score"] = sim_health

    sim_risk = service.predict_fault_risk(sim_window, feeder_id=feeder_id, top_k_drivers=5)
    simulated = _state_snapshot(sim_window.loc[last_idx], sim_risk)

    deltas = {
        "thermal_ratio_delta": round(simulated["thermal_ratio"] - baseline["thermal_ratio"], 4),
        "transformer_temp_delta_c": round(simulated["transformer_temp_c"] - baseline["transformer_temp_c"], 2),
        "voltage_pu_delta": round(simulated["voltage_pu"] - baseline["voltage_pu"], 4),
        "active_power_delta_mw": round(simulated["active_power_mw"] - baseline["active_power_mw"], 4),
        "health_score_delta": round(simulated["health_score"] - baseline["health_score"], 2),
        "fault_probability_delta_pct": round(
            simulated["fault_probability_pct"] - baseline["fault_probability_pct"], 2
        ),
    }

    target_impact: dict[str, Any] | None = None
    target_safe = True
    warnings: list[str] = []

    if target_feeder_id and load_transfer_pct > 0.0 and target_feeder_id != feeder_id:
        transferred_mw = base_mw * (1.0 + load_surge_pct / 100.0) * (load_transfer_pct / 100.0)
        target_win = _select_feeder_window(telemetry, feeder_id=target_feeder_id, timestamp=timestamp, window_hours=24)
        target_base_mw = max(float(target_win.iloc[-1]["active_power_mw"]), 0.1)
        target_surge_pct = (transferred_mw / target_base_mw) * 100.0
        target_sim = simulate_scenario(
            feeder_id=target_feeder_id,
            ambient_temp_delta_c=ambient_temp_delta_c,
            load_surge_pct=target_surge_pct,
            load_transfer_pct=0.0,
            timestamp=timestamp,
            df=telemetry,
            ml_service=service,
            persist=False,
        )
        t_sim = target_sim["simulated"]
        target_safe = (
            VOLTAGE_PU_MIN <= t_sim["voltage_pu"] <= VOLTAGE_PU_MAX
            and t_sim["thermal_ratio"] <= THERMAL_RATIO_SAFE_MAX
        )
        if not target_safe:
            warnings.append(
                f"Receiving feeder {target_feeder_id} violates N-1 headroom "
                f"(thermal_ratio={t_sim['thermal_ratio']:.2f}, voltage_pu={t_sim['voltage_pu']:.3f})."
            )
        target_impact = {
            "target_feeder_id": target_feeder_id,
            "transferred_mw": round(transferred_mw, 4),
            "baseline": target_sim["baseline"],
            "simulated": t_sim,
            "n_minus_1_safe": target_safe,
        }

    voltage_ok = VOLTAGE_PU_MIN <= simulated["voltage_pu"] <= VOLTAGE_PU_MAX
    thermal_ok = simulated["thermal_ratio"] <= THERMAL_RATIO_SAFE_MAX and simulated["transformer_temp_c"] < TRANSFORMER_TEMP_LIMIT_C
    if not voltage_ok:
        warnings.append(
            f"Simulated voltage {simulated['voltage_pu']:.3f} pu is outside ±5% band [{VOLTAGE_PU_MIN}, {VOLTAGE_PU_MAX}]."
        )
    if simulated["thermal_ratio"] > THERMAL_RATIO_SAFE_MAX:
        warnings.append(f"Simulated thermal ratio {simulated['thermal_ratio']:.2f} exceeds {THERMAL_RATIO_SAFE_MAX:.2f} pu limit.")
    if simulated["transformer_temp_c"] >= TRANSFORMER_TEMP_WARN_C:
        warnings.append(f"Transformer temperature {simulated['transformer_temp_c']:.1f}°C exceeds {TRANSFORMER_TEMP_WARN_C:.0f}°C warning.")

    run_uid = str(uuid.uuid4())
    scenario = {
        "ambient_temp_delta_c": float(ambient_temp_delta_c),
        "load_surge_pct": float(load_surge_pct),
        "load_transfer_pct": float(load_transfer_pct),
        "target_feeder_id": target_feeder_id,
        "capacitor_bank_mvar": float(capacitor_bank_mvar),
        "ltc_tap_pu": float(ltc_tap_pu),
        "cooling_boost_c": float(cooling_boost_c),
    }

    if persist:
        save_simulation_run(
            feeder_id=feeder_id,
            ambient_temp_delta_c=ambient_temp_delta_c,
            load_surge_pct=load_surge_pct,
            load_transfer_pct=load_transfer_pct,
            baseline=baseline,
            simulated=simulated,
            deltas=deltas,
            target_feeder_id=target_feeder_id,
            notes=notes,
            run_uuid=run_uid,
            database_url=database_url,
        )

    return {
        "run_uuid": run_uid,
        "feeder_id": feeder_id,
        "timestamp": baseline["timestamp"],
        "scenario": scenario,
        "baseline": baseline,
        "simulated": simulated,
        "deltas": deltas,
        "guardrails": {
            "voltage_within_limits": voltage_ok,
            "thermal_within_limits": thermal_ok,
            "n_minus_1_safe": target_safe,
            "warnings": warnings,
        },
        "target_feeder_impact": target_impact,
    }
