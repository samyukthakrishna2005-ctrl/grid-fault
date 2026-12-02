"""FastAPI application exposing GridFault telemetry, forecasting, stress, simulation, mitigation, and explainability APIs."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.app.db import (
    get_database_url,
    init_db,
    list_mitigation_logs,
    list_simulation_runs,
    update_mitigation_status,
)
from backend.app.ml.features import NOMINAL_KV
from backend.app.ml.inference import get_ml_service
from backend.app.schemas import (
    ExplainResponse,
    FeedersResponse,
    FeederStressDiagnostics,
    FeederSummary,
    ForecastResponse,
    HealthResponse,
    HistoryPoint,
    MitigateRequest,
    MitigateResponse,
    SimulateRequest,
    SimulateResponse,
    StressResponse,
    ThresholdBreach,
)
from backend.app.services.mitigation import log_and_execute_mitigation, recommend_mitigations
from backend.app.services.simulator import (
    TRANSFORMER_TEMP_LIMIT_C,
    TRANSFORMER_TEMP_WARN_C,
    load_telemetry_frame,
    simulate_scenario,
)


def _evaluate_threshold_breaches(row: pd.Series) -> list[ThresholdBreach]:
    """Identify physical IEEE/thermal threshold breaches for a telemetry observation."""
    breaches: list[ThresholdBreach] = []
    v_pu = float(row["voltage_kv"]) / NOMINAL_KV
    tx_temp = float(row["transformer_temp_c"])
    thd = float(row["thd_pct"])
    imb = float(row["phase_imbalance_pct"])
    neutral = float(row["neutral_current_a"])
    ratio = float(row["load_ratio"])

    if tx_temp >= TRANSFORMER_TEMP_WARN_C:
        severity = "critical" if tx_temp >= TRANSFORMER_TEMP_LIMIT_C else "warning"
        breaches.append(
            ThresholdBreach(
                metric="transformer_temp_c",
                value=round(tx_temp, 2),
                limit=TRANSFORMER_TEMP_LIMIT_C if severity == "critical" else TRANSFORMER_TEMP_WARN_C,
                unit="°C",
                severity=severity,
                message=f"Transformer oil/winding temp {tx_temp:.1f}°C exceeds {severity} limit.",
            )
        )
    if ratio >= 0.90:
        breaches.append(
            ThresholdBreach(
                metric="thermal_ratio",
                value=round(ratio, 4),
                limit=0.90,
                unit="pu",
                severity="critical" if ratio >= 1.0 else "warning",
                message=f"Feeder loading ratio {ratio:.2f} pu indicates thermal congestion.",
            )
        )
    if v_pu < 0.95 or v_pu > 1.05:
        breaches.append(
            ThresholdBreach(
                metric="voltage_pu",
                value=round(v_pu, 4),
                limit=0.95 if v_pu < 0.95 else 1.05,
                unit="pu",
                severity="warning",
                message=f"Bus voltage {v_pu:.3f} pu is outside ANSI ±5% band.",
            )
        )
    if thd > 5.0:
        breaches.append(
            ThresholdBreach(
                metric="thd_pct",
                value=round(thd, 2),
                limit=5.0,
                unit="%",
                severity="critical" if thd > 8.0 else "warning",
                message=f"THD {thd:.2f}% exceeds IEEE-519 5.0% distribution threshold.",
            )
        )
    if imb > 3.5:
        breaches.append(
            ThresholdBreach(
                metric="phase_imbalance_pct",
                value=round(imb, 2),
                limit=3.5,
                unit="%",
                severity="critical" if imb > 6.0 else "warning",
                message=f"Phase imbalance {imb:.2f}% exceeds 3.5% threshold.",
            )
        )
    if neutral > 35.0:
        breaches.append(
            ThresholdBreach(
                metric="neutral_current_a",
                value=round(neutral, 2),
                limit=35.0,
                unit="A",
                severity="critical" if neutral > 60.0 else "warning",
                message=f"Neutral current {neutral:.1f} A indicates elevated ground/unbalance return.",
            )
        )
    return breaches


def _select_feeder_window(
    df: pd.DataFrame,
    feeder_id: str,
    timestamp: str | None = None,
    window_hours: int = 24,
) -> pd.DataFrame:
    fdf = df[df["feeder_id"] == feeder_id].sort_values("timestamp").reset_index(drop=True)
    if fdf.empty:
        raise HTTPException(status_code=404, detail=f"Feeder {feeder_id!r} not found.")
    if timestamp is not None:
        try:
            target_ts = pd.Timestamp(timestamp)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid timestamp: {timestamp!r}") from exc
        if target_ts.tzinfo is None:
            target_ts = target_ts.tz_localize("UTC")
        else:
            target_ts = target_ts.tz_convert("UTC")
        sub = fdf[fdf["timestamp"] <= target_ts]
        if sub.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No telemetry found for {feeder_id} at or before {timestamp!r}.",
            )
        fdf = sub.reset_index(drop=True)
    return fdf.tail(max(window_hours, 6)).reset_index(drop=True)


def _compute_stress_diagnostics(
    df: pd.DataFrame,
    feeder_id: str,
    timestamp: str | None = None,
) -> FeederStressDiagnostics:
    ml_service = get_ml_service()
    window = _select_feeder_window(df, feeder_id=feeder_id, timestamp=timestamp, window_hours=24)
    row = window.iloc[-1]
    risk = ml_service.predict_fault_risk(window, feeder_id=feeder_id, top_k_drivers=5)

    v_kv = float(row["voltage_kv"])
    v_pu = v_kv / NOMINAL_KV
    ratio = float(row["load_ratio"])
    tx_temp = float(row["transformer_temp_c"])
    health = float(row["health_score"])
    breaches = _evaluate_threshold_breaches(row)
    stress_index = round(
        min(
            100.0,
            max(
                0.0,
                0.55 * (100.0 - health) + 0.45 * float(risk["fault_probability_pct"]),
            ),
        ),
        2,
    )

    return FeederStressDiagnostics(
        feeder_id=str(row["feeder_id"]),
        substation_id=str(row["substation_id"]),
        feeder_type=str(row["feeder_type"]),
        timestamp=pd.Timestamp(row["timestamp"]).isoformat(),
        thermal_ratio=round(ratio, 4),
        thermal_headroom_pct=round(max(0.0, (1.0 - ratio) * 100.0), 2),
        transformer_temp_c=round(tx_temp, 2),
        thermal_margin_c=round(TRANSFORMER_TEMP_LIMIT_C - tx_temp, 2),
        ambient_temp_c=round(float(row["ambient_temp_c"]), 2),
        voltage_kv=round(v_kv, 4),
        voltage_pu=round(v_pu, 4),
        voltage_sag_pct=round(((NOMINAL_KV - v_kv) / NOMINAL_KV) * 100.0, 3),
        power_factor=round(float(row["power_factor"]), 4),
        thd_pct=round(float(row["thd_pct"]), 3),
        neutral_current_a=round(float(row["neutral_current_a"]), 2),
        phase_imbalance_pct=round(float(row["phase_imbalance_pct"]), 3),
        health_score=round(health, 2),
        stress_index=stress_index,
        fault_probability_pct=float(risk["fault_probability_pct"]),
        risk_tier=str(risk["risk_tier"]),
        alert_message=str(risk["alert_message"]),
        threshold_breaches=breaches,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_telemetry_frame()
    get_ml_service()
    yield


app = FastAPI(
    title="GridFault Intelligence API",
    description="Distribution Grid Reliability, Load Forecasting, Digital-Twin Simulation, Automated Mitigation & Explainable Risk Platform",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins_env = os.getenv("CORS_ORIGINS", "*")
cors_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    df = load_telemetry_frame()
    ml_service = get_ml_service()
    db_url = get_database_url()
    backend_kind = "postgresql" if db_url.startswith(("postgresql://", "postgres://")) else "sqlite"
    return HealthResponse(
        status="ok",
        service="gridfault-api",
        version=app.version,
        models_loaded=bool(ml_service.metrics),
        dataset_rows=int(len(df)),
        feeders_count=int(df["feeder_id"].nunique()),
        database_backend=backend_kind,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/api/v1/feeders", response_model=FeedersResponse, tags=["telemetry"])
def list_feeders() -> FeedersResponse:
    df = load_telemetry_frame()
    ml_service = get_ml_service()
    summaries: list[FeederSummary] = []

    for feeder_id, fdf in df.groupby("feeder_id", sort=True):
        fdf_sorted = fdf.sort_values("timestamp").reset_index(drop=True)
        window = fdf_sorted.tail(24).reset_index(drop=True)
        row = window.iloc[-1]
        risk = ml_service.predict_fault_risk(window, feeder_id=str(feeder_id), top_k_drivers=3)
        v_kv = float(row["voltage_kv"])
        summaries.append(
            FeederSummary(
                feeder_id=str(feeder_id),
                substation_id=str(row["substation_id"]),
                feeder_type=str(row["feeder_type"]),
                rated_current_a=round(float(row["rated_current_a"]), 2),
                nominal_kv=NOMINAL_KV,
                latest_timestamp=pd.Timestamp(row["timestamp"]).isoformat(),
                active_power_mw=round(float(row["active_power_mw"]), 4),
                reactive_power_mvar=round(float(row["reactive_power_mvar"]), 4),
                voltage_kv=round(v_kv, 4),
                voltage_pu=round(v_kv / NOMINAL_KV, 4),
                current_a=round(float(row["current_a"]), 2),
                thermal_ratio=round(float(row["load_ratio"]), 4),
                power_factor=round(float(row["power_factor"]), 4),
                thd_pct=round(float(row["thd_pct"]), 3),
                neutral_current_a=round(float(row["neutral_current_a"]), 2),
                phase_imbalance_pct=round(float(row["phase_imbalance_pct"]), 3),
                ambient_temp_c=round(float(row["ambient_temp_c"]), 2),
                transformer_temp_c=round(float(row["transformer_temp_c"]), 2),
                health_score=round(float(row["health_score"]), 2),
                fault_probability_pct=float(risk["fault_probability_pct"]),
                risk_tier=str(risk["risk_tier"]),
            )
        )

    return FeedersResponse(
        count=len(summaries),
        feeders=summaries,
        model_metrics=ml_service.metrics,
    )


@app.get("/api/v1/forecast", response_model=ForecastResponse, tags=["forecasting"])
def get_load_forecast(
    feeder_id: str = Query("FDR-01", description="Feeder ID (FDR-01..FDR-04)"),
    horizon_hours: int = Query(24, ge=1, le=168, description="Forecast horizon in hours (24-72 recommended)"),
    ambient_temp_delta_c: float = Query(0.0, ge=-25.0, le=35.0, description="Optional temperature offset"),
    history_hours: int = Query(24, ge=0, le=168, description="Recent actual hours to include for charting"),
) -> ForecastResponse:
    df = load_telemetry_frame()
    if feeder_id not in set(df["feeder_id"].unique()):
        raise HTTPException(status_code=404, detail=f"Feeder {feeder_id!r} not found.")

    ml_service = get_ml_service()
    try:
        result = ml_service.forecast_load(
            df_history=df,
            feeder_id=feeder_id,
            horizon_hours=horizon_hours,
            ambient_temp_delta_c=ambient_temp_delta_c,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    recent_history: list[HistoryPoint] = []
    if history_hours > 0:
        hist_df = df[df["feeder_id"] == feeder_id].sort_values("timestamp").tail(history_hours)
        recent_history = [
            HistoryPoint(
                timestamp=pd.Timestamp(r["timestamp"]).isoformat(),
                active_power_mw=round(float(r["active_power_mw"]), 4),
                transformer_temp_c=round(float(r["transformer_temp_c"]), 2),
                voltage_kv=round(float(r["voltage_kv"]), 4),
            )
            for _, r in hist_df.iterrows()
        ]

    return ForecastResponse(
        feeder_id=result["feeder_id"],
        feeder_type=result["feeder_type"],
        horizon_hours=result["horizon_hours"],
        generated_from_timestamp=result["generated_from_timestamp"],
        points=result["points"],
        recent_history=recent_history,
        summary=result["summary"],
        backtest_metrics=result.get("backtest_metrics", {}),
    )


@app.get("/api/v1/stress", response_model=StressResponse, tags=["stress"])
def get_feeder_stress(
    feeder_id: str | None = Query(None, description="Optional feeder ID; omit to inspect all feeders"),
    timestamp: str | None = Query(None, description="Optional UTC timestamp snapshot"),
) -> StressResponse:
    df = load_telemetry_frame()
    target_feeders = [feeder_id] if feeder_id else sorted(df["feeder_id"].unique().tolist())
    diagnostics = [_compute_stress_diagnostics(df, feeder_id=str(fid), timestamp=timestamp) for fid in target_feeders]
    return StressResponse(count=len(diagnostics), feeders=diagnostics)


@app.post("/api/v1/simulate", response_model=SimulateResponse, tags=["digital-twin"])
def run_digital_twin_simulation(payload: SimulateRequest) -> SimulateResponse:
    df = load_telemetry_frame()
    if payload.feeder_id not in set(df["feeder_id"].unique()):
        raise HTTPException(status_code=404, detail=f"Feeder {payload.feeder_id!r} not found.")
    if payload.target_feeder_id and payload.target_feeder_id not in set(df["feeder_id"].unique()):
        raise HTTPException(status_code=404, detail=f"Target feeder {payload.target_feeder_id!r} not found.")

    try:
        result = simulate_scenario(
            feeder_id=payload.feeder_id,
            ambient_temp_delta_c=payload.ambient_temp_delta_c,
            load_surge_pct=payload.load_surge_pct,
            load_transfer_pct=payload.load_transfer_pct,
            target_feeder_id=payload.target_feeder_id,
            capacitor_bank_mvar=payload.capacitor_bank_mvar,
            ltc_tap_pu=payload.ltc_tap_pu,
            cooling_boost_c=payload.cooling_boost_c,
            timestamp=payload.timestamp,
            df=df,
            persist=True,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SimulateResponse(**result)


@app.post("/api/v1/mitigate", response_model=MitigateResponse, tags=["mitigation"])
def run_mitigation_optimizer(payload: MitigateRequest) -> MitigateResponse:
    df = load_telemetry_frame()
    if payload.feeder_id not in set(df["feeder_id"].unique()):
        raise HTTPException(status_code=404, detail=f"Feeder {payload.feeder_id!r} not found.")

    try:
        plan = recommend_mitigations(
            feeder_id=payload.feeder_id,
            ambient_temp_delta_c=payload.ambient_temp_delta_c,
            load_surge_pct=payload.load_surge_pct,
            timestamp=payload.timestamp,
            sort_by=payload.sort_by,
            max_budget_usd=payload.max_budget_usd,
            df=df,
            persist_top_n=3,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    executed_record: dict[str, Any] | None = None
    if payload.auto_execute_top and plan["recommended_action"] is not None:
        executed_record = log_and_execute_mitigation(
            plan["recommended_action"],
            status="executed",
            operator_id=payload.operator_id,
        )

    persisted_count = min(3, len(plan["actions"]))
    return MitigateResponse(
        feeder_id=plan["feeder_id"],
        timestamp=plan["timestamp"],
        sort_by=plan["sort_by"],
        starting_state=plan["starting_state"],
        recommended_action=plan["recommended_action"],
        actions=plan["actions"],
        persisted_count=persisted_count,
        executed_action=executed_record,
    )
class ExecuteMitigationRequest(BaseModel):
    operator_id: str = "operator-ui"


@app.post("/api/v1/mitigations/{action_uuid}/execute", tags=["mitigation"])
def execute_mitigation_action(
    action_uuid: str,
    payload: ExecuteMitigationRequest | None = None,
) -> dict[str, Any]:
    operator_id = payload.operator_id if payload and payload.operator_id else "operator-ui"
    updated = update_mitigation_status(
        action_uuid=action_uuid,
        status="executed",
        operator_id=operator_id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Mitigation {action_uuid!r} not found.")
    return {"status": "executed", "mitigation": updated}

@app.get("/api/v1/explain", response_model=ExplainResponse, tags=["explainability"])
def explain_feeder_risk(
    feeder_id: str = Query("FDR-01", description="Feeder ID"),
    timestamp: str | None = Query(None, description="Optional UTC timestamp"),
    top_k: int = Query(8, ge=1, le=28, description="Number of top signed drivers to highlight"),
) -> ExplainResponse:
    df = load_telemetry_frame()
    window = _select_feeder_window(df, feeder_id=feeder_id, timestamp=timestamp, window_hours=24)
    row = window.iloc[-1]
    ml_service = get_ml_service()
    risk = ml_service.predict_fault_risk(window, feeder_id=feeder_id, top_k_drivers=top_k)
    breaches = _evaluate_threshold_breaches(row)

    return ExplainResponse(
        feeder_id=risk["feeder_id"],
        timestamp=risk["timestamp"],
        fault_probability=risk["fault_probability"],
        fault_probability_pct=risk["fault_probability_pct"],
        risk_tier=risk["risk_tier"],
        raw_margin=risk["raw_margin"],
        raw_base_value=risk["raw_base_value"],
        calibrated_margin=risk["calibrated_margin"],
        calibrated_base_value=risk["calibrated_base_value"],
        alert_message=risk["alert_message"],
        driver_summaries=risk["driver_summaries"],
        top_drivers=risk["top_drivers"],
        contributions=risk["contributions"],
        threshold_breaches=breaches,
    )


@app.get("/api/v1/simulations", tags=["audit"])
def get_simulation_history(
    feeder_id: str | None = Query(None),
    limit: int = Query(25, ge=1, le=200),
) -> dict[str, Any]:
    runs = list_simulation_runs(limit=limit, feeder_id=feeder_id)
    return {"count": len(runs), "runs": runs}


@app.get("/api/v1/mitigations", tags=["audit"])
def get_mitigation_history(
    feeder_id: str | None = Query(None),
    status: Literal["recommended", "approved", "executed", "rejected"] | None = Query(None),
    limit: int = Query(25, ge=1, le=200),
) -> dict[str, Any]:
    logs = list_mitigation_logs(limit=limit, feeder_id=feeder_id, status=status)
    return {"count": len(logs), "logs": logs}


@app.get("/api/v1/telemetry", tags=["telemetry"])
def get_feeder_telemetry(
    feeder_id: str = Query("FDR-01"),
    hours: int = Query(72, ge=1, le=720),
) -> dict[str, Any]:
    df = load_telemetry_frame()
    fdf = df[df["feeder_id"] == feeder_id].sort_values("timestamp").tail(hours)
    if fdf.empty:
        raise HTTPException(status_code=404, detail=f"Feeder {feeder_id!r} not found.")
    records = [
        {
            "timestamp": pd.Timestamp(r["timestamp"]).isoformat(),
            "active_power_mw": round(float(r["active_power_mw"]), 4),
            "voltage_kv": round(float(r["voltage_kv"]), 4),
            "voltage_pu": round(float(r["voltage_kv"]) / NOMINAL_KV, 4),
            "current_a": round(float(r["current_a"]), 2),
            "thermal_ratio": round(float(r["load_ratio"]), 4),
            "transformer_temp_c": round(float(r["transformer_temp_c"]), 2),
            "ambient_temp_c": round(float(r["ambient_temp_c"]), 2),
            "thd_pct": round(float(r["thd_pct"]), 3),
            "phase_imbalance_pct": round(float(r["phase_imbalance_pct"]), 3),
            "health_score": round(float(r["health_score"]), 2),
            "fault_within_4h": int(r["fault_within_4h"]),
        }
        for _, r in fdf.iterrows()
    ]
    return {"feeder_id": feeder_id, "count": len(records), "points": records}
