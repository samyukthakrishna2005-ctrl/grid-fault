"""Pydantic v2 request and response schemas for the GridFault FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str
    service: str
    version: str
    models_loaded: bool
    dataset_rows: int
    feeders_count: int
    database_backend: str
    timestamp_utc: str


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: float
    unit: str
    raw_contribution: float
    calibrated_contribution: float
    direction: str
    description: str


class FeederSummary(BaseModel):
    feeder_id: str
    substation_id: str
    feeder_type: str
    rated_current_a: float
    nominal_kv: float
    latest_timestamp: str
    active_power_mw: float
    reactive_power_mvar: float
    voltage_kv: float
    voltage_pu: float
    current_a: float
    thermal_ratio: float
    power_factor: float
    thd_pct: float
    neutral_current_a: float
    phase_imbalance_pct: float
    ambient_temp_c: float
    transformer_temp_c: float
    health_score: float
    fault_probability_pct: float
    risk_tier: str


class FeedersResponse(BaseModel):
    count: int
    feeders: list[FeederSummary]
    model_metrics: dict[str, Any] = Field(default_factory=dict)


class ForecastPoint(BaseModel):
    step_hour: int
    timestamp: str
    predicted_load_mw: float
    lower_mw: float
    upper_mw: float
    ambient_temp_c: float


class ForecastSummary(BaseModel):
    peak_mw: float
    peak_timestamp: str
    mean_mw: float
    min_mw: float


class HistoryPoint(BaseModel):
    timestamp: str
    active_power_mw: float
    transformer_temp_c: float
    voltage_kv: float


class ForecastResponse(BaseModel):
    feeder_id: str
    feeder_type: str
    horizon_hours: int
    generated_from_timestamp: str
    points: list[ForecastPoint]
    recent_history: list[HistoryPoint] = Field(default_factory=list)
    summary: ForecastSummary
    backtest_metrics: dict[str, Any] = Field(default_factory=dict)


class ThresholdBreach(BaseModel):
    metric: str
    value: float
    limit: float
    unit: str
    severity: str
    message: str


class FeederStressDiagnostics(BaseModel):
    feeder_id: str
    substation_id: str
    feeder_type: str
    timestamp: str
    thermal_ratio: float
    thermal_headroom_pct: float
    transformer_temp_c: float
    thermal_margin_c: float
    ambient_temp_c: float
    voltage_kv: float
    voltage_pu: float
    voltage_sag_pct: float
    power_factor: float
    thd_pct: float
    neutral_current_a: float
    phase_imbalance_pct: float
    health_score: float
    stress_index: float
    fault_probability_pct: float
    risk_tier: str
    alert_message: str
    threshold_breaches: list[ThresholdBreach] = Field(default_factory=list)


class StressResponse(BaseModel):
    count: int
    feeders: list[FeederStressDiagnostics]


class SimulateRequest(BaseModel):
    feeder_id: str = Field(..., description="Target distribution feeder ID, e.g. FDR-01")
    ambient_temp_delta_c: float = Field(0.0, ge=-25.0, le=35.0)
    load_surge_pct: float = Field(0.0, ge=-60.0, le=150.0)
    load_transfer_pct: float = Field(0.0, ge=0.0, le=75.0)
    target_feeder_id: str | None = Field(None, description="Receiving feeder ID for N-1 load transfer")
    capacitor_bank_mvar: float = Field(0.0, ge=0.0, le=10.0)
    ltc_tap_pu: float = Field(0.0, ge=-0.1, le=0.1)
    cooling_boost_c: float = Field(0.0, ge=0.0, le=20.0)
    timestamp: str | None = None
    notes: str | None = None


class FeederStateSnapshot(BaseModel):
    feeder_id: str
    timestamp: str
    rated_current_a: float
    thermal_ratio: float
    transformer_temp_c: float
    ambient_temp_c: float
    voltage_kv: float
    voltage_pu: float
    current_a: float
    active_power_mw: float
    reactive_power_mvar: float
    power_factor: float
    thd_pct: float
    neutral_current_a: float
    phase_imbalance_pct: float
    health_score: float
    fault_probability_pct: float
    risk_tier: str
    top_drivers: list[FeatureContribution] = Field(default_factory=list)
    alert_message: str


class SimulationDeltas(BaseModel):
    thermal_ratio_delta: float
    transformer_temp_delta_c: float
    voltage_pu_delta: float
    active_power_delta_mw: float
    health_score_delta: float
    fault_probability_delta_pct: float


class SimulationGuardrails(BaseModel):
    voltage_within_limits: bool
    thermal_within_limits: bool
    n_minus_1_safe: bool
    warnings: list[str] = Field(default_factory=list)


class TargetFeederImpact(BaseModel):
    target_feeder_id: str
    transferred_mw: float
    baseline: FeederStateSnapshot
    simulated: FeederStateSnapshot
    n_minus_1_safe: bool


class SimulateResponse(BaseModel):
    run_uuid: str
    feeder_id: str
    timestamp: str
    scenario: dict[str, Any]
    baseline: FeederStateSnapshot
    simulated: FeederStateSnapshot
    deltas: SimulationDeltas
    guardrails: SimulationGuardrails
    target_feeder_impact: TargetFeederImpact | None = None


class MitigateRequest(BaseModel):
    feeder_id: str
    ambient_temp_delta_c: float = Field(0.0, ge=-25.0, le=35.0)
    load_surge_pct: float = Field(0.0, ge=-60.0, le=150.0)
    timestamp: str | None = None
    sort_by: Literal["composite", "risk_reduction", "cooling_delta", "cost"] = "composite"
    max_budget_usd: float | None = Field(None, gt=0.0)
    auto_execute_top: bool = False
    operator_id: str = "grid-operator"


class MitigationActionItem(BaseModel):
    rank: int
    action_uuid: str
    feeder_id: str
    action_type: str
    title: str
    target_feeder_id: str | None = None
    parameters: dict[str, Any]
    baseline_risk_pct: float
    projected_risk_pct: float
    projected_risk_tier: str
    fault_risk_reduction_pct: float
    cooling_delta_c: float
    projected_transformer_temp_c: float
    projected_thermal_ratio: float
    projected_voltage_pu: float
    mw_curtailed: float
    estimated_cost_usd: float
    guardrails_passed: bool
    guardrail_warnings: list[str] = Field(default_factory=list)
    composite_score: float
    rationale: str


class MitigateResponse(BaseModel):
    feeder_id: str
    timestamp: str
    sort_by: str
    starting_state: FeederStateSnapshot
    recommended_action: MitigationActionItem | None = None
    actions: list[MitigationActionItem]
    persisted_count: int
    executed_action: dict[str, Any] | None = None


class ExplainResponse(BaseModel):
    feeder_id: str
    timestamp: str
    fault_probability: float
    fault_probability_pct: float
    risk_tier: str
    raw_margin: float
    raw_base_value: float
    calibrated_margin: float
    calibrated_base_value: float
    alert_message: str
    driver_summaries: list[str]
    top_drivers: list[FeatureContribution]
    contributions: list[FeatureContribution]
    threshold_breaches: list[ThresholdBreach] = Field(default_factory=list)
