"""Automated Mitigation optimizer ranking corrective actions by risk reduction, cooling, and cost."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import pandas as pd

from backend.app.db import save_mitigation_log, update_mitigation_status
from backend.app.ml.inference import GridFaultMLService, get_ml_service
from backend.app.services.simulator import load_telemetry_frame, simulate_scenario

# Adjacent tie-switch candidates per feeder for N-1 load transfers.
ADJACENT_FEEDERS: dict[str, tuple[str, ...]] = {
    "FDR-01": ("FDR-02", "FDR-03"),
    "FDR-02": ("FDR-01", "FDR-04"),
    "FDR-03": ("FDR-01", "FDR-02"),
    "FDR-04": ("FDR-02", "FDR-01"),
}


@dataclass(frozen=True)
class MitigationTemplate:
    action_type: str
    title: str
    capacitor_bank_mvar: float = 0.0
    load_transfer_pct: float = 0.0
    load_shed_pct: float = 0.0
    cooling_boost_c: float = 0.0
    base_cost_usd: float = 100.0
    cost_per_mw_usd: float = 0.0
    rationale: str = ""


def _build_candidate_templates(feeder_id: str) -> list[tuple[MitigationTemplate, str | None]]:
    """Build actionable mitigation playbook items across capacitor switching, load transfer, and load shedding."""
    targets = ADJACENT_FEEDERS.get(feeder_id, ("FDR-01",))
    primary_target = targets[0]
    secondary_target = targets[-1]

    candidates: list[tuple[MitigationTemplate, str | None]] = [
        (
            MitigationTemplate(
                action_type="capacitor_bank_switching",
                title="Switch 1.5 MVAR Capacitor Bank (Stage 1)",
                capacitor_bank_mvar=1.5,
                base_cost_usd=120.0,
                rationale="Injects reactive VAR support to raise bus voltage toward 1.0 pu and trim reactive line current.",
            ),
            None,
        ),
        (
            MitigationTemplate(
                action_type="capacitor_bank_switching",
                title="Switch 2.5 MVAR Capacitor Bank (Full Stage)",
                capacitor_bank_mvar=2.5,
                base_cost_usd=185.0,
                rationale="Maximizes feeder power factor correction and voltage margin during peak thermal/reactive loading.",
            ),
            None,
        ),
        (
            MitigationTemplate(
                action_type="feeder_load_transfer",
                title=f"Transfer 15% Load to {primary_target}",
                load_transfer_pct=15.0,
                base_cost_usd=320.0,
                rationale=f"Closes tie switch to shift 15% feeder demand onto {primary_target} without customer outage.",
            ),
            primary_target,
        ),
        (
            MitigationTemplate(
                action_type="feeder_load_transfer",
                title=f"Transfer 25% Load to {primary_target}",
                load_transfer_pct=25.0,
                base_cost_usd=460.0,
                rationale=f"Shifts 25% feeder load onto {primary_target} to cut transformer winding heat and I²R losses.",
            ),
            primary_target,
        ),
        (
            MitigationTemplate(
                action_type="feeder_load_transfer",
                title=f"Transfer 35% Load to {secondary_target} + Auxiliary Cooling",
                load_transfer_pct=35.0,
                cooling_boost_c=4.0,
                base_cost_usd=640.0,
                rationale=f"Aggressive N-1 offload to {secondary_target} paired with transformer fan cooling for severe thermal alerts.",
            ),
            secondary_target,
        ),
        (
            MitigationTemplate(
                action_type="scheduled_load_shedding",
                title="Scheduled Demand Response / 10% Non-Critical Load Shed",
                load_shed_pct=10.0,
                base_cost_usd=350.0,
                cost_per_mw_usd=1150.0,
                rationale="Curtails deferrable commercial/HVAC loads by 10% under demand-response agreements.",
            ),
            None,
        ),
        (
            MitigationTemplate(
                action_type="scheduled_load_shedding",
                title="Scheduled Load Shedding (20% Interruptible Blocks)",
                load_shed_pct=20.0,
                base_cost_usd=550.0,
                cost_per_mw_usd=1350.0,
                rationale="Sheds 20% interruptible load blocks to rapidly relieve transformer overload and prevent tripping.",
            ),
            None,
        ),
        (
            MitigationTemplate(
                action_type="scheduled_load_shedding",
                title="Emergency Load Shedding (30% Block Rotation)",
                load_shed_pct=30.0,
                base_cost_usd=800.0,
                cost_per_mw_usd=1550.0,
                rationale="Last-resort 30% rotating curtailment to protect transformer insulation life and prevent cascading faults.",
            ),
            None,
        ),
    ]
    return candidates


def _score_action(
    risk_reduction_pct: float,
    cooling_delta_c: float,
    estimated_cost_usd: float,
    guardrails_passed: bool,
) -> float:
    """Compute multi-objective optimization utility score (higher is better)."""
    guardrail_bonus = 25.0 if guardrails_passed else -60.0
    risk_term = risk_reduction_pct * 2.2
    cooling_term = cooling_delta_c * 3.0
    cost_penalty = (estimated_cost_usd / 500.0) * 4.5
    return round(guardrail_bonus + risk_term + cooling_term - cost_penalty, 2)


def recommend_mitigations(
    feeder_id: str,
    ambient_temp_delta_c: float = 0.0,
    load_surge_pct: float = 0.0,
    timestamp: str | None = None,
    sort_by: str = "composite",
    max_budget_usd: float | None = None,
    df: pd.DataFrame | None = None,
    ml_service: GridFaultMLService | None = None,
    persist_top_n: int = 0,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Evaluate and rank corrective mitigation actions by risk reduction, cooling delta, and cost."""
    valid_sorts = {"composite", "risk_reduction", "cooling_delta", "cost"}
    if sort_by not in valid_sorts:
        raise ValueError(f"sort_by must be one of {sorted(valid_sorts)}, got {sort_by!r}")

    telemetry = load_telemetry_frame() if df is None else df
    service = get_ml_service() if ml_service is None else ml_service

    # Compute the baseline/stressed starting point once for clear comparison.
    stressed_baseline_sim = simulate_scenario(
        feeder_id=feeder_id,
        ambient_temp_delta_c=ambient_temp_delta_c,
        load_surge_pct=load_surge_pct,
        load_transfer_pct=0.0,
        timestamp=timestamp,
        df=telemetry,
        ml_service=service,
        persist=False,
    )
    start_state = stressed_baseline_sim["simulated"]
    baseline_risk_pct = float(start_state["fault_probability_pct"])
    baseline_tx_temp = float(start_state["transformer_temp_c"])
    baseline_mw = float(start_state["active_power_mw"])

    actions: list[dict[str, Any]] = []
    for template, target_feeder in _build_candidate_templates(feeder_id):
        effective_surge_pct = (1.0 + load_surge_pct / 100.0) * (1.0 - template.load_shed_pct / 100.0) * 100.0 - 100.0
        sim = simulate_scenario(
            feeder_id=feeder_id,
            ambient_temp_delta_c=ambient_temp_delta_c,
            load_surge_pct=effective_surge_pct,
            load_transfer_pct=template.load_transfer_pct,
            target_feeder_id=target_feeder,
            capacitor_bank_mvar=template.capacitor_bank_mvar,
            cooling_boost_c=template.cooling_boost_c,
            timestamp=timestamp,
            df=telemetry,
            ml_service=service,
            persist=False,
        )
        post = sim["simulated"]
        mw_curtailed = round(max(0.0, baseline_mw * (template.load_shed_pct / 100.0)), 4)
        estimated_cost = round(template.base_cost_usd + mw_curtailed * template.cost_per_mw_usd, 2)

        if max_budget_usd is not None and estimated_cost > max_budget_usd:
            continue

        risk_reduction_pct = round(baseline_risk_pct - float(post["fault_probability_pct"]), 2)
        cooling_delta_c = round(baseline_tx_temp - float(post["transformer_temp_c"]), 2)
        guardrails = sim["guardrails"]
        guardrails_passed = bool(
            guardrails["voltage_within_limits"] and guardrails["n_minus_1_safe"]
        )
        score = _score_action(
            risk_reduction_pct=risk_reduction_pct,
            cooling_delta_c=cooling_delta_c,
            estimated_cost_usd=estimated_cost,
            guardrails_passed=guardrails_passed,
        )

        actions.append(
            {
                "action_uuid": str(uuid.uuid4()),
                "feeder_id": feeder_id,
                "action_type": template.action_type,
                "title": template.title,
                "target_feeder_id": target_feeder,
                "parameters": {
                    "capacitor_bank_mvar": template.capacitor_bank_mvar,
                    "load_transfer_pct": template.load_transfer_pct,
                    "load_shed_pct": template.load_shed_pct,
                    "cooling_boost_c": template.cooling_boost_c,
                    "target_feeder_id": target_feeder,
                },
                "baseline_risk_pct": baseline_risk_pct,
                "projected_risk_pct": float(post["fault_probability_pct"]),
                "projected_risk_tier": str(post["risk_tier"]),
                "fault_risk_reduction_pct": risk_reduction_pct,
                "cooling_delta_c": cooling_delta_c,
                "projected_transformer_temp_c": float(post["transformer_temp_c"]),
                "projected_thermal_ratio": float(post["thermal_ratio"]),
                "projected_voltage_pu": float(post["voltage_pu"]),
                "mw_curtailed": mw_curtailed,
                "estimated_cost_usd": estimated_cost,
                "guardrails_passed": guardrails_passed,
                "guardrail_warnings": guardrails["warnings"],
                "composite_score": score,
                "rationale": template.rationale,
            }
        )

    if sort_by == "risk_reduction":
        actions.sort(key=lambda a: (a["guardrails_passed"], a["fault_risk_reduction_pct"], -a["estimated_cost_usd"]), reverse=True)
    elif sort_by == "cooling_delta":
        actions.sort(key=lambda a: (a["guardrails_passed"], a["cooling_delta_c"], -a["estimated_cost_usd"]), reverse=True)
    elif sort_by == "cost":
        actions.sort(key=lambda a: (not a["guardrails_passed"], a["estimated_cost_usd"], -a["fault_risk_reduction_pct"]))
    else:
        actions.sort(key=lambda a: (a["composite_score"], a["fault_risk_reduction_pct"]), reverse=True)

    for rank, item in enumerate(actions, start=1):
        item["rank"] = rank

    if persist_top_n > 0:
        for item in actions[:persist_top_n]:
            save_mitigation_log(
                feeder_id=feeder_id,
                action_type=item["action_type"],
                title=item["title"],
                status="recommended",
                baseline_risk_pct=item["baseline_risk_pct"],
                projected_risk_pct=item["projected_risk_pct"],
                risk_reduction_pct=item["fault_risk_reduction_pct"],
                cooling_delta_c=item["cooling_delta_c"],
                estimated_cost_usd=item["estimated_cost_usd"],
                mw_impact=item["mw_curtailed"],
                parameters=item["parameters"],
                rationale=item["rationale"],
                action_uuid=item["action_uuid"],
                database_url=database_url,
            )

    return {
        "feeder_id": feeder_id,
        "timestamp": start_state["timestamp"],
        "sort_by": sort_by,
        "starting_state": start_state,
        "recommended_action": actions[0] if actions else None,
        "actions": actions,
    }


def log_and_execute_mitigation(
    action: dict[str, Any],
    status: str = "executed",
    operator_id: str = "auto-dispatch",
    database_url: str | None = None,
) -> dict[str, Any]:
    """Persist or update a mitigation action execution in the SQLite/PostgreSQL audit log."""
    action_uuid = str(action.get("action_uuid") or uuid.uuid4())
    existing = update_mitigation_status(
        action_uuid=action_uuid,
        status=status,
        operator_id=operator_id,
        database_url=database_url,
    )
    if existing is not None:
        return existing

    save_mitigation_log(
        feeder_id=str(action["feeder_id"]),
        action_type=str(action["action_type"]),
        title=str(action["title"]),
        status=status,
        baseline_risk_pct=float(action["baseline_risk_pct"]),
        projected_risk_pct=float(action["projected_risk_pct"]),
        risk_reduction_pct=float(action["fault_risk_reduction_pct"]),
        cooling_delta_c=float(action["cooling_delta_c"]),
        estimated_cost_usd=float(action["estimated_cost_usd"]),
        mw_impact=float(action.get("mw_curtailed", 0.0)),
        parameters=dict(action.get("parameters", {})),
        rationale=str(action.get("rationale", "")),
        operator_id=operator_id,
        action_uuid=action_uuid,
        database_url=database_url,
    )
    updated = update_mitigation_status(
        action_uuid=action_uuid,
        status=status,
        operator_id=operator_id,
        database_url=database_url,
    )
    assert updated is not None
    return updated
