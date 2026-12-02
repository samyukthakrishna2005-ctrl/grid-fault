"""Inference and SHAP-style attribution service for GridFault ML models."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.app.ml.features import (
    FAULT_FEATURE_META,
    FAULT_RISK_FEATURES,
    LOAD_FORECAST_FEATURES,
    build_fault_risk_features,
    build_single_step_forecast_row,
    normalize_telemetry_df,
)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def classify_risk_tier(
    probability_pct: float,
    thresholds: dict[str, float] | None = None,
) -> str:
    """Map fault probability percentage [0, 100] to Low/Moderate/High/Critical tier."""
    cfg = thresholds or {
        "moderate_min_pct": 15.0,
        "high_min_pct": 40.0,
        "critical_min_pct": 70.0,
    }
    if probability_pct >= cfg["critical_min_pct"]:
        return "Critical"
    if probability_pct >= cfg["high_min_pct"]:
        return "High"
    if probability_pct >= cfg["moderate_min_pct"]:
        return "Moderate"
    return "Low"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _format_driver_text(label: str, value: float, unit: str, cal_contrib: float) -> str:
    unit_suffix = f" {unit}" if unit else ""
    if cal_contrib > 0.02:
        effect = "increases fault risk"
    elif cal_contrib < -0.02:
        effect = "reduces fault risk"
    else:
        effect = "neutral impact"
    return f"{label} ({value:.2f}{unit_suffix}): {cal_contrib:+.3f} log-odds ({effect})"


class GridFaultMLService:
    """Loads trained GridFault LightGBM artifacts and serves forecasts, fault risk, and explanations."""

    def __init__(self, artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self._load_bundle: dict[str, Any] | None = None
        self._fault_bundle: dict[str, Any] | None = None
        self._metrics: dict[str, Any] | None = None

    def load_artifacts(self) -> None:
        """Load trained joblib model bundles and metrics JSON from disk."""
        load_path = self.artifacts_dir / "load_forecaster.joblib"
        fault_path = self.artifacts_dir / "fault_classifier.joblib"
        metrics_path = self.artifacts_dir / "metrics.json"

        if not load_path.exists() or not fault_path.exists():
            raise FileNotFoundError(
                f"Model artifacts missing in {self.artifacts_dir}. Run backend/app/ml/train.py first."
            )

        self._load_bundle = joblib.load(load_path)
        self._fault_bundle = joblib.load(fault_path)
        if metrics_path.exists():
            self._metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        else:
            self._metrics = {}

    def _ensure_loaded(self) -> None:
        if self._load_bundle is None or self._fault_bundle is None:
            self.load_artifacts()

    @property
    def metrics(self) -> dict[str, Any]:
        self._ensure_loaded()
        return dict(self._metrics or {})

    def _project_weather(
        self,
        feeder_df: pd.DataFrame,
        horizon_hours: int,
        ambient_temp_delta_c: float = 0.0,
        ambient_temp_series: list[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project hourly ambient temperature, humidity, and wind over the forecast horizon."""
        recent_24 = feeder_df.tail(24)
        base_temp = recent_24["ambient_temp_c"].to_numpy(dtype=np.float64)
        base_hum = recent_24["humidity_pct"].to_numpy(dtype=np.float64)
        base_wind = float(recent_24["wind_speed_mps"].mean())

        if ambient_temp_series is not None:
            if len(ambient_temp_series) < horizon_hours:
                raise ValueError(
                    f"ambient_temp_series length ({len(ambient_temp_series)}) < horizon_hours ({horizon_hours})"
                )
            amb = np.asarray(ambient_temp_series[:horizon_hours], dtype=np.float64) + ambient_temp_delta_c
        else:
            amb = np.array(
                [base_temp[i % len(base_temp)] + ambient_temp_delta_c for i in range(horizon_hours)],
                dtype=np.float64,
            )

        hum = np.array([base_hum[i % len(base_hum)] for i in range(horizon_hours)], dtype=np.float64)
        wind = np.full(horizon_hours, base_wind, dtype=np.float64)
        return amb, hum, wind

    def _step_uncertainty_std(self, step_hour: int) -> float:
        assert self._load_bundle is not None
        stds = self._load_bundle.get("horizon_residual_stds_mw", {})
        if step_hour <= 24:
            return float(stds.get("h_1_24", self._load_bundle.get("residual_std_1step_mw", 0.3)))
        if step_hour <= 48:
            return float(stds.get("h_25_48", self._load_bundle.get("residual_std_1step_mw", 0.35)))
        return float(stds.get("h_49_72", self._load_bundle.get("residual_std_1step_mw", 0.4)))

    def forecast_load(
        self,
        df_history: pd.DataFrame,
        feeder_id: str,
        horizon_hours: int = 24,
        ambient_temp_delta_c: float = 0.0,
        ambient_temp_series: list[float] | None = None,
        load_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Generate recursive hourly load_mw forecasts with 95% uncertainty bands for 1..168h."""
        self._ensure_loaded()
        assert self._load_bundle is not None

        if horizon_hours < 1 or horizon_hours > 168:
            raise ValueError(f"horizon_hours must be in [1, 168], got {horizon_hours}")

        norm_df = normalize_telemetry_df(df_history)
        feeder_df = norm_df[norm_df["feeder_id"] == feeder_id].sort_values("timestamp").reset_index(drop=True)
        if len(feeder_df) < 168:
            raise ValueError(
                f"Need at least 168 hourly history rows for feeder {feeder_id}, got {len(feeder_df)}"
            )

        model = self._load_bundle["model"]
        feature_cols = self._load_bundle.get("features", LOAD_FORECAST_FEATURES)
        feeder_type = str(feeder_df["feeder_type"].iloc[-1]) if "feeder_type" in feeder_df.columns else feeder_id
        last_ts = pd.Timestamp(feeder_df["timestamp"].iloc[-1])

        amb_proj, hum_proj, wind_proj = self._project_weather(
            feeder_df=feeder_df,
            horizon_hours=horizon_hours,
            ambient_temp_delta_c=ambient_temp_delta_c,
            ambient_temp_series=ambient_temp_series,
        )

        history = feeder_df["load_mw"].to_numpy(dtype=np.float64).tolist()
        points: list[dict[str, Any]] = []

        for step in range(1, horizon_hours + 1):
            target_ts = last_ts + pd.Timedelta(hours=step)
            row = build_single_step_forecast_row(
                feeder_id=feeder_id,
                feeder_type=feeder_type,
                timestamp=target_ts,
                ambient_temp_c=float(amb_proj[step - 1]),
                humidity_pct=float(hum_proj[step - 1]),
                wind_speed_mps=float(wind_proj[step - 1]),
                load_history=history,
            )
            X_step = pd.DataFrame([row], columns=feature_cols)
            pred_mw = max(float(model.predict(X_step)[0]) * load_scale, 0.05)
            history.append(pred_mw)

            sigma = self._step_uncertainty_std(step)
            band = 1.96 * sigma
            points.append(
                {
                    "step_hour": step,
                    "timestamp": target_ts.isoformat(),
                    "predicted_load_mw": round(pred_mw, 4),
                    "lower_mw": round(max(0.0, pred_mw - band), 4),
                    "upper_mw": round(pred_mw + band, 4),
                    "ambient_temp_c": round(float(amb_proj[step - 1]), 2),
                }
            )

        preds = [pt["predicted_load_mw"] for pt in points]
        peak_idx = int(np.argmax(preds))
        return {
            "feeder_id": feeder_id,
            "feeder_type": feeder_type,
            "horizon_hours": horizon_hours,
            "generated_from_timestamp": last_ts.isoformat(),
            "points": points,
            "summary": {
                "peak_mw": round(float(preds[peak_idx]), 4),
                "peak_timestamp": points[peak_idx]["timestamp"],
                "mean_mw": round(float(np.mean(preds)), 4),
                "min_mw": round(float(np.min(preds)), 4),
            },
            "backtest_metrics": (self._metrics or {}).get("load_forecasting", {}).get("multi_horizon_test", {}),
        }

    def predict_fault_risk(
        self,
        telemetry_df: pd.DataFrame,
        feeder_id: str | None = None,
        row_index: int = -1,
        top_k_drivers: int = 5,
    ) -> dict[str, Any]:
        """Predict calibrated 4h fault probability, risk tier, and exact feature attributions."""
        self._ensure_loaded()
        assert self._fault_bundle is not None

        feat_df = build_fault_risk_features(telemetry_df, drop_na=False)
        if feeder_id is not None:
            feat_df = feat_df[feat_df["feeder_id"] == feeder_id].reset_index(drop=True)
        if feat_df.empty:
            raise ValueError(f"No telemetry rows available for feeder_id={feeder_id!r}")

        row_pos = row_index if row_index >= 0 else len(feat_df) + row_index
        if row_pos < 0 or row_pos >= len(feat_df):
            raise IndexError(f"row_index={row_index} out of bounds for {len(feat_df)} rows")

        target_row = feat_df.iloc[[row_pos]]
        feature_cols: list[str] = self._fault_bundle.get("features", FAULT_RISK_FEATURES)
        X_row = target_row[feature_cols]

        clf = self._fault_bundle["model"]
        platt_slope = float(self._fault_bundle["platt_slope"])
        platt_intercept = float(self._fault_bundle["platt_intercept"])
        tier_thresholds = self._fault_bundle.get("risk_tier_thresholds")

        raw_margin = float(clf.booster_.predict(X_row, raw_score=True)[0])
        contrib_arr = np.asarray(clf.booster_.predict(X_row, pred_contrib=True)[0], dtype=np.float64)

        raw_contribs = contrib_arr[:-1]
        raw_base_value = float(contrib_arr[-1])
        calibrated_contribs = platt_slope * raw_contribs
        calibrated_base_value = platt_slope * raw_base_value + platt_intercept
        calibrated_margin = platt_slope * raw_margin + platt_intercept

        prob = min(max(_sigmoid(calibrated_margin), 0.0), 1.0)
        prob_pct = round(prob * 100.0, 2)
        risk_tier = classify_risk_tier(prob_pct, thresholds=tier_thresholds)

        contributions: list[dict[str, Any]] = []
        for idx, feat_name in enumerate(feature_cols):
            meta = FAULT_FEATURE_META.get(feat_name)
            label = meta.label if meta else feat_name
            unit = meta.unit if meta else ""
            val = float(X_row.iloc[0, idx])
            raw_c = float(raw_contribs[idx])
            cal_c = float(calibrated_contribs[idx])
            direction = "increases_risk" if cal_c > 0.02 else ("decreases_risk" if cal_c < -0.02 else "neutral")
            contributions.append(
                {
                    "feature": feat_name,
                    "label": label,
                    "value": round(val, 4),
                    "unit": unit,
                    "raw_contribution": round(raw_c, 6),
                    "calibrated_contribution": round(cal_c, 6),
                    "direction": direction,
                    "description": _format_driver_text(label, val, unit, cal_c),
                }
            )

        contributions.sort(key=lambda item: abs(item["calibrated_contribution"]), reverse=True)
        top_drivers = contributions[:top_k_drivers]
        driver_summaries = [d["description"] for d in top_drivers]

        resolved_feeder = str(target_row["feeder_id"].iloc[0])
        resolved_ts = pd.Timestamp(target_row["timestamp"].iloc[0]).isoformat()
        positive_drivers = [d for d in top_drivers if d["calibrated_contribution"] > 0]
        if risk_tier in ("High", "Critical") and positive_drivers:
            headline_causes = "; ".join(f"{d['label']} ({d['value']:.2f} {d['unit']})".strip() for d in positive_drivers[:3])
            alert_message = (
                f"{risk_tier} fault risk ({prob_pct:.1f}%) on {resolved_feeder}: primary drivers — {headline_causes}."
            )
        elif risk_tier == "Moderate":
            alert_message = f"Elevated ({prob_pct:.1f}%) 4h fault risk on {resolved_feeder}; monitor top indicators."
        else:
            alert_message = f"Nominal operating state ({prob_pct:.1f}% 4h fault risk) on {resolved_feeder}."

        return {
            "feeder_id": resolved_feeder,
            "timestamp": resolved_ts,
            "fault_probability": round(prob, 6),
            "fault_probability_pct": prob_pct,
            "risk_tier": risk_tier,
            "raw_margin": round(raw_margin, 8),
            "raw_base_value": round(raw_base_value, 8),
            "calibrated_margin": round(calibrated_margin, 8),
            "calibrated_base_value": round(calibrated_base_value, 8),
            "contributions": contributions,
            "top_drivers": top_drivers,
            "driver_summaries": driver_summaries,
            "alert_message": alert_message,
        }


@lru_cache(maxsize=4)
def get_ml_service(artifacts_dir: str = str(DEFAULT_ARTIFACTS_DIR)) -> GridFaultMLService:
    """Return cached GridFaultMLService instance with artifacts loaded."""
    service = GridFaultMLService(artifacts_dir=artifacts_dir)
    service.load_artifacts()
    return service
