"""Causal feature engineering for GridFault load forecasting and fault-risk models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

FEEDER_CODE_MAP: Final[dict[str, int]] = {
    "FDR-01": 0,
    "FDR-02": 1,
    "FDR-03": 2,
    "FDR-04": 3,
}

FEEDER_TYPE_CODE_MAP: Final[dict[str, int]] = {
    "urban_commercial": 0,
    "suburban_residential": 1,
    "industrial_heavy": 2,
    "rural_overhead": 3,
}

FEEDER_DEFAULT_RATED_CURRENT: Final[dict[str, float]] = {
    "FDR-01": 500.0,
    "FDR-02": 420.0,
    "FDR-03": 620.0,
    "FDR-04": 300.0,
}

NOMINAL_KV: Final[float] = 13.8

LOAD_FORECAST_FEATURES: Final[list[str]] = [
    "feeder_code",
    "feeder_type_code",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "ambient_temp_c",
    "cooling_degree_c",
    "heating_degree_c",
    "humidity_pct",
    "wind_speed_mps",
    "load_lag_1h",
    "load_lag_2h",
    "load_lag_3h",
    "load_lag_24h",
    "load_lag_48h",
    "load_lag_168h",
    "load_roll_mean_6h",
    "load_roll_std_6h",
    "load_roll_mean_24h",
    "load_roll_std_24h",
]

FAULT_RISK_FEATURES: Final[list[str]] = [
    "feeder_code",
    "rated_current_a",
    "voltage_kv",
    "voltage_sag_pct",
    "current_a",
    "load_ratio",
    "active_power_mw",
    "reactive_power_mvar",
    "power_factor",
    "frequency_hz",
    "thd_pct",
    "neutral_current_a",
    "phase_imbalance_pct",
    "ambient_temp_c",
    "transformer_temp_c",
    "temp_rise_c",
    "humidity_pct",
    "wind_speed_mps",
    "transformer_temp_delta_3h",
    "thd_roll_mean_3h",
    "thd_delta_3h",
    "neutral_current_roll_mean_3h",
    "neutral_current_delta_3h",
    "imbalance_roll_mean_3h",
    "voltage_delta_3h",
    "load_ratio_roll_mean_6h",
    "hour_sin",
    "hour_cos",
]


@dataclass(frozen=True)
class FeatureMeta:
    label: str
    unit: str


FAULT_FEATURE_META: Final[dict[str, FeatureMeta]] = {
    "feeder_code": FeatureMeta("Feeder ID", ""),
    "rated_current_a": FeatureMeta("Feeder Rated Current", "A"),
    "voltage_kv": FeatureMeta("Bus Voltage", "kV"),
    "voltage_sag_pct": FeatureMeta("Voltage Sag", "%"),
    "current_a": FeatureMeta("Feeder Current", "A"),
    "load_ratio": FeatureMeta("Thermal Loading Ratio", "pu"),
    "active_power_mw": FeatureMeta("Active Power", "MW"),
    "reactive_power_mvar": FeatureMeta("Reactive Power", "MVAR"),
    "power_factor": FeatureMeta("Power Factor", ""),
    "frequency_hz": FeatureMeta("Grid Frequency", "Hz"),
    "thd_pct": FeatureMeta("Total Harmonic Distortion", "%"),
    "neutral_current_a": FeatureMeta("Neutral Current", "A"),
    "phase_imbalance_pct": FeatureMeta("Phase Imbalance", "%"),
    "ambient_temp_c": FeatureMeta("Ambient Temperature", "°C"),
    "transformer_temp_c": FeatureMeta("Transformer Oil/Winding Temp", "°C"),
    "temp_rise_c": FeatureMeta("Transformer Temp Rise", "°C"),
    "humidity_pct": FeatureMeta("Relative Humidity", "%"),
    "wind_speed_mps": FeatureMeta("Wind Speed", "m/s"),
    "transformer_temp_delta_3h": FeatureMeta("3h Transformer Temp Delta", "°C"),
    "thd_roll_mean_3h": FeatureMeta("3h Mean THD", "%"),
    "thd_delta_3h": FeatureMeta("3h THD Spike", "%"),
    "neutral_current_roll_mean_3h": FeatureMeta("3h Mean Neutral Current", "A"),
    "neutral_current_delta_3h": FeatureMeta("3h Neutral Current Spike", "A"),
    "imbalance_roll_mean_3h": FeatureMeta("3h Mean Phase Imbalance", "%"),
    "voltage_delta_3h": FeatureMeta("3h Voltage Change", "kV"),
    "load_ratio_roll_mean_6h": FeatureMeta("6h Mean Loading Ratio", "pu"),
    "hour_sin": FeatureMeta("Time-of-Day (sin)", ""),
    "hour_cos": FeatureMeta("Time-of-Day (cos)", ""),
}


def normalize_telemetry_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy sorted by (feeder_id, timestamp) with load_mw aliased."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    if "load_mw" not in out.columns:
        out["load_mw"] = out["active_power_mw"].astype(float)
    if "rated_current_a" not in out.columns:
        out["rated_current_a"] = out["feeder_id"].map(FEEDER_DEFAULT_RATED_CURRENT).fillna(500.0)
    if "load_ratio" not in out.columns:
        out["load_ratio"] = out["current_a"] / out["rated_current_a"]
    out.sort_values(["feeder_id", "timestamp"], inplace=True)
    out.reset_index(drop=True, inplace=True)
    return out


def _add_calendar_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], utc=True)
    hours = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
    dow = ts.dt.dayofweek.to_numpy(dtype=np.float64)

    df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["is_weekend"] = (dow >= 5).astype(np.int32)

    df["feeder_code"] = df["feeder_id"].map(FEEDER_CODE_MAP).fillna(-1).astype(np.int32)
    if "feeder_type" in df.columns:
        df["feeder_type_code"] = df["feeder_type"].map(FEEDER_TYPE_CODE_MAP).fillna(-1).astype(np.int32)
    else:
        df["feeder_type_code"] = df["feeder_code"]

    ambient = df["ambient_temp_c"].to_numpy(dtype=np.float64)
    df["cooling_degree_c"] = np.maximum(ambient - 24.0, 0.0)
    df["heating_degree_c"] = np.maximum(14.0 - ambient, 0.0)
    return df


def build_load_forecast_features(
    df: pd.DataFrame,
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build strictly causal lag, rolling, calendar, and weather features for load_mw forecasting."""
    work = normalize_telemetry_df(df)
    work = _add_calendar_weather_features(work)

    grouped = work.groupby("feeder_id", sort=False)["load_mw"]
    for lag in (1, 2, 3, 24, 48, 168):
        work[f"load_lag_{lag}h"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    work["load_roll_mean_6h"] = shifted.groupby(work["feeder_id"]).transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )
    work["load_roll_std_6h"] = shifted.groupby(work["feeder_id"]).transform(
        lambda s: s.rolling(6, min_periods=1).std().fillna(0.0)
    )
    work["load_roll_mean_24h"] = shifted.groupby(work["feeder_id"]).transform(
        lambda s: s.rolling(24, min_periods=1).mean()
    )
    work["load_roll_std_24h"] = shifted.groupby(work["feeder_id"]).transform(
        lambda s: s.rolling(24, min_periods=1).std().fillna(0.0)
    )

    if drop_na:
        work = work.dropna(subset=LOAD_FORECAST_FEATURES + ["load_mw"]).reset_index(drop=True)
    return work


def build_single_step_forecast_row(
    feeder_id: str,
    feeder_type: str,
    timestamp: pd.Timestamp,
    ambient_temp_c: float,
    humidity_pct: float,
    wind_speed_mps: float,
    load_history: list[float] | np.ndarray,
) -> dict[str, float | int]:
    """Construct a single-step feature dictionary for recursive multi-horizon load forecasting."""
    hist = np.asarray(load_history, dtype=np.float64)
    if len(hist) < 168:
        raise ValueError(f"load_history must have at least 168 hourly points, got {len(hist)}")

    hour = float(timestamp.hour) + float(timestamp.minute) / 60.0
    dow = float(timestamp.dayofweek)
    roll6 = hist[-6:]
    roll24 = hist[-24:]

    return {
        "feeder_code": FEEDER_CODE_MAP.get(feeder_id, -1),
        "feeder_type_code": FEEDER_TYPE_CODE_MAP.get(feeder_type, FEEDER_CODE_MAP.get(feeder_id, -1)),
        "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "is_weekend": int(dow >= 5),
        "ambient_temp_c": float(ambient_temp_c),
        "cooling_degree_c": float(max(ambient_temp_c - 24.0, 0.0)),
        "heating_degree_c": float(max(14.0 - ambient_temp_c, 0.0)),
        "humidity_pct": float(humidity_pct),
        "wind_speed_mps": float(wind_speed_mps),
        "load_lag_1h": float(hist[-1]),
        "load_lag_2h": float(hist[-2]),
        "load_lag_3h": float(hist[-3]),
        "load_lag_24h": float(hist[-24]),
        "load_lag_48h": float(hist[-48]),
        "load_lag_168h": float(hist[-168]),
        "load_roll_mean_6h": float(np.mean(roll6)),
        "load_roll_std_6h": float(np.std(roll6, ddof=1)) if len(roll6) > 1 else 0.0,
        "load_roll_mean_24h": float(np.mean(roll24)),
        "load_roll_std_24h": float(np.std(roll24, ddof=1)) if len(roll24) > 1 else 0.0,
    }


def build_fault_risk_features(
    df: pd.DataFrame,
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build causal physical, thermal, and short-window precursor features for fault-risk scoring."""
    work = normalize_telemetry_df(df)
    work = _add_calendar_weather_features(work)

    work["voltage_sag_pct"] = ((NOMINAL_KV - work["voltage_kv"]) / NOMINAL_KV) * 100.0
    work["temp_rise_c"] = work["transformer_temp_c"] - work["ambient_temp_c"]

    by_feeder = work.groupby("feeder_id", sort=False)
    work["transformer_temp_delta_3h"] = work["transformer_temp_c"] - by_feeder["transformer_temp_c"].shift(3)
    work["thd_roll_mean_3h"] = by_feeder["thd_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    work["thd_delta_3h"] = work["thd_pct"] - by_feeder["thd_pct"].shift(3)
    work["neutral_current_roll_mean_3h"] = by_feeder["neutral_current_a"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    work["neutral_current_delta_3h"] = work["neutral_current_a"] - by_feeder["neutral_current_a"].shift(3)
    work["imbalance_roll_mean_3h"] = by_feeder["phase_imbalance_pct"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    work["voltage_delta_3h"] = work["voltage_kv"] - by_feeder["voltage_kv"].shift(3)
    work["load_ratio_roll_mean_6h"] = by_feeder["load_ratio"].transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )

    if drop_na:
        work = work.dropna(subset=FAULT_RISK_FEATURES).reset_index(drop=True)
    else:
        for col in (
            "transformer_temp_delta_3h",
            "thd_delta_3h",
            "neutral_current_delta_3h",
            "voltage_delta_3h",
        ):
            work[col] = work[col].fillna(0.0)
    return work
