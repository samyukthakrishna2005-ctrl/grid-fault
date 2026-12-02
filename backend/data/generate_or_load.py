"""Generate or load the 90-day hourly multi-feeder GridFault telemetry dataset."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_PARQUET_PATH = DATA_DIR / "grid_telemetry.parquet"
DEFAULT_CSV_PATH = DATA_DIR / "grid_telemetry.csv"
DEFAULT_DATA_PATH = DEFAULT_PARQUET_PATH

DEFAULT_START_UTC = "2026-09-01T00:00:00Z"
DEFAULT_DAYS = 90
DEFAULT_FREQ = "1h"
DEFAULT_SEED = 42
PRE_FAULT_HORIZON_HOURS = 4

FAULT_TYPES = (
    "single_line_to_ground",
    "line_to_line",
    "thermal_overload",
    "arcing_insulator",
)


@dataclass(frozen=True)
class FeederProfile:
    """Physical and operational profile for a distribution feeder."""

    feeder_id: str
    substation_id: str
    feeder_type: str
    nominal_kv: float
    rated_current_a: float
    base_current_a: float
    peak_current_a: float
    weekend_factor: float
    base_pf: float
    ambient_temp_offset_c: float
    wind_exposure: float
    fault_rate_per_90d: int


FEEDER_PROFILES: tuple[FeederProfile, ...] = (
    FeederProfile(
        feeder_id="FDR-01",
        substation_id="SUB-NORTH",
        feeder_type="urban_commercial",
        nominal_kv=13.8,
        rated_current_a=500.0,
        base_current_a=210.0,
        peak_current_a=430.0,
        weekend_factor=0.68,
        base_pf=0.94,
        ambient_temp_offset_c=1.5,
        wind_exposure=0.65,
        fault_rate_per_90d=6,
    ),
    FeederProfile(
        feeder_id="FDR-02",
        substation_id="SUB-NORTH",
        feeder_type="suburban_residential",
        nominal_kv=13.8,
        rated_current_a=420.0,
        base_current_a=155.0,
        peak_current_a=360.0,
        weekend_factor=1.08,
        base_pf=0.95,
        ambient_temp_offset_c=0.0,
        wind_exposure=1.05,
        fault_rate_per_90d=8,
    ),
    FeederProfile(
        feeder_id="FDR-03",
        substation_id="SUB-WEST",
        feeder_type="industrial_heavy",
        nominal_kv=13.8,
        rated_current_a=620.0,
        base_current_a=310.0,
        peak_current_a=540.0,
        weekend_factor=0.82,
        base_pf=0.89,
        ambient_temp_offset_c=2.2,
        wind_exposure=0.75,
        fault_rate_per_90d=10,
    ),
    FeederProfile(
        feeder_id="FDR-04",
        substation_id="SUB-EAST",
        feeder_type="rural_overhead",
        nominal_kv=13.8,
        rated_current_a=300.0,
        base_current_a=95.0,
        peak_current_a=235.0,
        weekend_factor=0.96,
        base_pf=0.93,
        ambient_temp_offset_c=-1.0,
        wind_exposure=1.55,
        fault_rate_per_90d=12,
    ),
)


def _diurnal_load_curve(
    hours: np.ndarray,
    is_weekend: np.ndarray,
    profile: FeederProfile,
) -> np.ndarray:
    """Compute normalized daily load profile in [0.15, 1.15] by feeder type."""
    if profile.feeder_type == "urban_commercial":
        shape = 0.25 + 0.72 * np.exp(-0.5 * ((hours - 13.5) / 4.0) ** 2)
    elif profile.feeder_type == "suburban_residential":
        morning = 0.45 * np.exp(-0.5 * ((hours - 8.5) / 2.2) ** 2)
        evening = 0.85 * np.exp(-0.5 * ((hours - 19.5) / 2.8) ** 2)
        shape = 0.20 + morning + evening
    elif profile.feeder_type == "industrial_heavy":
        day_shift = 0.65 * (1.0 / (1.0 + np.exp(-(hours - 6.0) * 1.4)))
        evening_drop = 1.0 / (1.0 + np.exp((hours - 21.0) * 1.2))
        shape = 0.35 + day_shift * evening_drop
    else:  # rural_overhead
        morning = 0.40 * np.exp(-0.5 * ((hours - 9.0) / 2.6) ** 2)
        evening = 0.75 * np.exp(-0.5 * ((hours - 18.5) / 3.0) ** 2)
        shape = 0.22 + morning + evening

    weekend_scale = np.where(is_weekend, profile.weekend_factor, 1.0)
    return np.clip(shape * weekend_scale, 0.15, 1.15)


def _inject_fault_episodes(
    rng: np.random.Generator,
    n_steps: int,
    steps_per_hour: int,
    profile: FeederProfile,
    wind_speed: np.ndarray,
    humidity: np.ndarray,
    ambient_temp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Inject realistic fault events and multi-hour physical precursor ramps."""
    fault_occurred = np.zeros(n_steps, dtype=np.int32)
    fault_type = np.full(n_steps, "none", dtype=object)

    precursor = {
        "voltage_delta_kv": np.zeros(n_steps, dtype=np.float64),
        "current_mult": np.ones(n_steps, dtype=np.float64),
        "pf_delta": np.zeros(n_steps, dtype=np.float64),
        "thd_delta": np.zeros(n_steps, dtype=np.float64),
        "neutral_delta_a": np.zeros(n_steps, dtype=np.float64),
        "imbalance_delta_pct": np.zeros(n_steps, dtype=np.float64),
        "temp_delta_c": np.zeros(n_steps, dtype=np.float64),
        "freq_delta_hz": np.zeros(n_steps, dtype=np.float64),
        "health_penalty": np.zeros(n_steps, dtype=np.float64),
    }

    min_gap = 18 * steps_per_hour
    warmup = 12 * steps_per_hour
    cooldown = 6 * steps_per_hour

    stress_score = (
        0.4 * (wind_speed / (np.max(wind_speed) + 1e-6))
        + 0.3 * (humidity / 100.0)
        + 0.3 * np.clip((ambient_temp - 20.0) / 20.0, 0.0, 1.0)
    )
    candidate_indices = np.arange(warmup, n_steps - cooldown)
    weights = 0.25 + stress_score[candidate_indices]
    weights /= weights.sum()

    chosen_starts: list[int] = []
    attempts = 0
    while len(chosen_starts) < profile.fault_rate_per_90d and attempts < 500:
        attempts += 1
        idx = int(rng.choice(candidate_indices, p=weights))
        if all(abs(idx - existing) >= min_gap for existing in chosen_starts):
            chosen_starts.append(idx)
    chosen_starts.sort()

    for start_idx in chosen_starts:
        if profile.feeder_type == "rural_overhead" or wind_speed[start_idx] > 11.0:
            probs = [0.48, 0.16, 0.10, 0.26]
        elif profile.feeder_type == "industrial_heavy":
            probs = [0.18, 0.27, 0.37, 0.18]
        elif humidity[start_idx] > 78.0:
            probs = [0.30, 0.15, 0.12, 0.43]
        else:
            probs = [0.30, 0.25, 0.25, 0.20]

        ftype = str(rng.choice(FAULT_TYPES, p=probs))
        precursor_len = int(rng.integers(3 * steps_per_hour, 8 * steps_per_hour + 1))
        fault_len = int(rng.integers(1, max(3, steps_per_hour + 1)))

        pre_start = max(0, start_idx - precursor_len)
        ramp = np.linspace(0.05, 1.0, start_idx - pre_start) ** 1.6
        fault_end = min(n_steps, start_idx + fault_len)

        fault_occurred[start_idx:fault_end] = 1
        fault_type[start_idx:fault_end] = ftype

        precursor["health_penalty"][pre_start:start_idx] += 38.0 * ramp
        precursor["health_penalty"][start_idx:fault_end] += 65.0

        if ftype == "single_line_to_ground":
            precursor["neutral_delta_a"][pre_start:start_idx] += 18.0 * ramp
            precursor["imbalance_delta_pct"][pre_start:start_idx] += 6.5 * ramp
            precursor["voltage_delta_kv"][pre_start:start_idx] -= 0.35 * ramp
            precursor["thd_delta"][pre_start:start_idx] += 1.4 * ramp

            precursor["neutral_delta_a"][start_idx:fault_end] += rng.uniform(55.0, 95.0)
            precursor["imbalance_delta_pct"][start_idx:fault_end] += rng.uniform(14.0, 24.0)
            precursor["voltage_delta_kv"][start_idx:fault_end] -= rng.uniform(1.8, 3.4)
            precursor["current_mult"][start_idx:fault_end] *= rng.uniform(1.45, 1.95)
            precursor["freq_delta_hz"][start_idx:fault_end] -= rng.uniform(0.08, 0.22)

        elif ftype == "line_to_line":
            precursor["imbalance_delta_pct"][pre_start:start_idx] += 8.0 * ramp
            precursor["pf_delta"][pre_start:start_idx] -= 0.06 * ramp
            precursor["voltage_delta_kv"][pre_start:start_idx] -= 0.45 * ramp
            precursor["current_mult"][pre_start:start_idx] *= 1.0 + 0.14 * ramp

            precursor["imbalance_delta_pct"][start_idx:fault_end] += rng.uniform(18.0, 30.0)
            precursor["pf_delta"][start_idx:fault_end] -= rng.uniform(0.14, 0.24)
            precursor["voltage_delta_kv"][start_idx:fault_end] -= rng.uniform(2.4, 4.2)
            precursor["current_mult"][start_idx:fault_end] *= rng.uniform(1.70, 2.35)
            precursor["freq_delta_hz"][start_idx:fault_end] -= rng.uniform(0.12, 0.28)

        elif ftype == "thermal_overload":
            precursor["current_mult"][pre_start:start_idx] *= 1.0 + 0.28 * ramp
            precursor["temp_delta_c"][pre_start:start_idx] += 19.0 * ramp
            precursor["pf_delta"][pre_start:start_idx] -= 0.045 * ramp
            precursor["voltage_delta_kv"][pre_start:start_idx] -= 0.30 * ramp

            precursor["current_mult"][start_idx:fault_end] *= rng.uniform(1.35, 1.65)
            precursor["temp_delta_c"][start_idx:fault_end] += rng.uniform(24.0, 34.0)
            precursor["pf_delta"][start_idx:fault_end] -= rng.uniform(0.08, 0.14)
            precursor["voltage_delta_kv"][start_idx:fault_end] -= rng.uniform(0.9, 1.7)
            precursor["freq_delta_hz"][start_idx:fault_end] -= rng.uniform(0.04, 0.12)

        else:  # arcing_insulator
            intermittent = rng.uniform(0.4, 1.2, size=start_idx - pre_start)
            precursor["thd_delta"][pre_start:start_idx] += 4.2 * ramp * intermittent
            precursor["neutral_delta_a"][pre_start:start_idx] += 11.0 * ramp * intermittent
            precursor["voltage_delta_kv"][pre_start:start_idx] -= 0.25 * ramp * intermittent

            precursor["thd_delta"][start_idx:fault_end] += rng.uniform(7.5, 13.5)
            precursor["neutral_delta_a"][start_idx:fault_end] += rng.uniform(28.0, 52.0)
            precursor["voltage_delta_kv"][start_idx:fault_end] -= rng.uniform(1.2, 2.5)
            precursor["current_mult"][start_idx:fault_end] *= rng.uniform(1.25, 1.60)
            precursor["freq_delta_hz"][start_idx:fault_end] -= rng.uniform(0.06, 0.18)

    return fault_occurred, fault_type, precursor


def _simulate_feeder(
    timestamps: pd.DatetimeIndex,
    profile: FeederProfile,
    rng: np.random.Generator,
    freq: str,
) -> pd.DataFrame:
    """Simulate continuous physical telemetry and fault precursors for one feeder."""
    n_steps = len(timestamps)
    step_delta = pd.Timedelta(freq)
    dt_hours = step_delta.total_seconds() / 3600.0
    steps_per_hour = max(1, int(round(1.0 / dt_hours)))

    hours = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    day_of_year = timestamps.dayofyear.to_numpy()
    is_weekend = timestamps.dayofweek.to_numpy() >= 5

    elapsed_days = (timestamps - timestamps[0]).total_seconds().to_numpy() / 86400.0
    seasonal_temp = 24.0 - 9.0 * (elapsed_days / max(elapsed_days[-1], 1.0))
    diurnal_temp = 5.5 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0)
    weather_wave = 3.0 * np.sin(2.0 * np.pi * day_of_year / 11.0 + rng.uniform(0, 2 * np.pi))
    ambient_temp_c = (
        seasonal_temp
        + diurnal_temp
        + weather_wave
        + profile.ambient_temp_offset_c
        + rng.normal(0.0, 0.7, size=n_steps)
    )

    humidity_pct = np.clip(
        64.0
        - 1.3 * diurnal_temp
        + 10.0 * np.cos(2.0 * np.pi * elapsed_days / 7.5 + rng.uniform(0, np.pi))
        + rng.normal(0.0, 3.5, size=n_steps),
        18.0,
        99.0,
    )

    # First-order autocorrelated wind speed scaled to step duration (tau = 4h).
    wind_keep = float(np.exp(-dt_hours / 4.0))
    wind_raw = np.zeros(n_steps, dtype=np.float64)
    wind_raw[0] = 4.0 * profile.wind_exposure
    for i in range(1, n_steps):
        wind_raw[i] = (
            wind_keep * wind_raw[i - 1]
            + (1.0 - wind_keep) * (4.2 * profile.wind_exposure)
            + rng.normal(0.0, 1.1 * np.sqrt(dt_hours))
        )
    storm_mask = rng.random(n_steps) < min(0.04, 0.015 * dt_hours / 0.25)
    wind_raw[storm_mask] += rng.uniform(4.0, 10.5, size=int(storm_mask.sum())) * profile.wind_exposure
    wind_speed_mps = np.clip(wind_raw, 0.2, 28.0)

    fault_occurred, fault_type, precursor = _inject_fault_episodes(
        rng=rng,
        n_steps=n_steps,
        steps_per_hour=steps_per_hour,
        profile=profile,
        wind_speed=wind_speed_mps,
        humidity=humidity_pct,
        ambient_temp=ambient_temp_c,
    )

    load_norm = _diurnal_load_curve(hours, is_weekend, profile)
    temp_load_boost = (
        1.0
        + 0.009 * np.maximum(ambient_temp_c - 24.0, 0.0)
        + 0.005 * np.maximum(14.0 - ambient_temp_c, 0.0)
    )
    base_current = profile.base_current_a + load_norm * (profile.peak_current_a - profile.base_current_a)
    current_a = np.clip(
        base_current * temp_load_boost * precursor["current_mult"] + rng.normal(0.0, 6.5, size=n_steps),
        20.0,
        1500.0,
    )

    load_ratio = current_a / profile.rated_current_a
    voltage_kv = np.clip(
        profile.nominal_kv
        - 0.28 * load_ratio
        + precursor["voltage_delta_kv"]
        + rng.normal(0.0, 0.045, size=n_steps),
        6.0,
        profile.nominal_kv * 1.08,
    )

    power_factor = np.clip(
        profile.base_pf
        - 0.02 * np.maximum(load_ratio - 0.7, 0.0)
        + precursor["pf_delta"]
        + rng.normal(0.0, 0.008, size=n_steps),
        0.55,
        0.998,
    )

    apparent_power_mva = np.sqrt(3.0) * voltage_kv * current_a / 1000.0
    active_power_mw = apparent_power_mva * power_factor
    reactive_power_mvar = apparent_power_mva * np.sqrt(np.maximum(1.0 - power_factor**2, 0.0))

    frequency_hz = np.clip(
        60.0 + precursor["freq_delta_hz"] + rng.normal(0.0, 0.014, size=n_steps),
        59.2,
        60.3,
    )

    thd_pct = np.clip(
        1.6
        + 1.3 * load_ratio
        + (0.9 if profile.feeder_type == "industrial_heavy" else 0.0)
        + precursor["thd_delta"]
        + rng.normal(0.0, 0.18, size=n_steps),
        0.6,
        25.0,
    )

    phase_imbalance_pct = np.clip(
        1.2
        + 0.9 * load_ratio
        + 0.08 * wind_speed_mps
        + precursor["imbalance_delta_pct"]
        + rng.normal(0.0, 0.25, size=n_steps),
        0.2,
        45.0,
    )

    neutral_current_a = np.clip(
        4.5
        + 0.028 * current_a
        + 0.45 * phase_imbalance_pct
        + precursor["neutral_delta_a"]
        + rng.normal(0.0, 1.2, size=n_steps),
        0.5,
        250.0,
    )

    # First-order transformer winding/oil thermal inertia (tau = 2.5h).
    thermal_alpha = 1.0 - float(np.exp(-dt_hours / 2.5))
    transformer_temp_c = np.zeros(n_steps, dtype=np.float64)
    transformer_temp_c[0] = ambient_temp_c[0] + 22.0
    for i in range(1, n_steps):
        steady_rise = 16.0 + 28.0 * (load_ratio[i] ** 1.7)
        target_temp = ambient_temp_c[i] + steady_rise + precursor["temp_delta_c"][i]
        transformer_temp_c[i] = (
            (1.0 - thermal_alpha) * transformer_temp_c[i - 1]
            + thermal_alpha * target_temp
            + rng.normal(0.0, 0.3)
        )

    horizon_steps = max(1, int(round(PRE_FAULT_HORIZON_HOURS / dt_hours)))
    fault_series = pd.Series(fault_occurred)
    fault_within_4h = (
        fault_series.shift(-1)
        .iloc[::-1]
        .rolling(window=horizon_steps, min_periods=1)
        .max()
        .iloc[::-1]
        .fillna(0)
        .astype(np.int32)
        .to_numpy()
    )

    thermal_stress = np.maximum(transformer_temp_c - 75.0, 0.0) * 0.65
    harmonic_stress = np.maximum(thd_pct - 4.0, 0.0) * 2.2
    imbalance_stress = np.maximum(phase_imbalance_pct - 4.0, 0.0) * 1.4
    health_score = np.clip(
        97.0
        - thermal_stress
        - harmonic_stress
        - imbalance_stress
        - precursor["health_penalty"]
        + rng.normal(0.0, 1.0, size=n_steps),
        5.0,
        100.0,
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "feeder_id": profile.feeder_id,
            "substation_id": profile.substation_id,
            "feeder_type": profile.feeder_type,
            "rated_current_a": profile.rated_current_a,
            "voltage_kv": np.round(voltage_kv, 4),
            "current_a": np.round(current_a, 3),
            "load_ratio": np.round(load_ratio, 4),
            "active_power_mw": np.round(active_power_mw, 4),
            "reactive_power_mvar": np.round(reactive_power_mvar, 4),
            "power_factor": np.round(power_factor, 4),
            "frequency_hz": np.round(frequency_hz, 4),
            "thd_pct": np.round(thd_pct, 3),
            "neutral_current_a": np.round(neutral_current_a, 3),
            "phase_imbalance_pct": np.round(phase_imbalance_pct, 3),
            "ambient_temp_c": np.round(ambient_temp_c, 2),
            "transformer_temp_c": np.round(transformer_temp_c, 2),
            "humidity_pct": np.round(humidity_pct, 2),
            "wind_speed_mps": np.round(wind_speed_mps, 2),
            "health_score": np.round(health_score, 2),
            "fault_occurred": fault_occurred,
            "fault_within_4h": fault_within_4h,
            "fault_type": fault_type,
        }
    )


def generate_dataset(
    days: int = DEFAULT_DAYS,
    freq: str = DEFAULT_FREQ,
    seed: int = DEFAULT_SEED,
    start_utc: str = DEFAULT_START_UTC,
) -> pd.DataFrame:
    """Generate the synthetic 90-day hourly multi-feeder GridFault telemetry DataFrame."""
    if days <= 0:
        raise ValueError(f"days must be positive, got {days}")

    periods = int(pd.Timedelta(days=days) / pd.Timedelta(freq))
    if periods <= 0:
        raise ValueError(f"freq={freq!r} produces zero periods over {days} days")

    timestamps = pd.date_range(start=start_utc, periods=periods, freq=freq, tz="UTC")
    rng = np.random.default_rng(seed)

    frames = [
        _simulate_feeder(timestamps=timestamps, profile=profile, rng=rng, freq=freq)
        for profile in FEEDER_PROFILES
    ]
    df = pd.concat(frames, ignore_index=True)
    df.sort_values(["timestamp", "feeder_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def save_dataset(
    df: pd.DataFrame,
    parquet_path: str | Path = DEFAULT_PARQUET_PATH,
    csv_path: str | Path = DEFAULT_CSV_PATH,
) -> tuple[Path, Path]:
    """Persist telemetry DataFrame to both Parquet and CSV."""
    p_path = Path(parquet_path)
    c_path = Path(csv_path)
    p_path.parent.mkdir(parents=True, exist_ok=True)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p_path, index=False, engine="pyarrow")
    df.to_csv(c_path, index=False)
    return p_path, c_path


def generate_or_load(
    path: str | Path = DEFAULT_PARQUET_PATH,
    csv_path: str | Path | None = DEFAULT_CSV_PATH,
    force_regenerate: bool = False,
    days: int = DEFAULT_DAYS,
    freq: str = DEFAULT_FREQ,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Load cached GridFault telemetry Parquet/CSV dataset or generate and save both."""
    parquet_target = Path(path)
    csv_target = Path(csv_path) if csv_path is not None else parquet_target.with_suffix(".csv")

    if parquet_target.exists() and not force_regenerate:
        df = pd.read_parquet(parquet_target)
        if not csv_target.exists():
            csv_target.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_target, index=False)
        return df

    df = generate_dataset(days=days, freq=freq, seed=seed)
    save_dataset(df, parquet_path=parquet_target, csv_path=csv_target)
    return df


def get_dataset_summary(
    df: pd.DataFrame,
    parquet_path: Path | None = None,
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """Return summary metrics for verification and logging."""
    fault_counts = df.loc[df["fault_occurred"] == 1, "fault_type"].value_counts().to_dict()
    feeder_stats = (
        df.groupby("feeder_id", sort=True)
        .agg(
            rows=("timestamp", "count"),
            mean_mw=("active_power_mw", "mean"),
            max_mw=("active_power_mw", "max"),
            max_temp_c=("transformer_temp_c", "max"),
            min_health=("health_score", "min"),
            faults=("fault_occurred", "sum"),
        )
        .round(2)
        .to_dict(orient="index")
    )
    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "feeders": sorted(df["feeder_id"].unique().tolist()),
        "start_utc": str(df["timestamp"].min()),
        "end_utc": str(df["timestamp"].max()),
        "fault_rows": int(df["fault_occurred"].sum()),
        "fault_within_4h_rows": int(df["fault_within_4h"].sum()),
        "fault_within_4h_pct": round(float(df["fault_within_4h"].mean() * 100.0), 2),
        "fault_type_counts": {str(k): int(v) for k, v in fault_counts.items()},
        "null_cells": int(df.isna().sum().sum()),
        "feeder_stats": feeder_stats,
    }
    if parquet_path is not None and parquet_path.exists():
        summary["parquet_path"] = str(parquet_path)
        summary["parquet_size_kb"] = round(parquet_path.stat().st_size / 1024.0, 2)
    if csv_path is not None and csv_path.exists():
        summary["csv_path"] = str(csv_path)
        summary["csv_size_kb"] = round(csv_path.stat().st_size / 1024.0, 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or load the 90-day hourly multi-feeder GridFault telemetry dataset."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_PARQUET_PATH, help="Output Parquet path.")
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV_PATH, help="Output CSV path.")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Number of days to simulate.")
    parser.add_argument("--freq", type=str, default=DEFAULT_FREQ, help="Sampling frequency (e.g. 1h).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--force", action="store_true", help="Regenerate even if output files exist.")
    args = parser.parse_args()

    df = generate_or_load(
        path=args.output,
        csv_path=args.csv_output,
        force_regenerate=args.force,
        days=args.days,
        freq=args.freq,
        seed=args.seed,
    )
    summary = get_dataset_summary(df, parquet_path=args.output, csv_path=args.csv_output)
    print("GridFault telemetry dataset ready:")
    for key, value in summary.items():
        if key == "feeder_stats":
            print("  feeder_stats:")
            for fid, stats in value.items():
                print(f"    {fid}: {stats}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
