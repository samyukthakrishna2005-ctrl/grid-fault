"""Training and chronological backtesting pipeline for GridFault ML models."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.features import (  # noqa: E402
    FAULT_RISK_FEATURES,
    LOAD_FORECAST_FEATURES,
    build_fault_risk_features,
    build_load_forecast_features,
    build_single_step_forecast_row,
    normalize_telemetry_df,
)

DEFAULT_DATA_PATH = PROJECT_ROOT / "backend" / "data" / "grid_telemetry.parquet"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

RISK_TIER_THRESHOLDS: dict[str, float] = {
    "moderate_min_pct": 15.0,
    "high_min_pct": 40.0,
    "critical_min_pct": 70.0,
}


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-3)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mape": round(_safe_mape(y_true, y_pred), 3),
    }


def _chronological_cutoffs(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    min_ts = df["timestamp"].min()
    max_ts = df["timestamp"].max()
    total_span = max_ts - min_ts
    train_end = min_ts + pd.Timedelta(seconds=int(total_span.total_seconds() * (60.0 / 90.0)))
    val_end = min_ts + pd.Timedelta(seconds=int(total_span.total_seconds() * (75.0 / 90.0)))
    return train_end, val_end


def _evaluate_multi_horizon_load(
    model: lgb.LGBMRegressor,
    raw_df: pd.DataFrame,
    test_start: pd.Timestamp,
    horizons: tuple[int, ...] = (24, 48, 72),
    stride_hours: int = 12,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Run causal recursive multi-horizon backtests across all feeders in the test window."""
    max_h = max(horizons)
    errors_by_horizon: dict[int, list[tuple[float, float]]] = {h: [] for h in horizons}
    all_step_residuals: dict[int, list[float]] = {h: [] for h in range(1, max_h + 1)}

    for feeder_id, fdf in raw_df.groupby("feeder_id", sort=True):
        fdf = fdf.sort_values("timestamp").reset_index(drop=True)
        timestamps = fdf["timestamp"].to_numpy()
        load_vals = fdf["load_mw"].to_numpy(dtype=np.float64)
        amb_vals = fdf["ambient_temp_c"].to_numpy(dtype=np.float64)
        hum_vals = fdf["humidity_pct"].to_numpy(dtype=np.float64)
        wind_vals = fdf["wind_speed_mps"].to_numpy(dtype=np.float64)
        feeder_type = str(fdf["feeder_type"].iloc[0])

        test_indices = np.where(fdf["timestamp"] >= test_start)[0]
        if len(test_indices) == 0:
            continue
        first_test_idx = int(test_indices[0])
        start_idx = max(168, first_test_idx)

        for origin_idx in range(start_idx, len(fdf) - max_h + 1, stride_hours):
            history = load_vals[:origin_idx].tolist()
            rows = []
            for step in range(max_h):
                target_idx = origin_idx + step
                row = build_single_step_forecast_row(
                    feeder_id=str(feeder_id),
                    feeder_type=feeder_type,
                    timestamp=pd.Timestamp(timestamps[target_idx]),
                    ambient_temp_c=float(amb_vals[target_idx]),
                    humidity_pct=float(hum_vals[target_idx]),
                    wind_speed_mps=float(wind_vals[target_idx]),
                    load_history=history,
                )
                row_df = pd.DataFrame([row], columns=LOAD_FORECAST_FEATURES)
                pred_mw = float(model.predict(row_df)[0])
                pred_mw = max(pred_mw, 0.05)
                actual_mw = float(load_vals[target_idx])
                history.append(pred_mw)
                rows.append((step + 1, actual_mw, pred_mw))
                all_step_residuals[step + 1].append(actual_mw - pred_mw)

            for h in horizons:
                subset = rows[:h]
                errors_by_horizon[h].extend((a, p) for _, a, p in subset)

    horizon_metrics: dict[str, dict[str, float]] = {}
    for h in horizons:
        pairs = errors_by_horizon[h]
        y_t = np.array([a for a, _ in pairs], dtype=np.float64)
        y_p = np.array([p for _, p in pairs], dtype=np.float64)
        horizon_metrics[f"{h}h"] = _regression_metrics(y_t, y_p)

    bucket_stds = {
        "h_1_24": round(float(np.std([e for h in range(1, 25) for e in all_step_residuals[h]])), 4),
        "h_25_48": round(float(np.std([e for h in range(25, 49) for e in all_step_residuals[h]])), 4),
        "h_49_72": round(float(np.std([e for h in range(49, 73) for e in all_step_residuals[h]])), 4),
    }
    return horizon_metrics, bucket_stds


def train_load_forecaster(
    raw_df: pd.DataFrame,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train LightGBM load_mw regressor, baseline Ridge model, and evaluate multi-horizon backtests."""
    feat_df = build_load_forecast_features(raw_df, drop_na=True)
    train_df = feat_df[feat_df["timestamp"] < train_end]
    val_df = feat_df[(feat_df["timestamp"] >= train_end) & (feat_df["timestamp"] < val_end)]
    test_df = feat_df[feat_df["timestamp"] >= val_end]

    X_train, y_train = train_df[LOAD_FORECAST_FEATURES], train_df["load_mw"].to_numpy()
    X_val, y_val = val_df[LOAD_FORECAST_FEATURES], val_df["load_mw"].to_numpy()
    X_test, y_test = test_df[LOAD_FORECAST_FEATURES], test_df["load_mw"].to_numpy()

    model = lgb.LGBMRegressor(
        n_estimators=700,
        learning_rate=0.035,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.9,
        subsample=0.9,
        reg_alpha=0.1,
        reg_lambda=0.5,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    test_pred = np.maximum(model.predict(X_test), 0.05)
    lgb_1step_metrics = _regression_metrics(y_test, test_pred)

    ridge_baseline = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge_baseline.fit(X_train, y_train)
    ridge_pred = np.maximum(ridge_baseline.predict(X_test), 0.05)
    ridge_metrics = _regression_metrics(y_test, ridge_pred)

    per_feeder_metrics: dict[str, dict[str, float]] = {}
    for fid, sub in test_df.groupby("feeder_id", sort=True):
        preds = np.maximum(model.predict(sub[LOAD_FORECAST_FEATURES]), 0.05)
        per_feeder_metrics[str(fid)] = _regression_metrics(sub["load_mw"].to_numpy(), preds)

    horizon_metrics, horizon_residual_stds = _evaluate_multi_horizon_load(
        model=model,
        raw_df=raw_df,
        test_start=val_end,
        horizons=(24, 48, 72),
        stride_hours=12,
    )

    residual_std_1step = float(np.std(y_test - test_pred))
    artifact = {
        "model": model,
        "features": list(LOAD_FORECAST_FEATURES),
        "residual_std_1step_mw": round(residual_std_1step, 4),
        "horizon_residual_stds_mw": horizon_residual_stds,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metrics = {
        "split_rows": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "one_step_test": lgb_1step_metrics,
        "baseline_ridge_one_step_test": ridge_metrics,
        "multi_horizon_test": horizon_metrics,
        "per_feeder_one_step_test": per_feeder_metrics,
        "horizon_residual_stds_mw": horizon_residual_stds,
    }
    return artifact, metrics


def train_fault_classifier(
    raw_df: pd.DataFrame,
    train_end: pd.Timestamp,
    val_end: pd.Timestamp,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train LightGBM fault_within_4h classifier with Platt probability calibration."""
    feat_df = build_fault_risk_features(raw_df, drop_na=True)
    train_df = feat_df[feat_df["timestamp"] < train_end]
    val_df = feat_df[(feat_df["timestamp"] >= train_end) & (feat_df["timestamp"] < val_end)]
    test_df = feat_df[feat_df["timestamp"] >= val_end]

    X_train = train_df[FAULT_RISK_FEATURES]
    y_train = train_df["fault_within_4h"].to_numpy(dtype=np.int32)
    X_val = val_df[FAULT_RISK_FEATURES]
    y_val = val_df["fault_within_4h"].to_numpy(dtype=np.int32)
    X_test = test_df[FAULT_RISK_FEATURES]
    y_test = test_df["fault_within_4h"].to_numpy(dtype=np.int32)

    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int(len(y_train) - pos_count))
    scale_pos_weight = min(15.0, float(neg_count / pos_count))

    # Enforce physical monotonicity so Digital-Twin stress increases and mitigations reduce risk consistently.
    monotone_map = {
        "voltage_kv": -1,
        "voltage_sag_pct": 1,
        "current_a": 1,
        "load_ratio": 1,
        "active_power_mw": 1,
        "power_factor": -1,
        "thd_pct": 1,
        "neutral_current_a": 1,
        "phase_imbalance_pct": 1,
        "ambient_temp_c": 1,
        "transformer_temp_c": 1,
        "temp_rise_c": 1,
        "transformer_temp_delta_3h": 1,
        "thd_roll_mean_3h": 1,
        "thd_delta_3h": 1,
        "neutral_current_roll_mean_3h": 1,
        "neutral_current_delta_3h": 1,
        "imbalance_roll_mean_3h": 1,
        "voltage_delta_3h": -1,
        "load_ratio_roll_mean_6h": 1,
    }
    monotone_constraints = [monotone_map.get(f, 0) for f in FAULT_RISK_FEATURES]

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_constraints,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    val_raw_margin = clf.booster_.predict(X_val, raw_score=True)
    val_uncal_prob = 1.0 / (1.0 + np.exp(-val_raw_margin))

    # Platt scaling on chronological validation log-odds preserves exact affine additivity for pred_contrib=True.
    platt = LogisticRegression(C=1.0, solver="newton-cg")
    platt.fit(val_raw_margin.reshape(-1, 1), y_val)
    platt_slope = float(platt.coef_[0][0])
    platt_intercept = float(platt.intercept_[0])
    if platt_slope <= 0.0:
        platt_slope = 1.0
        platt_intercept = 0.0

    test_raw_margin = clf.booster_.predict(X_test, raw_score=True)
    test_uncal_prob = 1.0 / (1.0 + np.exp(-test_raw_margin))
    test_cal_margin = platt_slope * test_raw_margin + platt_intercept
    test_cal_prob = 1.0 / (1.0 + np.exp(-test_cal_margin))

    pred_labels_50 = (test_cal_prob >= 0.5).astype(np.int32)
    pred_labels_alert = (test_cal_prob >= 0.15).astype(np.int32)

    importances = {
        feat: int(imp)
        for feat, imp in sorted(
            zip(FAULT_RISK_FEATURES, clf.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    artifact = {
        "model": clf,
        "features": list(FAULT_RISK_FEATURES),
        "platt_slope": platt_slope,
        "platt_intercept": platt_intercept,
        "risk_tier_thresholds": dict(RISK_TIER_THRESHOLDS),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metrics = {
        "split_rows": {
            "train": int(len(train_df)),
            "train_positives": int(y_train.sum()),
            "validation": int(len(val_df)),
            "validation_positives": int(y_val.sum()),
            "test": int(len(test_df)),
            "test_positives": int(y_test.sum()),
        },
        "calibration": {
            "method": "platt_sigmoid_on_validation_log_odds",
            "platt_slope": round(platt_slope, 6),
            "platt_intercept": round(platt_intercept, 6),
            "val_brier_uncalibrated": round(float(brier_score_loss(y_val, val_uncal_prob)), 5),
            "test_brier_uncalibrated": round(float(brier_score_loss(y_test, test_uncal_prob)), 5),
            "test_brier_calibrated": round(float(brier_score_loss(y_test, test_cal_prob)), 5),
        },
        "test_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, test_cal_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_cal_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_test, test_cal_prob)), 5),
            "f1_at_50pct": round(float(f1_score(y_test, pred_labels_50, zero_division=0)), 4),
            "precision_at_50pct": round(float(precision_score(y_test, pred_labels_50, zero_division=0)), 4),
            "recall_at_50pct": round(float(recall_score(y_test, pred_labels_50, zero_division=0)), 4),
            "recall_at_moderate_15pct": round(float(recall_score(y_test, pred_labels_alert, zero_division=0)), 4),
        },
        "top_feature_importances": dict(list(importances.items())[:10]),
    }
    return artifact, metrics


def train_all_models(
    data_path: str | Path = DEFAULT_DATA_PATH,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Load telemetry dataset, train both models, and save artifacts + metrics JSON."""
    source_path = Path(data_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Telemetry dataset not found at {source_path}")

    raw_df = normalize_telemetry_df(pd.read_parquet(source_path))
    train_end, val_end = _chronological_cutoffs(raw_df)

    load_artifact, load_metrics = train_load_forecaster(raw_df, train_end=train_end, val_end=val_end, seed=seed)
    fault_artifact, fault_metrics = train_fault_classifier(raw_df, train_end=train_end, val_end=val_end, seed=seed)

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load_model_path = out_dir / "load_forecaster.joblib"
    fault_model_path = out_dir / "fault_classifier.joblib"
    metrics_path = out_dir / "metrics.json"

    joblib.dump(load_artifact, load_model_path)
    joblib.dump(fault_artifact, fault_model_path)

    full_metrics: dict[str, Any] = {
        "dataset_path": str(source_path),
        "dataset_rows": int(len(raw_df)),
        "train_end_utc": str(train_end),
        "val_end_utc": str(val_end),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "load_forecasting": load_metrics,
        "fault_risk_classification": fault_metrics,
        "artifacts": {
            "load_forecaster": str(load_model_path),
            "fault_classifier": str(fault_model_path),
            "metrics": str(metrics_path),
        },
    }
    metrics_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")
    return full_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GridFault LightGBM load forecaster and fault-risk classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to grid_telemetry.parquet.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR, help="Output artifacts directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    metrics = train_all_models(data_path=args.data, artifacts_dir=args.artifacts_dir, seed=args.seed)
    print("GridFault Phase 2 training complete:")
    print(f"  Load 1-step test: {metrics['load_forecasting']['one_step_test']}")
    print(f"  Load Ridge baseline: {metrics['load_forecasting']['baseline_ridge_one_step_test']}")
    print(f"  Load multi-horizon test: {metrics['load_forecasting']['multi_horizon_test']}")
    print(f"  Fault classifier test: {metrics['fault_risk_classification']['test_metrics']}")
    print(f"  Fault calibration: {metrics['fault_risk_classification']['calibration']}")
    print(f"  Saved metrics: {metrics['artifacts']['metrics']}")


if __name__ == "__main__":
    main()
