# GridFault — Distribution Grid Intelligence, Fault Prediction & Mitigation Platform

## Mandatory Execution Rule

WINDOWS SHELL RULE: Always run commands via `cmd /c` using `backend\venv\Scripts\python.exe` directly (e.g., `cmd /c backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt`). NEVER run PowerShell activation scripts (`Activate.ps1`).

---

## 1. System Overview

**GridFault** is an end-to-end distribution grid reliability, predictive fault analytics, digital-twin simulation, and automated mitigation platform. It ingests multi-feeder SCADA/AMI telemetry and weather signals, forecasts feeder demand, quantifies transformer and feeder stress, simulates operational contingencies, recommends/executes safe mitigation actions, and explains every risk score to grid operators.

---

## 2. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Backend API & Validation** | Python 3.12, FastAPI, Uvicorn, Pydantic v2 |
| **Data & Numerical Processing** | pandas, numpy, pyarrow (Parquet + CSV I/O) |
| **ML & Forecasting** | LightGBM, scikit-learn (time-series cross-validation, calibration, preprocessing, baselines) |
| **Persistence** | SQLite (local/dev) / PostgreSQL (production) for telemetry snapshots, alerts, simulation runs, and mitigation audit logs |
| **Testing** | pytest, httpx (FastAPI ASGI/API integration & regression tests) |
| **Frontend** | React + TypeScript (control-room dashboard, feeder telemetry charts, digital-twin controls, mitigation queue, explainability panels) |
| **Packaging & Deployment** | Docker (multi-stage backend & frontend containers, Compose) + live cloud deployment |

---

## 3. Core Architecture — 5 Modules

### Module 1: Load Forecasting
- **Purpose:** Predict hourly active power (`active_power_mw`), current (`current_a`), and peak demand across each feeder for short- and medium-term horizons (1h–24h ahead).
- **Modeling:** LightGBM regressors trained on lag features, rolling statistics, cyclical calendar features (hour, day-of-week, weekend), feeder metadata, and weather covariates (ambient temperature, humidity, wind speed), benchmarked against scikit-learn baselines with strict chronological train/validation/test splits.
- **Outputs:** Point forecasts, uncertainty intervals (quantile or residual bands), feeder-level MAPE/RMSE/MAE metrics, and peak-window alerts.

### Module 2: Transformer / Feeder Stress
- **Purpose:** Quantify real-time and near-term electrical/thermal stress and pre-fault degradation on transformers and distribution feeders.
- **Modeling:**
  - Physics-informed thermal model tracking transformer winding/oil temperature (`transformer_temp_c`), thermal inertia, loading ratio (`current_a / rated_capacity`), voltage sag (`voltage_kv`), power factor (`power_factor`), THD (`thd_pct`), phase imbalance (`phase_imbalance_pct`), and neutral current (`neutral_current_a`).
  - Composite asset `health_score` in `[0, 100]` and LightGBM binary/multi-class fault-risk classifiers predicting `fault_within_4h` and likely `fault_type` (`single_line_to_ground`, `line_to_line`, `thermal_overload`, `arcing_insulator`).
- **Outputs:** Per-feeder stress index, thermal headroom, asset health score, and calibrated 4-hour fault probability.

### Module 3: Digital-Twin Simulation
- **Purpose:** Provide an interactive feeder/substation digital twin to evaluate "what-if" scenarios before committing switching or dispatch changes.
- **Capabilities:**
  - Stress injection scenarios: heatwaves (+ambient temp), windstorms (+wind speed / overhead sway), industrial load surges, harmonic/imbalance disturbances.
  - Topology & asset interventions: feeder-to-feeder load transfer, BESS peak shaving, capacitor bank VAR compensation, LTC tap adjustment, and N-1 contingency switching.
  - Propagates modified operating conditions through the thermal, electrical, and ML risk models to compute counterfactual voltage, current, transformer temperature, health score, and fault probability trajectories.

### Module 4: Automated Mitigation Engine
- **Purpose:** Translate elevated feeder stress and predicted fault risk into prioritized, constraint-checked mitigation actions.
- **Capabilities:**
  - Rule- and optimization-backed playbook covering load transfer, demand response / non-critical load shedding, BESS discharge, reactive power / voltage regulation, and transformer cooling / preventive maintenance dispatch.
  - Evaluates expected risk reduction, thermal relief, MW curtailed, and operational cost while enforcing N-1 capacity and voltage-band guardrails (`±5%` nominal kV).
  - Supports human-in-the-loop approval or automated execution with full SQLite/PostgreSQL audit trail.

### Module 5: Explainable Risk Analysis
- **Purpose:** Ensure every risk alert and mitigation recommendation is transparent and auditable by control-room engineers.
- **Capabilities:**
  - Local feature attribution (LightGBM tree contributions / SHAP-compatible decomposition) identifying top drivers of `fault_within_4h` risk.
  - Physical threshold breakdown (e.g., transformer temp > thermal limit, THD > IEEE-519 threshold, neutral current spike, phase imbalance).
  - Precursor timeline comparison against historical fault signatures and counterfactual "minimum change to clear alert" guidance.

---

## 4. Telemetry Data Specification (Phase 1)

- **Generator/Loader:** `backend/data/generate_or_load.py`
- **Outputs:**
  - `backend/data/grid_telemetry.parquet`
  - `backend/data/grid_telemetry.csv`
- **Coverage:** 90-day **hourly** multi-feeder distribution telemetry (4 distinct feeders across 3 substations: urban commercial, suburban residential, industrial heavy, rural overhead; 2,160 hours × 4 feeders = 8,640 rows).
- **Columns:**
  - Identifiers & metadata: `timestamp` (UTC), `feeder_id`, `substation_id`, `feeder_type`
  - Electrical telemetry: `voltage_kv`, `current_a`, `active_power_mw`, `reactive_power_mvar`, `power_factor`, `frequency_hz`, `thd_pct`, `neutral_current_a`, `phase_imbalance_pct`
  - Thermal & weather telemetry: `ambient_temp_c`, `transformer_temp_c`, `humidity_pct`, `wind_speed_mps`
  - Health & fault targets: `health_score`, `fault_occurred`, `fault_within_4h`, `fault_type`

---

## 5. Phased Implementation Plan

1. **Phase 1 — Environment & Data Foundation:** Install Python dependencies, generate and verify the 90-day hourly multi-feeder telemetry dataset (`grid_telemetry.parquet` and `grid_telemetry.csv`).
2. **Phase 2 — Core Analytics & ML Engines:** Implement the 5 domain modules (`load_forecasting`, `feeder_stress`, `digital_twin`, `mitigation_engine`, `explainable_risk`) with clean Pydantic schemas and reproducible training/inference pipelines.
3. **Phase 3 — FastAPI Backend & Persistence:** Expose REST endpoints for telemetry, forecasts, stress diagnostics, digital-twin runs, mitigation plans, and risk explanations backed by SQLite/PostgreSQL and covered by `pytest` + `httpx` tests.
4. **Phase 4 — React + TypeScript Frontend:** Build the GridFault operator console with live feeder cards, forecast & thermal charts, digital-twin scenario simulator, mitigation workflow, and explainability drill-downs.
5. **Phase 5 — Dockerization & Live Deployment:** Containerize backend and frontend, configure environment/database settings, verify end-to-end health checks, and deploy live.
