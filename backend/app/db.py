"""Persistence layer for GridFault (SQLite by default, configurable via DATABASE_URL for PostgreSQL)."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "gridfault.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def get_database_url(database_url: str | None = None) -> str:
    """Resolve database URL from argument, environment, or default SQLite path."""
    return database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL


def _is_postgres(url: str) -> bool:
    return url.startswith("postgresql://") or url.startswith("postgres://")


def _sqlite_path_from_url(url: str) -> str:
    if url == "sqlite:///:memory:":
        return ":memory:"
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///") :]
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    raise ValueError(f"Unsupported SQLite URL format: {url!r}")


def _adapt_sql(sql: str, postgres: bool) -> str:
    if postgres:
        return sql.replace("?", "%s")
    return sql


@contextmanager
def get_connection(database_url: str | None = None) -> Iterator[tuple[Any, bool]]:
    """Yield (connection, is_postgres) and manage commit/rollback cleanly."""
    url = get_database_url(database_url)
    postgres = _is_postgres(url)

    if postgres:
        try:
            import psycopg  # type: ignore[import-not-found]

            conn = psycopg.connect(url)
        except ImportError:
            try:
                import psycopg2  # type: ignore[import-not-found]

                conn = psycopg2.connect(url)
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL DATABASE_URL configured, but neither psycopg nor psycopg2 is installed."
                ) from exc
        try:
            yield conn, True
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        db_path = _sqlite_path_from_url(url)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn, False
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def _rows_to_dicts(cursor: Any, rows: list[Any], postgres: bool) -> list[dict[str, Any]]:
    if not rows:
        return []
    if postgres:
        cols = [desc[0] for desc in cursor.description]
        return [dict(zip(cols, row)) for row in rows]
    return [dict(row) for row in rows]


def init_db(database_url: str | None = None) -> None:
    """Create GridFault tables if they do not exist."""
    url = get_database_url(database_url)
    postgres = _is_postgres(url)
    pk_col = "SERIAL PRIMARY KEY" if postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"

    ddl_statements = [
        f"""
        CREATE TABLE IF NOT EXISTS simulation_runs (
            id {pk_col},
            run_uuid TEXT NOT NULL UNIQUE,
            created_at_utc TEXT NOT NULL,
            feeder_id TEXT NOT NULL,
            target_feeder_id TEXT,
            ambient_temp_delta_c REAL NOT NULL,
            load_surge_pct REAL NOT NULL,
            load_transfer_pct REAL NOT NULL,
            baseline_json TEXT NOT NULL,
            simulated_json TEXT NOT NULL,
            deltas_json TEXT NOT NULL,
            notes TEXT
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS mitigation_logs (
            id {pk_col},
            action_uuid TEXT NOT NULL UNIQUE,
            created_at_utc TEXT NOT NULL,
            feeder_id TEXT NOT NULL,
            action_type TEXT NOT NULL,
            title TEXT NOT NULL,
            status TEXT NOT NULL,
            baseline_risk_pct REAL NOT NULL,
            projected_risk_pct REAL NOT NULL,
            risk_reduction_pct REAL NOT NULL,
            cooling_delta_c REAL NOT NULL,
            estimated_cost_usd REAL NOT NULL,
            mw_impact REAL NOT NULL,
            parameters_json TEXT NOT NULL,
            rationale TEXT NOT NULL,
            operator_id TEXT
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS telemetry_snapshots (
            id {pk_col},
            recorded_at_utc TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            feeder_id TEXT NOT NULL,
            substation_id TEXT NOT NULL,
            voltage_kv REAL NOT NULL,
            current_a REAL NOT NULL,
            active_power_mw REAL NOT NULL,
            reactive_power_mvar REAL NOT NULL,
            power_factor REAL NOT NULL,
            thd_pct REAL NOT NULL,
            neutral_current_a REAL NOT NULL,
            phase_imbalance_pct REAL NOT NULL,
            ambient_temp_c REAL NOT NULL,
            transformer_temp_c REAL NOT NULL,
            health_score REAL NOT NULL,
            fault_probability_pct REAL,
            risk_tier TEXT
        )
        """,
    ]

    with get_connection(url) as (conn, _):
        cur = conn.cursor()
        for stmt in ddl_statements:
            cur.execute(stmt)


def save_simulation_run(
    feeder_id: str,
    ambient_temp_delta_c: float,
    load_surge_pct: float,
    load_transfer_pct: float,
    baseline: dict[str, Any],
    simulated: dict[str, Any],
    deltas: dict[str, Any],
    target_feeder_id: str | None = None,
    notes: str | None = None,
    run_uuid: str | None = None,
    database_url: str | None = None,
) -> str:
    """Persist a digital-twin simulation run and return its run_uuid."""
    init_db(database_url)
    uid = run_uuid or str(uuid.uuid4())
    now_utc = datetime.now(timezone.utc).isoformat()

    sql = """
    INSERT INTO simulation_runs (
        run_uuid, created_at_utc, feeder_id, target_feeder_id,
        ambient_temp_delta_c, load_surge_pct, load_transfer_pct,
        baseline_json, simulated_json, deltas_json, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = (
        uid,
        now_utc,
        feeder_id,
        target_feeder_id,
        float(ambient_temp_delta_c),
        float(load_surge_pct),
        float(load_transfer_pct),
        json.dumps(baseline),
        json.dumps(simulated),
        json.dumps(deltas),
        notes,
    )
    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.execute(_adapt_sql(sql, pg), params)
    return uid


def list_simulation_runs(
    limit: int = 50,
    feeder_id: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent simulation runs ordered newest first."""
    init_db(database_url)
    if feeder_id:
        sql = "SELECT * FROM simulation_runs WHERE feeder_id = ? ORDER BY id DESC LIMIT ?"
        params: tuple[Any, ...] = (feeder_id, int(limit))
    else:
        sql = "SELECT * FROM simulation_runs ORDER BY id DESC LIMIT ?"
        params = (int(limit),)

    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.execute(_adapt_sql(sql, pg), params)
        rows = _rows_to_dicts(cur, cur.fetchall(), pg)

    for row in rows:
        row["baseline"] = json.loads(row.pop("baseline_json"))
        row["simulated"] = json.loads(row.pop("simulated_json"))
        row["deltas"] = json.loads(row.pop("deltas_json"))
    return rows


def save_mitigation_log(
    feeder_id: str,
    action_type: str,
    title: str,
    status: str,
    baseline_risk_pct: float,
    projected_risk_pct: float,
    risk_reduction_pct: float,
    cooling_delta_c: float,
    estimated_cost_usd: float,
    mw_impact: float,
    parameters: dict[str, Any],
    rationale: str,
    operator_id: str | None = None,
    action_uuid: str | None = None,
    database_url: str | None = None,
) -> str:
    """Persist a mitigation recommendation or execution log and return action_uuid."""
    init_db(database_url)
    uid = action_uuid or str(uuid.uuid4())
    now_utc = datetime.now(timezone.utc).isoformat()

    sql = """
    INSERT INTO mitigation_logs (
        action_uuid, created_at_utc, feeder_id, action_type, title, status,
        baseline_risk_pct, projected_risk_pct, risk_reduction_pct,
        cooling_delta_c, estimated_cost_usd, mw_impact,
        parameters_json, rationale, operator_id
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = (
        uid,
        now_utc,
        feeder_id,
        action_type,
        title,
        status,
        float(baseline_risk_pct),
        float(projected_risk_pct),
        float(risk_reduction_pct),
        float(cooling_delta_c),
        float(estimated_cost_usd),
        float(mw_impact),
        json.dumps(parameters),
        rationale,
        operator_id,
    )
    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.execute(_adapt_sql(sql, pg), params)
    return uid


def update_mitigation_status(
    action_uuid: str,
    status: str,
    operator_id: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Update status and optional operator_id on an existing mitigation log."""
    init_db(database_url)
    sql = "UPDATE mitigation_logs SET status = ?, operator_id = COALESCE(?, operator_id) WHERE action_uuid = ?"
    select_sql = "SELECT * FROM mitigation_logs WHERE action_uuid = ?"

    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.execute(_adapt_sql(sql, pg), (status, operator_id, action_uuid))
        cur.execute(_adapt_sql(select_sql, pg), (action_uuid,))
        rows = _rows_to_dicts(cur, cur.fetchall(), pg)

    if not rows:
        return None
    row = rows[0]
    row["parameters"] = json.loads(row.pop("parameters_json"))
    return row


def list_mitigation_logs(
    limit: int = 50,
    feeder_id: str | None = None,
    status: str | None = None,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query mitigation audit logs ordered newest first."""
    init_db(database_url)
    clauses: list[str] = []
    params: list[Any] = []
    if feeder_id:
        clauses.append("feeder_id = ?")
        params.append(feeder_id)
    if status:
        clauses.append("status = ?")
        params.append(status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM mitigation_logs {where} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.execute(_adapt_sql(sql, pg), tuple(params))
        rows = _rows_to_dicts(cur, cur.fetchall(), pg)

    for row in rows:
        row["parameters"] = json.loads(row.pop("parameters_json"))
    return rows


def save_telemetry_snapshot(
    snapshot: dict[str, Any],
    database_url: str | None = None,
) -> int:
    """Insert a single telemetry snapshot row and return inserted row count."""
    return bulk_insert_telemetry_snapshots([snapshot], database_url=database_url)


def bulk_insert_telemetry_snapshots(
    snapshots: list[dict[str, Any]],
    database_url: str | None = None,
) -> int:
    """Insert one or more telemetry snapshots into telemetry_snapshots."""
    if not snapshots:
        return 0
    init_db(database_url)
    now_utc = datetime.now(timezone.utc).isoformat()

    sql = """
    INSERT INTO telemetry_snapshots (
        recorded_at_utc, timestamp_utc, feeder_id, substation_id,
        voltage_kv, current_a, active_power_mw, reactive_power_mvar,
        power_factor, thd_pct, neutral_current_a, phase_imbalance_pct,
        ambient_temp_c, transformer_temp_c, health_score,
        fault_probability_pct, risk_tier
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    rows = [
        (
            now_utc,
            str(item["timestamp_utc"]),
            str(item["feeder_id"]),
            str(item.get("substation_id", "SUB-NORTH")),
            float(item["voltage_kv"]),
            float(item["current_a"]),
            float(item["active_power_mw"]),
            float(item["reactive_power_mvar"]),
            float(item["power_factor"]),
            float(item["thd_pct"]),
            float(item["neutral_current_a"]),
            float(item["phase_imbalance_pct"]),
            float(item["ambient_temp_c"]),
            float(item["transformer_temp_c"]),
            float(item["health_score"]),
            float(item["fault_probability_pct"]) if item.get("fault_probability_pct") is not None else None,
            str(item["risk_tier"]) if item.get("risk_tier") is not None else None,
        )
        for item in snapshots
    ]
    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.executemany(_adapt_sql(sql, pg), rows)
    return len(rows)


def list_telemetry_snapshots(
    feeder_id: str | None = None,
    limit: int = 100,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Query stored telemetry snapshots ordered newest first."""
    init_db(database_url)
    if feeder_id:
        sql = "SELECT * FROM telemetry_snapshots WHERE feeder_id = ? ORDER BY id DESC LIMIT ?"
        params: tuple[Any, ...] = (feeder_id, int(limit))
    else:
        sql = "SELECT * FROM telemetry_snapshots ORDER BY id DESC LIMIT ?"
        params = (int(limit),)

    with get_connection(database_url) as (conn, pg):
        cur = conn.cursor()
        cur.execute(_adapt_sql(sql, pg), params)
        return _rows_to_dicts(cur, cur.fetchall(), pg)