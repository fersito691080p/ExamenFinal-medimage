"""
observability.py — Modulo de observabilidad del chatbot MedImage.

IE1: Metricas de precision, consistencia y frecuencia de errores.
IE2: Metricas de latencia y uso de recursos (CPU, memoria).
IE3: Registro estructurado de eventos para trazabilidad.

Almacena todas las metricas en SQLite para persistencia y consulta
desde el dashboard Streamlit.
"""

import time
import sqlite3
import psutil
import os
import json
import logging
from datetime import datetime
from functools import wraps
from typing import Any
from contextlib import contextmanager

logger = logging.getLogger("medimage.observability")

METRICS_DB = "metrics.db"


def _get_metrics_conn() -> sqlite3.Connection:
    return sqlite3.connect(METRICS_DB)


def init_metrics_db() -> None:
    conn = _get_metrics_conn()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS request_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            session_id      TEXT,
            endpoint        TEXT NOT NULL,
            method          TEXT NOT NULL,
            status_code     INTEGER,
            latency_ms      REAL NOT NULL,
            cpu_percent     REAL,
            memory_mb       REAL,
            error           TEXT,
            user_message    TEXT,
            response_length INTEGER
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS agent_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            session_id      TEXT,
            user_message    TEXT,
            response        TEXT,
            latency_ms      REAL NOT NULL,
            tools_used      TEXT,
            tool_count      INTEGER DEFAULT 0,
            error           TEXT,
            error_type      TEXT,
            success         INTEGER DEFAULT 1,
            response_length INTEGER,
            cpu_before      REAL,
            cpu_after       REAL,
            memory_before   REAL,
            memory_after    REAL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS tool_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            session_id      TEXT,
            tool_name       TEXT NOT NULL,
            latency_ms      REAL NOT NULL,
            success         INTEGER DEFAULT 1,
            error           TEXT,
            input_summary   TEXT,
            output_length   INTEGER
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS consistency_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            session_id      TEXT,
            query           TEXT NOT NULL,
            response_hash   TEXT NOT NULL,
            response_length INTEGER,
            is_consistent   INTEGER
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS precision_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            session_id      TEXT,
            user_message    TEXT,
            expected_tools  TEXT,
            actual_tools    TEXT,
            precision_score REAL,
            had_faq_hit     INTEGER,
            response_length INTEGER
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS system_snapshots (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            cpu_percent     REAL,
            memory_total_mb REAL,
            memory_used_mb  REAL,
            memory_percent  REAL,
            disk_used_mb    REAL,
            active_threads  INTEGER,
            process_cpu     REAL,
            process_memory_mb REAL
        )
    """)

    conn.commit()
    conn.close()
    logger.info("Base de datos de metricas inicializada")


def record_request_metric(
    endpoint: str,
    method: str,
    status_code: int,
    latency_ms: float,
    session_id: str = None,
    error: str = None,
    user_message: str = None,
    response_length: int = None,
) -> None:
    process = psutil.Process(os.getpid())
    conn = _get_metrics_conn()
    conn.execute(
        """INSERT INTO request_metrics
           (timestamp, session_id, endpoint, method, status_code,
            latency_ms, cpu_percent, memory_mb, error,
            user_message, response_length)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().isoformat(),
            session_id,
            endpoint,
            method,
            status_code,
            latency_ms,
            psutil.cpu_percent(interval=None),
            process.memory_info().rss / (1024 * 1024),
            error,
            user_message,
            response_length,
        ),
    )
    conn.commit()
    conn.close()


def record_agent_metric(
    session_id: str,
    user_message: str,
    response: str,
    latency_ms: float,
    tools_used: list[str] = None,
    error: str = None,
    error_type: str = None,
    success: bool = True,
    cpu_before: float = None,
    cpu_after: float = None,
    memory_before: float = None,
    memory_after: float = None,
) -> None:
    conn = _get_metrics_conn()
    conn.execute(
        """INSERT INTO agent_metrics
           (timestamp, session_id, user_message, response, latency_ms,
            tools_used, tool_count, error, error_type, success,
            response_length, cpu_before, cpu_after, memory_before, memory_after)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().isoformat(),
            session_id,
            user_message,
            response,
            latency_ms,
            json.dumps(tools_used or []),
            len(tools_used or []),
            error,
            error_type,
            1 if success else 0,
            len(response) if response else 0,
            cpu_before,
            cpu_after,
            memory_before,
            memory_after,
        ),
    )
    conn.commit()
    conn.close()


def record_tool_metric(
    tool_name: str,
    latency_ms: float,
    session_id: str = None,
    success: bool = True,
    error: str = None,
    input_summary: str = None,
    output_length: int = None,
) -> None:
    conn = _get_metrics_conn()
    conn.execute(
        """INSERT INTO tool_metrics
           (timestamp, session_id, tool_name, latency_ms, success,
            error, input_summary, output_length)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().isoformat(),
            session_id,
            tool_name,
            latency_ms,
            1 if success else 0,
            error,
            input_summary,
            output_length,
        ),
    )
    conn.commit()
    conn.close()


def record_consistency_check(
    session_id: str,
    query: str,
    response_hash: str,
    response_length: int,
    is_consistent: bool = None,
) -> None:
    conn = _get_metrics_conn()
    conn.execute(
        """INSERT INTO consistency_metrics
           (timestamp, session_id, query, response_hash, response_length, is_consistent)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().isoformat(),
            session_id,
            query,
            response_hash,
            response_length,
            1 if is_consistent else (0 if is_consistent is not None else None),
        ),
    )
    conn.commit()
    conn.close()


def take_system_snapshot() -> dict:
    process = psutil.Process(os.getpid())
    mem = psutil.virtual_memory()
    snapshot = {
        "timestamp": datetime.now().isoformat(),
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_total_mb": mem.total / (1024 * 1024),
        "memory_used_mb": mem.used / (1024 * 1024),
        "memory_percent": mem.percent,
        "disk_used_mb": psutil.disk_usage(".").used / (1024 * 1024),
        "active_threads": len(psutil.Process(os.getpid()).threads()),
        "process_cpu": process.cpu_percent(interval=None),
        "process_memory_mb": process.memory_info().rss / (1024 * 1024),
    }

    conn = _get_metrics_conn()
    conn.execute(
        """INSERT INTO system_snapshots
           (timestamp, cpu_percent, memory_total_mb, memory_used_mb,
            memory_percent, disk_used_mb, active_threads,
            process_cpu, process_memory_mb)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            snapshot["timestamp"],
            snapshot["cpu_percent"],
            snapshot["memory_total_mb"],
            snapshot["memory_used_mb"],
            snapshot["memory_percent"],
            snapshot["disk_used_mb"],
            snapshot["active_threads"],
            snapshot["process_cpu"],
            snapshot["process_memory_mb"],
        ),
    )
    conn.commit()
    conn.close()

    return snapshot


@contextmanager
def measure_resources():
    process = psutil.Process(os.getpid())
    cpu_before = process.cpu_percent(interval=None)
    mem_before = process.memory_info().rss / (1024 * 1024)
    start = time.perf_counter()

    result = {"cpu_before": cpu_before, "memory_before": mem_before}
    yield result

    elapsed = (time.perf_counter() - start) * 1000
    result["cpu_after"] = process.cpu_percent(interval=None)
    result["memory_after"] = process.memory_info().rss / (1024 * 1024)
    result["latency_ms"] = elapsed


def record_precision_metric(
    session_id: str,
    user_message: str,
    tools_used: list[str],
    response_length: int,
    had_faq_hit: bool = False,
) -> None:
    """IE9: Registra una metrica de precision basada en si el agente uso
    herramientas relevantes para el tipo de consulta del usuario."""
    conn = _get_metrics_conn()

    # Heuristica de precision: evalua si las herramientas usadas son coherentes
    msg_lower = user_message.lower()
    expected_tools = set()

    if any(w in msg_lower for w in ["horario", "disponible", "hora", "agenda"]):
        expected_tools.add("consultar_horarios_disponibles")
    if any(w in msg_lower for w in ["agendar", "reservar", "pedir cita", "quiero una cita"]):
        expected_tools.add("agendar_cita")
    if any(w in msg_lower for w in ["cancelar", "anular"]):
        expected_tools.add("cancelar_cita")
    if any(w in msg_lower for w in ["mi cita", "mis citas", "tengo cita", "consultar cita"]):
        expected_tools.add("consultar_cita")
    if any(w in msg_lower for w in ["preparacion", "requisito", "contraste", "resonancia", "tac", "examen"]):
        expected_tools.add("buscar_faq_resonancia")
    if any(w in msg_lower for w in ["feriado", "festivo"]):
        expected_tools.add("verificar_feriados_chile")
    if any(w in msg_lower for w in ["comprobante", "resumen", "boleta"]):
        expected_tools.add("generar_comprobante_cita")

    tools_set = set(tools_used)
    if expected_tools:
        overlap = len(expected_tools & tools_set)
        precision_score = overlap / len(expected_tools)
    else:
        precision_score = 1.0 if response_length > 20 else 0.5

    conn.execute(
        """INSERT INTO precision_metrics
           (timestamp, session_id, user_message, expected_tools, actual_tools,
            precision_score, had_faq_hit, response_length)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now().isoformat(),
            session_id,
            user_message,
            json.dumps(list(expected_tools)),
            json.dumps(tools_used),
            precision_score,
            1 if had_faq_hit else 0,
            response_length,
        ),
    )
    conn.commit()
    conn.close()


def get_metrics_summary() -> dict:
    conn = _get_metrics_conn()
    c = conn.cursor()

    c.execute("SELECT COUNT(*), AVG(latency_ms), MAX(latency_ms), MIN(latency_ms) FROM agent_metrics")
    row = c.fetchone()
    agent_stats = {
        "total_requests": row[0],
        "avg_latency_ms": round(row[1] or 0, 2),
        "max_latency_ms": round(row[2] or 0, 2),
        "min_latency_ms": round(row[3] or 0, 2),
    }

    c.execute("SELECT COUNT(*) FROM agent_metrics WHERE success = 0")
    agent_stats["error_count"] = c.fetchone()[0]
    agent_stats["error_rate"] = (
        round(agent_stats["error_count"] / max(agent_stats["total_requests"], 1) * 100, 2)
    )

    c.execute("SELECT COUNT(*), AVG(latency_ms) FROM tool_metrics")
    row = c.fetchone()
    tool_stats = {
        "total_calls": row[0],
        "avg_latency_ms": round(row[1] or 0, 2),
    }

    c.execute("SELECT tool_name, COUNT(*), AVG(latency_ms) FROM tool_metrics GROUP BY tool_name")
    tool_stats["by_tool"] = {
        name: {"count": cnt, "avg_latency_ms": round(avg, 2)}
        for name, cnt, avg in c.fetchall()
    }

    # IE9: Metricas de precision
    try:
        c.execute("SELECT COUNT(*), AVG(precision_score) FROM precision_metrics")
        row = c.fetchone()
        precision_stats = {
            "total_evaluated": row[0],
            "avg_precision": round(row[1] or 0, 3),
        }
    except Exception:
        precision_stats = {"total_evaluated": 0, "avg_precision": 0}

    conn.close()

    return {"agent": agent_stats, "tools": tool_stats, "precision": precision_stats}
