"""
logging_config.py — Configuracion de logging estructurado para MedImage.

IE3: Logs estructurados en formato JSON para trazabilidad y analisis.
     Registra eventos del agente, herramientas, errores y sistema.
"""

import logging
import json
import sys
import os
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Formateador que produce logs en JSON estructurado."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if hasattr(record, "session_id"):
            log_entry["session_id"] = record.session_id
        if hasattr(record, "latency_ms"):
            log_entry["latency_ms"] = record.latency_ms
        if hasattr(record, "tool_name"):
            log_entry["tool_name"] = record.tool_name
        if hasattr(record, "endpoint"):
            log_entry["endpoint"] = record.endpoint
        if hasattr(record, "status_code"):
            log_entry["status_code"] = record.status_code
        if hasattr(record, "error_type"):
            log_entry["error_type"] = record.error_type
        if hasattr(record, "extra_data"):
            log_entry["data"] = record.extra_data

        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
            }

        return json.dumps(log_entry, ensure_ascii=False)


def setup_logging(log_file: str = "medimage.log", level: str = "INFO") -> None:
    """Configura logging con salida a consola (legible) y archivo (JSON)."""

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Limpiar handlers existentes
    root_logger.handlers.clear()

    # Handler consola — formato legible
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)-25s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)
    root_logger.addHandler(console_handler)

    # Handler archivo — formato JSON estructurado
    os.makedirs("logs", exist_ok=True)
    file_handler = logging.FileHandler(
        os.path.join("logs", log_file), encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFormatter())
    root_logger.addHandler(file_handler)

    # Logger especifico para metricas (archivo separado)
    metrics_logger = logging.getLogger("medimage.metrics")
    metrics_handler = logging.FileHandler(
        os.path.join("logs", "metrics.log"), encoding="utf-8"
    )
    metrics_handler.setFormatter(JSONFormatter())
    metrics_logger.addHandler(metrics_handler)

    logging.getLogger("medimage").info("Sistema de logging inicializado")
