"""
main.py — Servidor FastAPI para el chatbot MedImage.

Expone:
  GET  /              -> sirve static/index.html (interfaz de chat)
  POST /chat          -> invoca el agente y retorna la respuesta
  GET  /health        -> verificacion de estado del servidor
  GET  /metrics       -> resumen de metricas de observabilidad
  GET  /metrics/export -> exporta metricas en JSON para dashboard
"""

import os
import time
import hashlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from logging_config import setup_logging

setup_logging()

logger = logging.getLogger("medimage.server")

METRICS_DB = "metrics.db"

if os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = os.getenv(
        "LANGCHAIN_PROJECT", "chatbot-resonancia-v2"
    )
    logger.info("LangSmith trazabilidad activada -> %s", os.environ["LANGCHAIN_PROJECT"])


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    from database import init_db
    from rag import get_retriever
    from agent import get_agent
    from observability import init_metrics_db, take_system_snapshot

    logger.info("Inicializando base de datos principal...")
    init_db()

    logger.info("Inicializando base de datos de metricas...")
    init_metrics_db()

    logger.info("Cargando indice FAISS...")
    get_retriever()

    logger.info("Inicializando agente LangGraph...")
    get_agent()

    take_system_snapshot()
    logger.info("Sistema listo en http://localhost:8000")
    yield


# ---------------------------------------------------------------------------
# App FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MedImage Chatbot API",
    description="Asistente virtual del Centro de Resonancia y Scanner MedImage",
    version="3.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------------------------
# Middleware de observabilidad (IE2: latencia por request)
# ---------------------------------------------------------------------------
@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = None
    error_msg = None

    try:
        response = await call_next(request)
        from security import get_security_headers
        for header, value in get_security_headers().items():
            response.headers[header] = value
        return response
    except Exception as e:
        error_msg = str(e)
        raise
    finally:
        latency_ms = (time.perf_counter() - start) * 1000
        status = response.status_code if response else 500

        from observability import record_request_metric

        try:
            record_request_metric(
                endpoint=request.url.path,
                method=request.method,
                status_code=status,
                latency_ms=latency_ms,
                error=error_msg,
            )
        except Exception:
            pass

        logger.info(
            "%s %s -> %d (%.1f ms)",
            request.method,
            request.url.path,
            status,
            latency_ms,
            extra={"endpoint": request.url.path, "status_code": status, "latency_ms": latency_ms},
        )


# ---------------------------------------------------------------------------
# Modelos de datos
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str


class ChatResponse(BaseModel):
    response: str
    session_id: str
    latency_ms: float = None


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    from observability import take_system_snapshot

    snapshot = take_system_snapshot()
    return {
        "status": "ok",
        "service": "MedImage Chatbot",
        "system": {
            "cpu_percent": snapshot["cpu_percent"],
            "memory_percent": snapshot["memory_percent"],
            "process_memory_mb": round(snapshot["process_memory_mb"], 1),
        },
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Recibe un mensaje del usuario y retorna la respuesta del agente,
    registrando metricas de latencia, precision y recursos."""
    from security import sanitize_input, check_rate_limit

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="El mensaje no puede estar vacio.")

    if not check_rate_limit(request.session_id):
        raise HTTPException(status_code=429, detail="Demasiadas solicitudes. Intente en un momento.")

    request.message = sanitize_input(request.message)

    from agent import get_agent_response
    from database import guardar_mensaje
    from observability import (
        record_agent_metric,
        record_consistency_check,
        record_precision_metric,
        measure_resources,
    )

    start = time.perf_counter()

    try:
        guardar_mensaje(request.session_id, "user", request.message)

        with measure_resources() as resources:
            response, tools_used = get_agent_response(request.message, request.session_id)

        latency_ms = (time.perf_counter() - start) * 1000

        guardar_mensaje(request.session_id, "assistant", response)

        record_agent_metric(
            session_id=request.session_id,
            user_message=request.message,
            response=response,
            latency_ms=latency_ms,
            success=True,
            cpu_before=resources.get("cpu_before"),
            cpu_after=resources.get("cpu_after"),
            memory_before=resources.get("memory_before"),
            memory_after=resources.get("memory_after"),
        )

        response_hash = hashlib.md5(response.encode()).hexdigest()
        record_consistency_check(
            session_id=request.session_id,
            query=request.message,
            response_hash=response_hash,
            response_length=len(response),
        )

        # IE9: Metrica de precision
        record_precision_metric(
            session_id=request.session_id,
            user_message=request.message,
            tools_used=tools_used,
            response_length=len(response),
            had_faq_hit="FAQ" in response or "faq" in response.lower(),
        )

        logger.info(
            "Chat procesado | session=%s | latencia=%.1fms | largo_respuesta=%d",
            request.session_id[:8],
            latency_ms,
            len(response),
            extra={"session_id": request.session_id, "latency_ms": latency_ms},
        )

        return ChatResponse(
            response=response,
            session_id=request.session_id,
            latency_ms=round(latency_ms, 2),
        )

    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000

        record_agent_metric(
            session_id=request.session_id,
            user_message=request.message,
            response=None,
            latency_ms=latency_ms,
            error=str(e),
            error_type=type(e).__name__,
            success=False,
        )

        logger.error(
            "Error en chat | session=%s | error=%s",
            request.session_id[:8],
            str(e),
            exc_info=True,
            extra={"session_id": request.session_id, "error_type": type(e).__name__},
        )

        raise HTTPException(status_code=500, detail=f"Error del agente: {str(e)}")


@app.get("/metrics")
async def metrics():
    """Retorna un resumen de las metricas de observabilidad."""
    from observability import get_metrics_summary

    return get_metrics_summary()


@app.get("/metrics/export")
async def metrics_export():
    """Exporta metricas detalladas en JSON para el dashboard Streamlit."""
    import sqlite3

    conn = sqlite3.connect(METRICS_DB)
    conn.row_factory = sqlite3.Row

    data = {}
    for table in ["request_metrics", "agent_metrics", "tool_metrics",
                   "consistency_metrics", "precision_metrics", "system_snapshots"]:
        try:
            rows = conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT 500").fetchall()
            data[table] = [dict(r) for r in rows]
        except Exception:
            data[table] = []

    conn.close()
    return JSONResponse(data)


# ---------------------------------------------------------------------------
# Entrada directa
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
