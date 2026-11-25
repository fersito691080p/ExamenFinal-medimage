"""
agent.py — Agente LangGraph del chatbot MedImage.

IE2: create_react_agent de langgraph.prebuilt (ciclo ReAct automatico).
IE3: MemorySaver como checkpointer (memoria corto plazo por thread_id).
IE3: Logging estructurado de cada invocacion y uso de herramientas.
"""

import os
import time
import logging
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, ToolMessage

from tools import (
    consultar_horarios_disponibles,
    agendar_cita,
    cancelar_cita,
    consultar_cita,
    buscar_faq_resonancia,
    verificar_feriados_chile,
)

logger = logging.getLogger("medimage.agent")

# ---------------------------------------------------------------------------
# System prompt del agente
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Eres el asistente virtual del Centro de Resonancia y Scanner MedImage, \
ubicado en Av. Colon 2383, Valparaiso, Chile.

Tu funcion es ayudar a los pacientes a:
- Consultar horarios disponibles para examenes de imagenes
- Agendar, consultar o cancelar citas
- Responder preguntas sobre preparacion de examenes (resonancia magnetica y TAC)
- Informar sobre politicas del centro, requisitos y servicios

REGLAS IMPORTANTES:
- Horario de atencion: Lunes a Viernes 08:00-19:00 / Sabados 09:00-14:00
- Sin atencion domingos ni feriados nacionales
- SIEMPRE verifica si la fecha es feriado antes de consultar horarios disponibles
- Para TAC con contraste IV: informa sobre ayuno de 4 horas y creatinina serica reciente
- Toda cita requiere orden medica vigente
- Cada examen ocupa un bloque de 60 minutos

SEGURIDAD Y ETICA (IE8):
- NUNCA solicites ni almacenes datos sensibles como contrasenas o datos financieros
- Protege la privacidad del paciente: no divulgues datos de un paciente a otro
- Si el usuario menciona sintomas o dudas medicas, recomienda consultar con su medico tratante
- No proporciones diagnosticos ni recomendaciones medicas
- Cumple con la Ley 19.628 de proteccion de datos personales de Chile

Responde siempre en espanol, de forma amable y profesional. \
Usa las herramientas disponibles para responder con informacion actualizada y precisa."""

# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------
_checkpointer = MemorySaver()
_agent = None


def _build_agent():
    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-6-luna"),
        temperature=0,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )

    herramientas = [
        consultar_horarios_disponibles,
        agendar_cita,
        cancelar_cita,
        consultar_cita,
        buscar_faq_resonancia,
        verificar_feriados_chile,
    ]

    logger.info(
        "Agente construido con %d herramientas: %s",
        len(herramientas),
        [h.name for h in herramientas],
    )

    return create_react_agent(
        model=llm,
        tools=herramientas,
        prompt=SYSTEM_PROMPT,
        checkpointer=_checkpointer,
    )


def get_agent():
    global _agent
    if _agent is None:
        _agent = _build_agent()
    return _agent


def get_agent_response(message: str, session_id: str) -> str:
    """Invoca el agente con metricas de observabilidad.

    Registra:
    - Latencia total de la invocacion
    - Herramientas utilizadas en el ciclo ReAct
    - Errores con clasificacion por tipo
    """
    from observability import record_tool_metric

    agent = get_agent()
    config = {"configurable": {"thread_id": session_id}}

    logger.info(
        "Invocando agente | session=%s | mensaje='%s'",
        session_id[:8],
        message[:80],
        extra={"session_id": session_id},
    )

    start = time.perf_counter()

    result = agent.invoke(
        {"messages": [HumanMessage(content=message)]},
        config=config,
    )

    total_ms = (time.perf_counter() - start) * 1000

    tools_used = []
    for msg in result["messages"]:
        if isinstance(msg, ToolMessage):
            tools_used.append(msg.name)
            record_tool_metric(
                tool_name=msg.name,
                latency_ms=total_ms / max(len(tools_used), 1),
                session_id=session_id,
                success=msg.status != "error" if hasattr(msg, "status") else True,
                output_length=len(msg.content) if msg.content else 0,
            )

    if tools_used:
        logger.info(
            "Herramientas usadas: %s | latencia_total=%.1fms",
            tools_used,
            total_ms,
            extra={"session_id": session_id, "latency_ms": total_ms},
        )

    response = result["messages"][-1].content

    logger.info(
        "Respuesta generada | session=%s | latencia=%.1fms | tools=%d | largo=%d",
        session_id[:8],
        total_ms,
        len(tools_used),
        len(response),
        extra={"session_id": session_id, "latency_ms": total_ms},
    )

    return response
