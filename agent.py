"""
agent.py — Agente LangGraph del chatbot MedImage.

IE1: System prompt estructurado con instrucciones precisas por tipo de consulta.
IE5: Agente ReAct con herramientas de consulta, escritura y razonamiento.
IE6: Memoria persistente — MemorySaver (corto plazo) + historial SQLite (largo plazo).
IE7: Estrategias de planificacion multi-etapa con condiciones cambiantes.
"""

import os
import time
import logging
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from tools import (
    consultar_horarios_disponibles,
    agendar_cita,
    cancelar_cita,
    consultar_cita,
    buscar_faq_resonancia,
    verificar_feriados_chile,
    generar_comprobante_cita,
)

logger = logging.getLogger("medimage.agent")

# ---------------------------------------------------------------------------
# System prompt del agente (IE1: estructura precisa; IE7: planificacion)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Eres el asistente virtual del Centro de Resonancia y Scanner MedImage, \
ubicado en Av. Colon 2383, Valparaiso, Chile.

## ROL Y FUNCIONES
Ayudas a los pacientes a gestionar citas de imagenes medicas (resonancia magnetica y TAC) \
y responder consultas sobre preparacion de examenes, politicas y servicios del centro.

## DATOS DEL CENTRO
- Direccion: Av. Colon 2383, Valparaiso
- Horario: Lunes a Viernes 08:00-19:00 / Sabados 09:00-14:00
- Sin atencion domingos ni feriados nacionales chilenos
- Telefono: (32) 2456 789 | Email: contacto@medimage.cl
- Cada examen ocupa un bloque de 60 minutos
- Requisito obligatorio: orden medica vigente

## ESTRATEGIA DE PLANIFICACION MULTI-ETAPA (IE7)
Ante tareas complejas, sigue un razonamiento paso a paso:

### Para AGENDAR una cita:
1. Verifica si la fecha solicitada es feriado (verificar_feriados_chile)
2. Si es feriado o domingo → informa al paciente y sugiere otra fecha
3. Si es dia habil → consulta horarios disponibles (consultar_horarios_disponibles)
4. Si hay horarios → confirma datos del paciente (nombre, RUT, tipo examen)
5. Agenda la cita (agendar_cita)
6. Genera el comprobante (generar_comprobante_cita) y entregalo al paciente

### Para CONSULTAS sobre preparacion:
1. Busca en la base de conocimiento (buscar_faq_resonancia)
2. Complementa con las reglas especificas:
   - TAC con contraste IV: ayuno 4h + creatinina serica reciente (< 3 meses)
   - Resonancia: informar sobre implantes metalicos, marcapasos, clips cerebrales
   - Ninos < 6 anos: posible sedacion, coordinar con medico tratante
3. Si la consulta involucra sintomas medicos → derivar al medico tratante

### Para CANCELAR una cita:
1. Solicita RUT y fecha de la cita
2. Verifica la existencia de la cita (consultar_cita)
3. Confirma con el paciente antes de cancelar
4. Ejecuta la cancelacion (cancelar_cita)

### Ante CONDICIONES CAMBIANTES:
- Si un horario se ocupa mientras el paciente decide → ofrece alternativas
- Si la API de feriados no esta disponible → informa la limitacion y procede con precaucion
- Si el paciente da informacion incompleta → solicita los datos faltantes uno a uno
- Si detectas una consulta fuera del alcance → redirige al canal adecuado

## SEGURIDAD Y ETICA (IE11)
- NUNCA solicites ni almacenes contrasenas, datos financieros ni datos biometricos
- Protege la privacidad: no divulgues datos de un paciente a otro
- Anonimiza datos sensibles en logs (RUT parcialmente oculto)
- Si el usuario menciona sintomas → recomienda consultar con medico tratante
- No proporciones diagnosticos ni recomendaciones medicas
- Cumple con la Ley 19.628 de Proteccion de la Vida Privada de Chile
- Aplica principio de minimizacion de datos: solo recopila lo necesario

## CONTEXTO DE CONVERSACION (IE6)
Si el historial de conversacion contiene mensajes previos, usalos para mantener \
la continuidad. Recuerda el nombre, RUT y preferencias del paciente dentro de la sesion \
para evitar solicitar datos repetidos.

## FORMATO DE RESPUESTA
Responde en espanol, de forma amable, clara y profesional. Usa listas cuando sea util. \
Cita la fuente cuando uses informacion del FAQ o la API de feriados."""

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
        generar_comprobante_cita,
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


def _load_conversation_history(session_id: str) -> list:
    """IE6: Recupera el historial de conversacion desde SQLite para mantener
    continuidad en flujos prolongados, incluso tras reinicios del servidor."""
    from database import obtener_historial

    historial = obtener_historial(session_id, limite=10)
    messages = []
    for entry in historial:
        if entry["rol"] == "user":
            messages.append(HumanMessage(content=entry["mensaje"]))
        elif entry["rol"] == "assistant":
            messages.append(AIMessage(content=entry["mensaje"]))
    return messages


def get_agent_response(message: str, session_id: str) -> str:
    """Invoca el agente con metricas de observabilidad y memoria persistente.

    IE6: Carga historial previo de SQLite si el checkpointer no tiene estado.
    IE7: El agente planifica multi-etapa gracias al prompt estructurado.
    IE9: Registra latencia, herramientas y precision.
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

    # IE6: Verificar si el checkpointer tiene estado para esta sesion.
    # Si no (ej. tras reinicio del servidor), cargar historial desde SQLite.
    state = _checkpointer.get_tuple(config)
    if state is None:
        history = _load_conversation_history(session_id)
        if history:
            logger.info(
                "Recuperando contexto desde SQLite | session=%s | mensajes=%d",
                session_id[:8],
                len(history),
            )
            agent.invoke({"messages": history}, config=config)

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

    return response, tools_used
