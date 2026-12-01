"""
tools.py — Las 7 herramientas @tool del agente MedImage.

IE5: Herramientas de consulta, escritura y razonamiento.
  - Consulta: consultar_horarios, consultar_cita, buscar_faq, verificar_feriados
  - Escritura: agendar_cita, cancelar_cita, generar_comprobante_cita
  - Razonamiento: el agente ReAct decide que herramientas usar y en que orden
IE4: buscar_faq_resonancia usa RAG (FAISS) con metadato `fuente` para trazabilidad.
"""

import sqlite3
import requests
import logging
from datetime import datetime, timedelta
from langchain_core.tools import tool

from database import get_conn
from rag import get_retriever

logger = logging.getLogger("medimage.tools")

# ---------------------------------------------------------------------------
# Datos del centro
# ---------------------------------------------------------------------------
HORARIO: dict[int, tuple[str, str]] = {
    0: ("08:00", "19:00"),  # Lunes
    1: ("08:00", "19:00"),  # Martes
    2: ("08:00", "19:00"),  # Miercoles
    3: ("08:00", "19:00"),  # Jueves
    4: ("08:00", "19:00"),  # Viernes
    5: ("09:00", "14:00"),  # Sabado
    # 6 = Domingo -> sin atencion
}


def _generar_slots(inicio: str, fin: str) -> list[str]:
    """Genera franjas horarias de 60 minutos entre inicio y fin."""
    h = datetime.strptime(inicio, "%H:%M")
    hfin = datetime.strptime(fin, "%H:%M")
    slots: list[str] = []
    while h + timedelta(hours=1) <= hfin:
        slots.append(h.strftime("%H:%M"))
        h += timedelta(hours=1)
    return slots


# ---------------------------------------------------------------------------
# Herramienta 1 — Horarios disponibles
# ---------------------------------------------------------------------------
@tool
def consultar_horarios_disponibles(fecha: str) -> str:
    """Consulta los horarios disponibles para agendar una cita en una fecha dada.

    Args:
        fecha: Fecha en formato YYYY-MM-DD (ej. '2026-11-15').

    Returns:
        Lista de horas libres o mensaje indicando que no hay atencion ese dia.
    """
    try:
        d = datetime.strptime(fecha, "%Y-%m-%d").date()
    except ValueError:
        return "Formato de fecha invalido. Use YYYY-MM-DD."

    if d.weekday() == 6:
        return f"El {fecha} es domingo. El centro no tiene atencion ese dia."

    if d.weekday() not in HORARIO:
        return f"No hay informacion de atencion para el {fecha}."

    inicio, fin = HORARIO[d.weekday()]
    todos_slots = _generar_slots(inicio, fin)

    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT hora FROM citas WHERE fecha = ?", (fecha,))
    ocupados = {row[0] for row in c.fetchall()}
    conn.close()

    libres = [s for s in todos_slots if s not in ocupados]

    if not libres:
        return f"No hay horarios disponibles el {fecha}. Todos los bloques estan ocupados."

    return f"Horarios disponibles el {fecha}: {', '.join(libres)} hrs."


# ---------------------------------------------------------------------------
# Herramienta 2 — Agendar cita
# ---------------------------------------------------------------------------
@tool
def agendar_cita(nombre: str, rut: str, fecha: str, hora: str, tipo_examen: str) -> str:
    """Agenda una cita medica para un paciente en el Centro MedImage.

    Args:
        nombre: Nombre completo del paciente.
        rut: RUT del paciente (ej. '12.345.678-9').
        fecha: Fecha de la cita en formato YYYY-MM-DD.
        hora: Hora de inicio del examen en formato HH:MM (ej. '10:00').
        tipo_examen: Tipo de examen ('resonancia' o 'TAC').

    Returns:
        Confirmacion del agendamiento o mensaje de error si el horario ya esta ocupado.
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT id FROM citas WHERE fecha = ? AND hora = ?", (fecha, hora))
    if c.fetchone():
        conn.close()
        return (
            f"El horario {hora} del {fecha} ya esta ocupado. "
            "Consulte otros horarios disponibles con la herramienta correspondiente."
        )

    c.execute(
        "INSERT INTO citas (nombre, rut, fecha, hora, tipo_examen) VALUES (?, ?, ?, ?, ?)",
        (nombre, rut, fecha, hora, tipo_examen),
    )
    conn.commit()
    conn.close()
    return (
        f"Cita agendada exitosamente.\n"
        f"  Paciente : {nombre} (RUT {rut})\n"
        f"  Examen   : {tipo_examen}\n"
        f"  Fecha    : {fecha} a las {hora} hrs.\n"
        f"  Duracion : 60 minutos\n\n"
        f"Recuerde traer su orden medica vigente."
    )


# ---------------------------------------------------------------------------
# Herramienta 3 — Cancelar cita
# ---------------------------------------------------------------------------
@tool
def cancelar_cita(rut: str, fecha: str) -> str:
    """Cancela una cita existente dado el RUT del paciente y la fecha de la cita.

    Args:
        rut: RUT del paciente.
        fecha: Fecha de la cita a cancelar en formato YYYY-MM-DD.

    Returns:
        Confirmacion de cancelacion o mensaje si no se encontro ninguna cita.
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute("DELETE FROM citas WHERE rut = ? AND fecha = ?", (rut, fecha))
    eliminadas = c.rowcount
    conn.commit()
    conn.close()

    if eliminadas == 0:
        return f"No se encontro ninguna cita para RUT {rut} el {fecha}."
    return f"Cita cancelada correctamente para RUT {rut} el {fecha}."


# ---------------------------------------------------------------------------
# Herramienta 4 — Consultar cita
# ---------------------------------------------------------------------------
@tool
def consultar_cita(rut: str) -> str:
    """Consulta todas las citas registradas de un paciente dado su RUT.

    Args:
        rut: RUT del paciente (ej. '12.345.678-9').

    Returns:
        Lista de citas activas para ese RUT o mensaje si no hay registros.
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT fecha, hora, tipo_examen FROM citas WHERE rut = ? ORDER BY fecha, hora",
        (rut,),
    )
    citas = c.fetchall()
    conn.close()

    if not citas:
        return f"No hay citas registradas para el RUT {rut}."

    lineas = [f"Citas registradas para RUT {rut}:"]
    for fecha, hora, tipo in citas:
        lineas.append(f"  - {fecha} a las {hora} hrs — {tipo}")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Herramienta 5 — FAQ RAG (IE4)
# ---------------------------------------------------------------------------
@tool
def buscar_faq_resonancia(consulta: str) -> str:
    """Busca informacion relevante en el FAQ interno del Centro MedImage.

    Cubre preparacion de examenes, requisitos, politicas, horarios y servicios.
    Usa busqueda semantica sobre el vector store FAISS interno.

    Args:
        consulta: Pregunta o tema a buscar (texto libre en espanol).

    Returns:
        Fragmentos del FAQ mas relevantes con su fuente citada.
    """
    retriever = get_retriever()
    docs = retriever.invoke(consulta)

    if not docs:
        return "No se encontro informacion relevante en el FAQ interno."

    partes: list[str] = []
    for doc in docs:
        fuente = doc.metadata.get("fuente", "desconocida")
        partes.append(f"[{fuente}] {doc.page_content}")

    return "\n\n".join(partes)


# ---------------------------------------------------------------------------
# Herramienta 6 — Verificar feriados de Chile (IE4 API externa)
# ---------------------------------------------------------------------------
@tool
def verificar_feriados_chile(fecha: str) -> str:
    """Verifica si una fecha es feriado nacional en Chile consultando la API Nager.Date.

    Args:
        fecha: Fecha en formato YYYY-MM-DD.

    Returns:
        Indica si es feriado (con su nombre) o si hay atencion normal ese dia.
    """
    try:
        d = datetime.strptime(fecha, "%Y-%m-%d")
    except ValueError:
        return "Formato de fecha invalido. Use YYYY-MM-DD."

    year = d.year
    try:
        resp = requests.get(
            f"https://date.nager.at/api/v3/PublicHolidays/{year}/CL",
            timeout=6,
        )
        resp.raise_for_status()
        feriados = resp.json()

        for f in feriados:
            if f.get("date") == fecha and f.get("global", True):
                nombre = f.get("localName", "feriado nacional")
                return (
                    f"El {fecha} es feriado nacional ({nombre}). "
                    "El Centro MedImage no tiene atencion ese dia. "
                    "[fuente: Nager.Date API]"
                )

        return (
            f"El {fecha} no es feriado en Chile. "
            "Hay atencion normal segun el horario del centro. "
            "[fuente: Nager.Date API]"
        )

    except requests.RequestException:
        return (
            "No se pudo verificar feriados (API no disponible en este momento). "
            "Proceda con precaucion y confirme el feriado directamente."
        )


# ---------------------------------------------------------------------------
# Herramienta 7 — Generar comprobante de cita (IE5: herramienta de escritura)
# ---------------------------------------------------------------------------
@tool
def generar_comprobante_cita(rut: str) -> str:
    """Genera un comprobante en texto con el resumen de las citas activas de un paciente.

    Esta herramienta de escritura crea un documento estructurado que el paciente
    puede guardar como referencia. Incluye datos de la cita, instrucciones de
    preparacion y politicas de cancelacion.

    Args:
        rut: RUT del paciente (ej. '12.345.678-9').

    Returns:
        Comprobante formateado con todas las citas activas y sus instrucciones.
    """
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT nombre, fecha, hora, tipo_examen FROM citas WHERE rut = ? ORDER BY fecha, hora",
        (rut,),
    )
    citas = c.fetchall()
    conn.close()

    if not citas:
        return f"No se encontraron citas activas para el RUT {rut}. No se puede generar comprobante."

    nombre = citas[0][0]
    lineas = [
        "=" * 50,
        "   COMPROBANTE DE CITA — CENTRO MEDIMAGE",
        "   Av. Colon 2383, Valparaiso | (32) 2456 789",
        "=" * 50,
        f"  Paciente: {nombre}",
        f"  RUT: {rut}",
        f"  Fecha de emision: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "-" * 50,
    ]

    for i, (_, fecha, hora, tipo) in enumerate(citas, 1):
        lineas.append(f"\n  CITA #{i}")
        lineas.append(f"  Examen  : {tipo.upper()}")
        lineas.append(f"  Fecha   : {fecha}")
        lineas.append(f"  Hora    : {hora} hrs (duracion: 60 min)")

        if "tac" in tipo.lower() and "contraste" in tipo.lower():
            lineas.append("  PREPARACION:")
            lineas.append("    - Ayuno de 4 horas previo al examen")
            lineas.append("    - Traer creatinina serica reciente (< 3 meses)")
            lineas.append("    - Traer orden medica vigente")
        elif "resonancia" in tipo.lower():
            lineas.append("  PREPARACION:")
            lineas.append("    - Informar sobre implantes metalicos o marcapasos")
            lineas.append("    - Traer orden medica vigente")
        else:
            lineas.append("  PREPARACION:")
            lineas.append("    - Traer orden medica vigente")

    lineas.extend([
        "\n" + "-" * 50,
        "  POLITICAS:",
        "  - Cancelacion gratuita hasta 24h antes del examen",
        "  - Presentarse 15 minutos antes de la hora agendada",
        "  - Resultados disponibles en 24-48 horas habiles",
        "=" * 50,
    ])

    logger.info("Comprobante generado | rut=%s | citas=%d", rut[:4] + "***", len(citas))
    return "\n".join(lineas)
