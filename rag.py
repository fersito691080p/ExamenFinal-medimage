"""
rag.py — Pipeline RAG con FAISS para el Centro MedImage.

IE2: Combina fuentes de datos internas (FAQ del centro) y externas
     (normativas de salud, guias clinicas) para enriquecer las respuestas.
Usa Google Gemini Embeddings. El indice se construye una sola vez y se persiste en disco.
"""

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Documentos fuente — Combinacion de fuentes internas y externas (IE2)
# ---------------------------------------------------------------------------

# Fuente INTERNA: FAQ del Centro MedImage
FAQ_DOCS: list[Document] = [
    Document(
        page_content=(
            "El Centro MedImage atiende de lunes a viernes de 08:00 a 19:00 horas "
            "y sabados de 09:00 a 14:00 horas. No hay atencion los dias domingos ni feriados."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Para una resonancia magnetica no necesita preparacion especial en la mayoria de los casos. "
            "Si usa marcapasos, implantes metalicos o clips cerebrales, debe informarlo antes del examen."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Para un TAC con contraste intravenoso (IV) se requiere ayuno de 4 horas previo al examen "
            "y un examen de creatinina serica reciente (no mayor a 3 meses). "
            "Ademas debe contar con orden medica."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Para todo examen de imagenes se requiere orden medica vigente. "
            "Sin ella no se puede realizar el procedimiento."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "El Centro MedImage esta ubicado en Av. Colon 2383, Valparaiso. "
            "El tiempo de cada examen es de 60 minutos."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "La resonancia magnetica es un examen seguro que no usa radiacion ionizante. "
            "Utiliza campos magneticos y ondas de radio para obtener imagenes del interior del cuerpo."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "El TAC (tomografia axial computarizada) si utiliza radiacion ionizante (rayos X). "
            "Se usa para obtener imagenes de mayor detalle en menor tiempo."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Las citas se pueden cancelar hasta 24 horas antes del examen llamando al centro "
            "o mediante el sistema de agendamiento en linea."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Los resultados de los examenes estan disponibles en 24 a 48 horas habiles. "
            "Se pueden retirar en el centro o solicitar envio digital."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content="Se aceptan ordenes de Fonasa e Isapres. Consulte por los convenios vigentes directamente en recepcion.",
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Si es paciente con claustrofobia severa o ansiedad, informelo al momento de agendar. "
            "Se pueden coordinar alternativas o apoyo previo al examen."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Los ninos menores de 6 anos generalmente requieren sedacion para la resonancia magnetica. "
            "Esto debe ser coordinado previamente con el medico tratante."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "Los precios de los examenes varian segun el tipo y la cobertura del seguro. "
            "Consulte directamente en recepcion o llame al centro para obtener un presupuesto."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
    Document(
        page_content=(
            "El telefono de contacto del Centro MedImage es el (32) 2456 789. "
            "Tambien puede escribir al correo contacto@medimage.cl."
        ),
        metadata={"fuente": "FAQ_interna"},
    ),
]

# Fuente EXTERNA: Normativas de salud chilenas y guias clinicas
EXTERNAL_DOCS: list[Document] = [
    Document(
        page_content=(
            "Segun la Ley 20.584 (Derechos y Deberes de los Pacientes), "
            "toda persona tiene derecho a recibir informacion comprensible sobre "
            "su estado de salud, tratamiento propuesto, riesgos y alternativas. "
            "El consentimiento informado es obligatorio antes de cualquier procedimiento."
        ),
        metadata={"fuente": "normativa_salud_chile"},
    ),
    Document(
        page_content=(
            "La Ley 19.628 sobre Proteccion de la Vida Privada establece que los datos "
            "de salud son datos sensibles. Su tratamiento requiere consentimiento expreso "
            "del titular y solo pueden ser utilizados para los fines autorizados. "
            "El responsable del banco de datos debe adoptar medidas de seguridad adecuadas."
        ),
        metadata={"fuente": "normativa_salud_chile"},
    ),
    Document(
        page_content=(
            "Guia clinica de resonancia magnetica: Contraindicaciones absolutas incluyen "
            "marcapasos cardiacos no compatibles con RM, implantes cocleares, clips de "
            "aneurisma cerebral ferromagneticos y fragmentos metalicos intraoculares. "
            "Contraindicaciones relativas: protesis articulares, stents recientes (< 6 semanas), "
            "y embarazo en primer trimestre."
        ),
        metadata={"fuente": "guia_clinica_imagenologia"},
    ),
    Document(
        page_content=(
            "Guia clinica de TAC con contraste yodado: Factores de riesgo para nefropatia "
            "por contraste incluyen insuficiencia renal previa (TFG < 60 ml/min), diabetes, "
            "deshidratacion y uso de metformina. Se recomienda hidratacion previa y medicion "
            "de creatinina serica. En pacientes con alergia al yodo, se requiere premedicacion "
            "con corticoides 12 horas antes."
        ),
        metadata={"fuente": "guia_clinica_imagenologia"},
    ),
    Document(
        page_content=(
            "Protocolo de proteccion radiologica: El principio ALARA (As Low As Reasonably "
            "Achievable) debe aplicarse en todo examen con radiacion ionizante. "
            "La dosis efectiva de un TAC de torax es aproximadamente 7 mSv, mientras que "
            "una resonancia magnetica no utiliza radiacion ionizante."
        ),
        metadata={"fuente": "guia_clinica_imagenologia"},
    ),
    Document(
        page_content=(
            "Segun la normativa del Ministerio de Salud de Chile, todo centro de imagenes "
            "debe contar con un medico radiologo responsable, equipamiento con mantencion "
            "preventiva vigente, y sistema de registro y trazabilidad de examenes realizados. "
            "Los resultados deben entregarse en un plazo maximo de 48 horas habiles."
        ),
        metadata={"fuente": "normativa_salud_chile"},
    ),
]

ALL_DOCS = FAQ_DOCS + EXTERNAL_DOCS

INDEX_PATH = "faiss_index"
_retriever = None


def get_retriever():
    """Retorna el retriever FAISS (singleton). Construye el indice si no existe en disco."""
    global _retriever
    if _retriever is not None:
        return _retriever

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    if os.path.exists(INDEX_PATH):
        store = FAISS.load_local(
            INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
    else:
        print("[RAG] Construyendo indice FAISS por primera vez...")
        store = FAISS.from_documents(ALL_DOCS, embeddings)
        store.save_local(INDEX_PATH)
        print(f"[RAG] Indice guardado en '{INDEX_PATH}/'")

    _retriever = store.as_retriever(search_kwargs={"k": 3})
    return _retriever
