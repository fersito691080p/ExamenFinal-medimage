"""
rag.py — Indice FAISS con el FAQ interno del Centro MedImage.
Usa Google Gemini Embeddings. El indice se construye una sola vez y se persiste en disco.
"""

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# FAQ interno — documentos fuente
# ---------------------------------------------------------------------------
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
        store = FAISS.from_documents(FAQ_DOCS, embeddings)
        store.save_local(INDEX_PATH)
        print(f"[RAG] Indice guardado en '{INDEX_PATH}/'")

    _retriever = store.as_retriever(search_kwargs={"k": 3})
    return _retriever
