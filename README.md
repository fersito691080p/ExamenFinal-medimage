# Centro MedImage - Chatbot con Observabilidad

Asistente virtual del Centro de Resonancia y Scanner MedImage, con sistema completo de observabilidad, trazabilidad y dashboard de monitoreo. Proyecto de Evaluacion Parcial N3, ISY1010 - Ingenieria de Soluciones con IA, Duoc UC.

## Arquitectura

- **Backend**: FastAPI con middleware de observabilidad
- **Agente IA**: LangGraph ReAct con 6 herramientas (`tools.py`)
- **Modelo LLM**: GPT-6 Luna via OpenRouter (compatible con OpenAI SDK)
- **RAG**: FAISS + Google Gemini Embeddings sobre FAQ interno (`rag.py`)
- **Base de datos**: SQLite (citas, historial de conversacion, metricas)
- **Dashboard**: Streamlit + Plotly (`dashboard.py`)
- **Trazabilidad**: LangSmith + logging estructurado JSON
- **Seguridad**: Rate limiting, sanitizacion, anonimizacion de RUT, Ley 19.628

## Estructura del Proyecto

```
Chatbot/
  main.py                 # Servidor FastAPI (punto de entrada)
  agent.py                # Agente LangGraph ReAct con logging
  tools.py                # 6 herramientas @tool del agente
  rag.py                  # Indice FAISS con FAQ del centro
  database.py             # SQLite: citas + historial de conversacion
  observability.py        # Metricas de observabilidad (IE1, IE2)
  logging_config.py       # Logging estructurado JSON (IE3)
  security.py             # Protocolos de seguridad y privacidad (IE8)
  dashboard.py            # Dashboard Streamlit + Plotly (IE4)
  chat.html               # Interfaz web del chatbot
  .env                    # Variables de entorno (API keys)
  requirements.txt        # Dependencias Python
  generar_informe.py      # Generador del informe EP3 en Word
  MedImage_Chatbot_Colab.ipynb  # Notebook para Google Colab
```

## Requisitos

- Python 3.10 - 3.13
- Claves API:
  - `OPENROUTER_API_KEY` - acceso al modelo LLM
  - `GEMINI_API_KEY` - embeddings para RAG
  - `LANGSMITH_API_KEY` (opcional) - trazabilidad externa

## Instalacion

Abrir una terminal (cmd o PowerShell) y ejecutar:

```powershell
cd C:\Users\ferto\Documents\Chatbot
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Configurar las API keys en el archivo `.env`:

```
OPENROUTER_API_KEY=tu-clave-aqui
OPENROUTER_MODEL=openai/gpt-6-luna
GEMINI_API_KEY=tu-clave-aqui
LANGSMITH_API_KEY=tu-clave-aqui
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=chatbot-resonancia-v2
```

## Como Ejecutar

### 1. Iniciar el Chatbot (servidor principal)

```powershell
cd C:\Users\ferto\Documents\Chatbot
.\venv\Scripts\activate
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Abrir en el navegador: **http://localhost:8000**

### 2. Iniciar el Dashboard de Observabilidad

Abrir una **segunda terminal** y ejecutar:

```powershell
cd C:\Users\ferto\Documents\Chatbot
.\venv\Scripts\activate
echo "" | python -m streamlit run dashboard.py
```

> El `echo ""` es necesario la primera vez para saltar la pantalla de bienvenida de Streamlit.

Abrir en el navegador: **http://localhost:8501**

### 3. Ejecutar en Google Colab

1. Subir `MedImage_Chatbot_Colab.ipynb` a Google Colab
2. Configurar los secretos en Colab (panel izquierdo > llave):
   - `OPENROUTER_API_KEY`
   - `GEMINI_API_KEY`
   - `LANGSMITH_API_KEY` (opcional)
3. Ejecutar todas las celdas en orden

## Endpoints de la API

| Metodo | Ruta             | Descripcion                              |
|--------|------------------|------------------------------------------|
| GET    | `/`              | Interfaz web del chatbot                 |
| POST   | `/chat`          | Enviar mensaje al agente (`{message, session_id}`) |
| GET    | `/health`        | Estado del servidor + recursos del sistema |
| GET    | `/metrics`       | Resumen de metricas de observabilidad    |
| GET    | `/metrics/export`| Exportar todas las metricas en JSON      |

## Herramientas del Agente

| Herramienta | Descripcion |
|---|---|
| `consultar_horarios_disponibles` | Consulta horarios libres en una fecha |
| `agendar_cita` | Agenda una cita (nombre, RUT, fecha, hora, tipo examen) |
| `cancelar_cita` | Cancela una cita existente por RUT y fecha |
| `consultar_cita` | Consulta citas de un paciente por RUT |
| `buscar_faq_resonancia` | Busqueda semantica RAG sobre el FAQ interno |
| `verificar_feriados_chile` | Verifica feriados chilenos via API Nager.Date |

## Metricas de Observabilidad

### IE1 - Precision y Errores
- Frecuencia de errores con clasificacion por tipo
- Consistencia de respuestas (hash MD5 para detectar variabilidad)

### IE2 - Rendimiento
- Latencia end-to-end por request (ms)
- Latencia por herramienta del agente
- Uso de CPU y memoria (psutil)

### IE3 - Trazabilidad
- Logs estructurados JSON en `logs/medimage.log`
- Metricas en `logs/metrics.log`
- Cada evento: timestamp, session_id, endpoint, latencia, herramientas usadas
- LangSmith integrado para trazabilidad del grafo LangGraph

### IE4 - Dashboard
- KPIs principales (consultas totales, latencia promedio, tasa de error)
- Graficos de frecuencia de errores en el tiempo
- Consistencia de respuestas (pie chart)
- Latencia del agente con linea de promedio
- Uso de recursos (CPU y memoria) en el tiempo
- Frecuencia y latencia por herramienta
- Tabla de logs recientes

### IE8 - Seguridad
- Sanitizacion de inputs contra inyeccion SQL y XSS
- Rate limiting por sesion (20 req/min)
- Anonimizacion de RUT y nombres en logs
- Headers de seguridad HTTP (CSP, HSTS, X-Frame-Options)
- Validacion de RUT chileno
- Cumplimiento Ley 19.628 de proteccion de datos

## Horario de Atencion del Centro

- Lunes a Viernes: 08:00 - 19:00
- Sabados: 09:00 - 14:00
- Domingos y feriados: Sin atencion

## Tecnologias Utilizadas

- Python 3.13, FastAPI, Uvicorn
- LangChain, LangGraph, LangSmith
- OpenRouter (OpenAI SDK compatible)
- Google Gemini Embeddings
- FAISS (vector store)
- SQLite
- Streamlit, Plotly
- psutil
- python-docx
