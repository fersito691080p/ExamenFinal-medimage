"""
dashboard.py — Dashboard de observabilidad Streamlit para MedImage.

IE4: Dashboard visual interactivo que muestra el comportamiento del agente
     segun las metricas implementadas.

Ejecutar con:
    streamlit run dashboard.py
"""

import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

METRICS_DB = "metrics.db"


def load_table(table: str) -> pd.DataFrame:
    try:
        conn = sqlite3.connect(METRICS_DB)
        df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
        conn.close()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Configuracion de pagina
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MedImage — Dashboard de Observabilidad",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 MedImage — Dashboard de Observabilidad")
st.caption("Monitoreo en tiempo real del agente de IA del Centro de Resonancia y Scanner")

# ---------------------------------------------------------------------------
# Cargar datos
# ---------------------------------------------------------------------------
agent_df = load_table("agent_metrics")
tool_df = load_table("tool_metrics")
request_df = load_table("request_metrics")
consistency_df = load_table("consistency_metrics")
precision_df = load_table("precision_metrics")
system_df = load_table("system_snapshots")

# ---------------------------------------------------------------------------
# Filtro de tiempo
# ---------------------------------------------------------------------------
st.sidebar.header("Filtros")
time_range = st.sidebar.selectbox(
    "Rango de tiempo",
    ["Ultima hora", "Ultimas 6 horas", "Ultimo dia", "Ultima semana", "Todo"],
    index=4,
)

time_map = {
    "Ultima hora": timedelta(hours=1),
    "Ultimas 6 horas": timedelta(hours=6),
    "Ultimo dia": timedelta(days=1),
    "Ultima semana": timedelta(weeks=1),
}

if time_range != "Todo" and time_range in time_map:
    cutoff = datetime.now() - time_map[time_range]
    if not agent_df.empty and "timestamp" in agent_df.columns:
        agent_df = agent_df[agent_df["timestamp"] >= cutoff]
    if not tool_df.empty and "timestamp" in tool_df.columns:
        tool_df = tool_df[tool_df["timestamp"] >= cutoff]
    if not request_df.empty and "timestamp" in request_df.columns:
        request_df = request_df[request_df["timestamp"] >= cutoff]
    if not system_df.empty and "timestamp" in system_df.columns:
        system_df = system_df[system_df["timestamp"] >= cutoff]

# ---------------------------------------------------------------------------
# KPIs principales
# ---------------------------------------------------------------------------
st.header("📊 Metricas Clave (KPIs)")

col1, col2, col3, col4, col5 = st.columns(5)

total_requests = len(agent_df) if not agent_df.empty else 0
avg_latency = agent_df["latency_ms"].mean() if not agent_df.empty else 0
error_count = len(agent_df[agent_df["success"] == 0]) if not agent_df.empty and "success" in agent_df.columns else 0
error_rate = (error_count / max(total_requests, 1)) * 100
avg_response_len = agent_df["response_length"].mean() if not agent_df.empty and "response_length" in agent_df.columns else 0

col1.metric("Total Consultas", total_requests)
col2.metric("Latencia Promedio", f"{avg_latency:.0f} ms")
col3.metric("Tasa de Error", f"{error_rate:.1f}%")
col4.metric("Errores Totales", error_count)
col5.metric("Largo Resp. Prom.", f"{avg_response_len:.0f} chars")

st.divider()

# ---------------------------------------------------------------------------
# IE1: Metricas de precision, consistencia y frecuencia de errores
# ---------------------------------------------------------------------------
st.header("🎯 IE1 — Precision, Consistencia y Frecuencia de Errores")

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Frecuencia de errores en el tiempo")
    if not agent_df.empty and "success" in agent_df.columns:
        errors_over_time = agent_df.copy()
        errors_over_time["is_error"] = 1 - errors_over_time["success"]
        errors_over_time["date"] = errors_over_time["timestamp"].dt.date
        error_by_date = errors_over_time.groupby("date").agg(
            total=("success", "count"),
            errores=("is_error", "sum"),
        ).reset_index()
        error_by_date["tasa_error_%"] = (error_by_date["errores"] / error_by_date["total"] * 100).round(1)

        fig = go.Figure()
        fig.add_trace(go.Bar(x=error_by_date["date"], y=error_by_date["total"], name="Total", marker_color="#0B7A6C"))
        fig.add_trace(go.Bar(x=error_by_date["date"], y=error_by_date["errores"], name="Errores", marker_color="#E74C3C"))
        fig.update_layout(barmode="group", height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de errores aun.")

with col_b:
    st.subheader("Consistencia de respuestas")
    if not consistency_df.empty:
        query_counts = consistency_df.groupby("query")["response_hash"].nunique().reset_index()
        query_counts.columns = ["Consulta", "Respuestas distintas"]
        consistent = len(query_counts[query_counts["Respuestas distintas"] == 1])
        inconsistent = len(query_counts[query_counts["Respuestas distintas"] > 1])

        fig = px.pie(
            values=[consistent, inconsistent],
            names=["Consistente", "Inconsistente"],
            color_discrete_sequence=["#0B7A6C", "#F39C12"],
            hole=0.4,
        )
        fig.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de consistencia aun.")

# ---------------------------------------------------------------------------
# Tipos de error
# ---------------------------------------------------------------------------
if not agent_df.empty and "error_type" in agent_df.columns:
    errors_only = agent_df[agent_df["success"] == 0]
    if not errors_only.empty:
        st.subheader("Tipos de error")
        error_types = errors_only["error_type"].value_counts().reset_index()
        error_types.columns = ["Tipo de Error", "Cantidad"]
        fig = px.bar(error_types, x="Tipo de Error", y="Cantidad", color="Tipo de Error",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=300, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# IE9: Metricas de precision
# ---------------------------------------------------------------------------
st.header("🎯 IE9 — Precision del Agente")

col_p1, col_p2 = st.columns(2)

with col_p1:
    st.subheader("Score de precision por consulta")
    if not precision_df.empty and "precision_score" in precision_df.columns:
        fig = px.line(
            precision_df.sort_values("timestamp"),
            x="timestamp",
            y="precision_score",
            markers=True,
            labels={"timestamp": "Tiempo", "precision_score": "Precision (0-1)"},
            color_discrete_sequence=["#2ECC71"],
        )
        avg_prec = precision_df["precision_score"].mean()
        fig.add_hline(y=avg_prec, line_dash="dash", line_color="orange",
                      annotation_text=f"Promedio: {avg_prec:.2f}")
        fig.update_layout(height=350, margin=dict(t=20, b=20), yaxis_range=[0, 1.1])
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de precision aun.")

with col_p2:
    st.subheader("Distribucion de precision")
    if not precision_df.empty and "precision_score" in precision_df.columns:
        fig = px.histogram(
            precision_df, x="precision_score", nbins=10,
            labels={"precision_score": "Score de Precision"},
            color_discrete_sequence=["#2ECC71"],
        )
        fig.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de precision aun.")

st.divider()

# ---------------------------------------------------------------------------
# IE2: Latencia y uso de recursos
# ---------------------------------------------------------------------------
st.header("⏱️ IE2 — Latencia y Uso de Recursos")

col_c, col_d = st.columns(2)

with col_c:
    st.subheader("Latencia del agente por consulta")
    if not agent_df.empty:
        fig = px.line(
            agent_df.sort_values("timestamp"),
            x="timestamp",
            y="latency_ms",
            markers=True,
            labels={"timestamp": "Tiempo", "latency_ms": "Latencia (ms)"},
            color_discrete_sequence=["#0B7A6C"],
        )
        fig.add_hline(y=avg_latency, line_dash="dash", line_color="orange",
                      annotation_text=f"Promedio: {avg_latency:.0f}ms")
        fig.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de latencia aun.")

with col_d:
    st.subheader("Uso de recursos del sistema")
    if not system_df.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=system_df["timestamp"], y=system_df["cpu_percent"],
            name="CPU %", line=dict(color="#E74C3C"),
        ))
        fig.add_trace(go.Scatter(
            x=system_df["timestamp"], y=system_df["memory_percent"],
            name="Memoria %", line=dict(color="#3498DB"),
        ))
        fig.update_layout(
            height=350, margin=dict(t=20, b=20),
            yaxis_title="Porcentaje (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de sistema aun.")

# Metricas de recursos por consulta
if not agent_df.empty and "memory_before" in agent_df.columns:
    col_e, col_f = st.columns(2)
    with col_e:
        st.subheader("Memoria del proceso por consulta")
        mem_df = agent_df[agent_df["memory_before"].notna()].copy()
        if not mem_df.empty:
            mem_df["memory_delta_mb"] = mem_df["memory_after"] - mem_df["memory_before"]
            fig = px.bar(
                mem_df.sort_values("timestamp"),
                x="timestamp",
                y="memory_delta_mb",
                labels={"memory_delta_mb": "Delta Memoria (MB)", "timestamp": "Tiempo"},
                color_discrete_sequence=["#3498DB"],
            )
            fig.update_layout(height=300, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with col_f:
        st.subheader("Distribucion de latencia")
        fig = px.histogram(
            agent_df, x="latency_ms", nbins=20,
            labels={"latency_ms": "Latencia (ms)"},
            color_discrete_sequence=["#0B7A6C"],
        )
        fig.update_layout(height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# IE3: Trazabilidad de herramientas
# ---------------------------------------------------------------------------
st.header("🔧 IE3 — Trazabilidad de Herramientas")

col_g, col_h = st.columns(2)

with col_g:
    st.subheader("Frecuencia de uso por herramienta")
    if not tool_df.empty:
        tool_counts = tool_df["tool_name"].value_counts().reset_index()
        tool_counts.columns = ["Herramienta", "Invocaciones"]
        fig = px.bar(
            tool_counts, x="Herramienta", y="Invocaciones",
            color="Herramienta",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(height=350, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de herramientas aun.")

with col_h:
    st.subheader("Latencia promedio por herramienta")
    if not tool_df.empty:
        tool_latency = tool_df.groupby("tool_name")["latency_ms"].mean().reset_index()
        tool_latency.columns = ["Herramienta", "Latencia Promedio (ms)"]
        fig = px.bar(
            tool_latency.sort_values("Latencia Promedio (ms)", ascending=False),
            x="Herramienta", y="Latencia Promedio (ms)",
            color="Herramienta",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig.update_layout(height=350, margin=dict(t=20, b=20), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sin datos de herramientas aun.")

# Tabla de logs recientes
st.subheader("📋 Logs de herramientas recientes")
if not tool_df.empty:
    display_cols = ["timestamp", "tool_name", "latency_ms", "success", "error"]
    available_cols = [c for c in display_cols if c in tool_df.columns]
    st.dataframe(
        tool_df[available_cols].sort_values("timestamp", ascending=False).head(20),
        use_container_width=True,
    )
else:
    st.info("Sin registros de herramientas aun.")

st.divider()

# ---------------------------------------------------------------------------
# Logs del agente
# ---------------------------------------------------------------------------
st.header("📝 Registros del Agente")

if not agent_df.empty:
    display_cols = ["timestamp", "session_id", "user_message", "latency_ms", "tool_count", "success", "error_type"]
    available_cols = [c for c in display_cols if c in agent_df.columns]
    st.dataframe(
        agent_df[available_cols].sort_values("timestamp", ascending=False).head(30),
        use_container_width=True,
    )
else:
    st.info("Sin registros del agente aun.")

st.divider()

# ---------------------------------------------------------------------------
# Resumen de sistema
# ---------------------------------------------------------------------------
st.header("💻 Estado del Sistema")

if not system_df.empty:
    latest = system_df.iloc[-1]
    col_i, col_j, col_k, col_l = st.columns(4)
    col_i.metric("CPU Sistema", f"{latest.get('cpu_percent', 0):.1f}%")
    col_j.metric("Memoria Sistema", f"{latest.get('memory_percent', 0):.1f}%")
    col_k.metric("Memoria Proceso", f"{latest.get('process_memory_mb', 0):.1f} MB")
    col_l.metric("Threads Activos", int(latest.get("active_threads", 0)))
else:
    st.info("Sin snapshots del sistema aun.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Dashboard de observabilidad — Centro de Resonancia y Scanner MedImage | "
    f"Ultima actualizacion: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
)
st.caption("Recarga la pagina para actualizar los datos, o usa el boton de Streamlit.")
