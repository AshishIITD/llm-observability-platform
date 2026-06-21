"""
LLM Observability Dashboard — Streamlit frontend.
Run: streamlit run dashboard.py
"""
import streamlit as st
import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(page_title="LLM Observability", page_icon="📊", layout="wide")
API = "http://localhost:8001"

st.title("📊 LLM Observability Dashboard")
st.caption("Self-hosted LLM tracing & evaluation | Built by Ashish Singh")

# ── Auto-refresh ──────────────────────────────────────────────────────────────
col_refresh, col_hours = st.columns([1, 1])
with col_hours:
    since_hours = st.selectbox("Time range", [1, 6, 24, 72, 168], index=2,
                                format_func=lambda h: f"Last {h}h")
with col_refresh:
    if st.button("🔄 Refresh"):
        st.rerun()

# ── Summary KPIs ─────────────────────────────────────────────────────────────
try:
    summary = httpx.get(f"{API}/metrics/summary", timeout=5).json()
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Traces", f"{summary['total_traces']:,}")
    c2.metric("Avg Latency", f"{summary['avg_latency_ms']:.0f}ms")
    c3.metric("P95 Latency", f"{summary['p95_latency_ms']:.0f}ms")
    c4.metric("Total Cost", f"${summary['total_cost_usd']:.4f}")
    c5.metric("7d Cost", f"${summary['cost_last_7d']:.4f}")
    c6.metric("Error Rate", f"{summary['error_rate']*100:.1f}%",
              delta_color="inverse" if summary['error_rate'] > 0.05 else "normal")
except Exception as e:
    st.error(f"Cannot reach collector API at {API}. Make sure it's running. Error: {e}")
    st.stop()

st.divider()

# ── Timeseries ────────────────────────────────────────────────────────────────
try:
    ts_data = httpx.get(f"{API}/metrics/timeseries", params={"hours": since_hours}, timeout=5).json()
    buckets = ts_data.get("buckets", [])
    if buckets:
        df_ts = pd.DataFrame(buckets)
        df_ts["timestamp"] = pd.to_datetime(df_ts["timestamp"])

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Latency Over Time")
            fig = px.line(df_ts, x="timestamp", y="avg_latency_ms",
                          color_discrete_sequence=["#3498db"])
            fig.update_layout(height=280, yaxis_title="Avg Latency (ms)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Request Volume & Errors")
            fig2 = go.Figure()
            fig2.add_bar(x=df_ts["timestamp"], y=df_ts["count"], name="Requests",
                         marker_color="#2ecc71")
            fig2.add_bar(x=df_ts["timestamp"], y=df_ts["error_count"], name="Errors",
                         marker_color="#e74c3c")
            fig2.update_layout(barmode="overlay", height=280)
            st.plotly_chart(fig2, use_container_width=True)
except Exception as e:
    st.warning(f"Timeseries load failed: {e}")

# ── Model Usage + Cost ────────────────────────────────────────────────────────
col3, col4 = st.columns(2)
with col3:
    st.subheader("Top Models by Usage")
    top_models = summary.get("top_models", [])
    if top_models:
        df_models = pd.DataFrame(top_models)
        fig3 = px.bar(df_models, x="model", y="count", color="model",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig3.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("Cost Distribution")
    if top_models:
        fig4 = px.pie(df_models, names="model", values="count",
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        fig4.update_layout(height=280)
        st.plotly_chart(fig4, use_container_width=True)

# ── Trace Log ────────────────────────────────────────────────────────────────
st.subheader("🔍 Recent Traces")
filter_col1, filter_col2, filter_col3 = st.columns(3)
with filter_col1:
    filter_model = st.text_input("Filter by model", "")
with filter_col2:
    filter_error = st.selectbox("Filter errors", ["All", "Errors only", "Success only"])
with filter_col3:
    trace_limit = st.selectbox("Show traces", [25, 50, 100, 200], index=1)

params = {"limit": trace_limit, "since_hours": since_hours}
if filter_model:
    params["model"] = filter_model
if filter_error == "Errors only":
    params["is_error"] = True
elif filter_error == "Success only":
    params["is_error"] = False

try:
    traces = httpx.get(f"{API}/traces", params=params, timeout=10).json()
    if traces:
        df_traces = pd.DataFrame(traces)
        display_cols = ["timestamp", "model", "latency_ms", "total_tokens",
                        "cost_usd", "quality_score", "is_error", "app_name"]
        available = [c for c in display_cols if c in df_traces.columns]
        df_traces["timestamp"] = pd.to_datetime(df_traces["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        st.dataframe(df_traces[available], use_container_width=True, height=400)

        # Trace inspector
        with st.expander("🔬 Inspect a Trace"):
            trace_id = st.text_input("Trace ID")
            if trace_id:
                t = httpx.get(f"{API}/traces/{trace_id}", timeout=5).json()
                st.markdown(f"**Prompt:**\n```\n{t.get('prompt', '')[:500]}\n```")
                st.markdown(f"**Response:**\n```\n{t.get('response', '')[:500]}\n```")
                st.json({k: v for k, v in t.items() if k not in ["prompt", "response"]})
    else:
        st.info("No traces found for the selected filters.")
except Exception as e:
    st.error(f"Failed to load traces: {e}")
