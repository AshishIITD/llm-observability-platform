"""
dashboard.py — Streamlit observability dashboard for monitoring LLM calls.
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_URL = "http://localhost:8002"

st.set_page_config(page_title="LLM Observability Dashboard", layout="wide")
st.title("🔭 LLM Observability Platform")
st.markdown("Self-hosted LLM tracing, cost tracking, quality scoring & drift alerting across **6 model providers**.")

# Fetch data
@st.cache_data(ttl=10)
def fetch_summary():
    try:
        r = requests.get(f"{API_URL}/metrics/summary")
        return pd.DataFrame(r.json())
    except:
        return pd.DataFrame()

@st.cache_data(ttl=10)
def fetch_traces(model=None):
    try:
        params = {"limit": 200}
        if model:
            params["model"] = model
        r = requests.get(f"{API_URL}/traces", params=params)
        return pd.DataFrame(r.json())
    except:
        return pd.DataFrame()

@st.cache_data(ttl=10)
def fetch_drift():
    try:
        r = requests.get(f"{API_URL}/alerts/drift")
        return r.json()
    except:
        return {}

# --- Drift Alert Banner ---
drift = fetch_drift()
if drift.get("drift_detected"):
    st.error(drift.get("alert", "Quality drift detected!"))
else:
    st.success(f"✅ Quality OK — Rolling avg: {drift.get('avg_quality_score', 'N/A')} (threshold: {drift.get('threshold', 0.65)})")

st.divider()

# --- Summary Metrics by Model ---
col1, col2 = st.columns(2)
summary_df = fetch_summary()
if not summary_df.empty:
    with col1:
        st.subheader("Cost by Model (Total USD)")
        fig = px.bar(summary_df, x="model", y="total_cost_usd", color="model",
                     labels={"total_cost_usd": "Cost (USD)"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Avg Latency by Model (ms)")
        fig2 = px.bar(summary_df, x="model", y="avg_latency_ms", color="model",
                      labels={"avg_latency_ms": "Avg Latency (ms)"})
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(summary_df, use_container_width=True)

st.divider()

# --- Trace Explorer ---
st.subheader("Trace Explorer")
model_filter = st.text_input("Filter by model (e.g., gpt-4o)", value="")
traces_df = fetch_traces(model=model_filter if model_filter else None)

if not traces_df.empty:
    st.dataframe(traces_df, use_container_width=True)

    st.subheader("Quality Score Over Time")
    if "quality_score" in traces_df.columns and "timestamp" in traces_df.columns:
        quality_df = traces_df.dropna(subset=["quality_score"])
        if not quality_df.empty:
            fig3 = px.line(quality_df, x="timestamp", y="quality_score",
                           color="model", title="Quality Score Trend")
            fig3.add_hline(y=0.65, line_dash="dash", line_color="red", annotation_text="Drift Threshold")
            st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("No traces yet. Use @trace_llm decorator to instrument your LLM calls.")
