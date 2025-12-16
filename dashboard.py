# dashboard.py
import streamlit as st
import httpx
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json

# --------------------------
# CONFIG & STYLING
# --------------------------
st.set_page_config(
    page_title="PredictoMotive Live",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Tech/Dark Theme CSS
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #050510;
        color: #e0e0e0;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0b0c16;
        border-right: 1px solid #1f2937;
    }
    
    /* Headings */
    h1, h2, h3, h4 {
        color: #00f2ff !important;
        text-shadow: 0 0 10px rgba(0, 242, 255, 0.3);
        font-family: 'Orbitron', 'Segoe UI', sans-serif;
    }
    
    /* Cards/Containers */
    div.stContainer, div.stMetric {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(0, 242, 255, 0.1);
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #00f2ff !important;
        font-weight: 700;
        text-shadow: 0 0 5px rgba(0, 242, 255, 0.5);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }
    
    /* Tables */
    [data-testid="stDataFrame"] {
        background: transparent;
    }
    
    /* Buttons */
    .stButton>button {
        color: #050510;
        background-color: #00f2ff;
        border: none;
        border-radius: 4px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 0 15px rgba(0, 242, 255, 0.7);
        color: #000;
    }
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #050510;
    }
    ::-webkit-scrollbar-thumb {
        background: #1f2937;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #00f2ff;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------
# SIDEBAR
# --------------------------
st.sidebar.title("⚡ PredictoMotive")
st.sidebar.caption("Advanced Real-time Analytics")

API_BASE = st.sidebar.text_input("📡 API Endpoint", "http://127.0.0.1:8000")
VEHICLE_ID = st.sidebar.text_input("🏎️ Vehicle ID", "VEH123")
REFRESH_INTERVAL = st.sidebar.slider("⏱️ Refresh Rate (s)", 2, 60, 5)
MAX_ROWS = st.sidebar.slider("📊 History Window", 10, 200, 50)

st.sidebar.markdown("---")
if st.sidebar.button("↻ Force Sync"):
    st.cache_data.clear()

st.sidebar.markdown("""
<div style='text-align: center; color: #666; font-size: 0.8em; margin-top: 20px;'>
    SYSTEM STATUS: <span style='color: #00ff00'>● ONLINE</span>
</div>
""", unsafe_allow_html=True)

# --------------------------
# DATA FETCHING
# --------------------------
@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_predictions(vehicle_id: str, limit: int):
    url = f"{API_BASE}/vehicle/{vehicle_id}/predictions?limit={limit}"
    try:
        r = httpx.get(url, timeout=5.0)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return [] # Return empty to handle gracefully in UI

def normalize(pred_list):
    if not pred_list: return pd.DataFrame()
    rows = []
    for p in pred_list:
        ts = p.get("created_at") or p.get("timestamp") or datetime.now().isoformat()
        try:
            ts_parsed = pd.to_datetime(ts)
        except:
            ts_parsed = pd.Timestamp.now()
            
        rows.append({
            "id": p.get("id"),
            "telematics_id": p.get("telematics_id"),
            "vehicle_id": p.get("vehicle_id"),
            "predicted_class": p.get("predicted_class"),
            "probability": float(p.get("probability") or 0.0),
            "risk_level": p.get("risk_level", "UNKNOWN"),
            "explanation": p.get("explanation"),
            "created_at": ts_parsed
        })
    return pd.DataFrame(rows).sort_values("created_at")

# --------------------------
# MAIN DASHBOARD
# --------------------------
st.title(f"🚀 Mission Control: {VEHICLE_ID}")

preds_raw = fetch_predictions(VEHICLE_ID, MAX_ROWS)
df = normalize(preds_raw)

if df.empty:
    st.warning(f"⚠️ No signal received from {VEHICLE_ID}. Checking uplink...")
    st.stop()

# 1. TOP METRICS
latest = df.iloc[-1]
prob = latest['probability']

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Risk Assessment", latest['risk_level'], delta_color="inverse")
with col2:
    st.metric("Confidence Score", f"{prob:.1%}", delta=f"{(prob - 0.5)*100:.1f}pts")
with col3:
    st.metric("Predicted Class", int(latest['predicted_class']))
with col4:
    last_seen = latest['created_at'].strftime("%H:%M:%S")
    st.metric("Last Update", last_seen, delta="Live")

st.divider()

# 2. CHARTS AREA
c1, c2 = st.columns([2, 1])

# Chart 1: Probability Trend
with c1:
    st.subheader("📈 Probability Trend")
    fig_line = px.area(df, x="created_at", y="probability",
                      template="plotly_dark",
                      markers=True,
                      color_discrete_sequence=["#00f2ff"])
    fig_line.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1.1]),
        xaxis_title=None,
        yaxis_title="Fault Probability",
        margin=dict(l=0, r=0, t=20, b=0),
        hovermode="x unified"
    )
    st.plotly_chart(fig_line, use_container_width=True)

# Chart 2: SHAP Analysis
with c2:
    st.subheader("🔍 Diagnostics (SHAP)")
    expl_data = latest.get("explanation")
    if isinstance(expl_data, str):
        try: expl_data = json.loads(expl_data)
        except: expl_data = []
    
    if expl_data and isinstance(expl_data, list):
        # Flatten for plotting
        shap_df = pd.DataFrame(expl_data)
        if not shap_df.empty and 'feature' in shap_df.columns and 'value' in shap_df.columns:
            shap_df['value'] = shap_df['value'].astype(float)
            shap_df = shap_df.head(10) # Top 10
            
            # Color by positive/negative contribution
            shap_df['color'] = np.where(shap_df['value'] > 0, "#ff0055", "#00f2ff")
            
            fig_bar = go.Figure(go.Bar(
                x=shap_df['value'],
                y=shap_df['feature'],
                orientation='h',
                marker_color=shap_df['color']
            ))
            
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0, r=0, t=20, b=0),
                height=350,
                xaxis_title="Contribution",
                yaxis=dict(autorange="reversed") # Top factors at top
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No feature importance data available.")
    else:
        st.info("No diagnostic explanation provided.")

# 3. HISTORY TABLE
with st.expander("📝 Data Stream History", expanded=True):
    # Styling the dataframe is tricky in pure Streamlit, but we can filter cols
    display_df = df.sort_values("created_at", ascending=False)[
        ["created_at", "vehicle_id", "predicted_class", "probability", "risk_level"]
    ]
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            "created_at": st.column_config.DatetimeColumn("Timestamp", format="D MMM, HH:mm:ss"),
            "probability": st.column_config.ProgressColumn(
                "Confidence",
                format="%.2f",
                min_value=0,
                max_value=1,
            ),
        }
    )

st.markdown("---")
st.markdown("<div style='text-align: center; color: #444;'>PREDICTOMOTIVE v2.0 • SECURE CONNECTION</div>", unsafe_allow_html=True)
