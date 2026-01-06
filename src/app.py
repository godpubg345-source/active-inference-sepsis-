import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from inference_engine import ActiveInferenceEngine

# --- CONFIGURATION ---
st.set_page_config(page_title="Sentient MedOS", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

# --- IOS 26 / GLASSMORPHISM CSS ---
st.markdown("""
<style>
    /* Global Background - Deep Space */
    .stApp {
        background-color: #000000;
        background-image: radial-gradient(circle at 50% 50%, #1a1a1a 0%, #000000 100%);
        color: #FFFFFF;
        font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }

    /* Hide Default Elements */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        padding: 24px;
        margin-bottom: 20px;
        transition: transform 0.2s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 12px 40px 0 rgba(0, 122, 255, 0.2);
    }

    /* Neon Text & Animations */
    .neon-text {
        text-shadow: 0 0 10px rgba(255, 255, 255, 0.5);
    }
    
    @keyframes pulse-red {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 59, 48, 0.7); }
        70% { transform: scale(1.05); box-shadow: 0 0 10px 10px rgba(255, 59, 48, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 59, 48, 0); }
    }
    
    @keyframes pulse-green {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(52, 199, 89, 0.7); }
        70% { transform: scale(1.05); box-shadow: 0 0 10px 10px rgba(52, 199, 89, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(52, 199, 89, 0); }
    }

    .status-orb {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
    }
    
    .orb-green { background-color: #34C759; box-shadow: 0 0 10px #34C759; animation: pulse-green 2s infinite; }
    .orb-red { background-color: #FF3B30; box-shadow: 0 0 10px #FF3B30; animation: pulse-red 1s infinite; }

    /* Custom Metric Typography */
    .metric-value {
        font-size: 42px;
        font-weight: 700;
        letter-spacing: -1px;
        background: -webkit-linear-gradient(90deg, #FFFFFF, #A1A1AA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #8E8E93;
        margin-bottom: 8px;
    }

    /* Sidebar Customization */
    section[data-testid="stSidebar"] {
        background-color: rgba(0, 0, 0, 0.8);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Code Block Styling */
    code {
        background: transparent !important;
        color: #0A84FF !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 14px !important;
    }

</style>
""", unsafe_allow_html=True)

# --- LOADING DATA ---
@st.cache_data
def load_data():
    paths = [
        "../data/synthetic_icu_data.csv",
        r"C:\Users\Omen\OneDrive\Desktop\PHD\data\synthetic_icu_data.csv"
    ]
    for p in paths:
        if os.path.exists(p):
            return pd.read_csv(p)
    return None

def discretize_observation(row):
    # Updated Thresholds (Bug Fix Applied)
    hr_val = 1 
    if row['HR'] < 70: hr_val = 0
    elif row['HR'] > 90: hr_val = 2
    
    map_val = 1 
    if row['MAP'] < 75: map_val = 0
    elif row['MAP'] > 95: map_val = 2
    
    lac_val = 0 
    if row['Lactate'] >= 1.5: lac_val = 1
    
    return [hr_val, map_val, lac_val]

# --- APP LOGIC ---

# 1. Header (Minimalist)
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown('<div style="font-size: 24px; font-weight: 300; letter-spacing: 2px; color: rgba(255,255,255,0.8);">SENTIENT <span style="font-weight: 700; color: #FFFFFF;">MEDOS</span> <span style="font-size: 12px; background: rgba(255,255,255,0.1); padding: 2px 6px; border-radius: 4px;">v2.0</span></div>', unsafe_allow_html=True)
with col_h2:
    st.markdown('<div style="text-align: right; color: #8E8E93;">SYSTEM: <span style="color: #34C759;">ONLINE</span></div>', unsafe_allow_html=True)

st.markdown("---")

df = load_data()
if df is None:
    st.error("Telemetry Stream Offline. Check Data Uplink.")
    st.stop()

# 2. Sidebar (Control Dock)
with st.sidebar:
    st.markdown("### 🎛️ CONTROL DOCK")
    patient_id = st.selectbox("SUBJECT ID", df['PatientID'].unique())
    p_data = df[df['PatientID'] == patient_id].sort_values('Hour')

    st.markdown("### ⏱️ TEMPORAL NAV")
    
    # Session State
    if 'current_hour_idx' not in st.session_state:
        st.session_state.current_hour_idx = 0
    if 'engine' not in st.session_state:
        st.session_state.engine = ActiveInferenceEngine()
        st.session_state.history = []

    # Reset
    if st.button("RESET SIMULATION", use_container_width=True):
        st.session_state.current_hour_idx = 0
        st.session_state.engine = ActiveInferenceEngine()
        st.session_state.history = []
        st.rerun()

    # Auto Play
    auto_play = st.toggle("AUTO-SEQ", value=False)
    
    max_hours = len(p_data) - 1
    hour_slider = st.slider("TIMELINE", 0, max_hours, st.session_state.current_hour_idx, label_visibility="collapsed")

    if hour_slider != st.session_state.current_hour_idx:
        st.session_state.engine = ActiveInferenceEngine()
        st.session_state.history = []
        st.session_state.current_hour_idx = hour_slider
        # Fast Forward
        temp_history = []
        for i in range(hour_slider + 1):
            row = p_data.iloc[i]
            obs = discretize_observation(row)
            belief = st.session_state.engine.update_belief(obs)
            diag, conf, _ = st.session_state.engine.get_diagnosis()
            temp_history.append({
                'Hour': row['Hour'],
                'HR': row['HR'], 'MAP': row['MAP'], 'Lactate': row['Lactate'],
                'Healthy': belief[0], 'Sepsis': belief[1], 'Shock': belief[2],
                'Diagnosis': diag
            })
        st.session_state.history = temp_history

    if auto_play and st.session_state.current_hour_idx < max_hours:
        time.sleep(0.3) # Faster animation
        st.session_state.current_hour_idx += 1
        st.rerun()

# Processing Current Step
current_row = p_data.iloc[st.session_state.current_hour_idx]
if len(st.session_state.history) <= st.session_state.current_hour_idx:
    obs = discretize_observation(current_row)
    belief = st.session_state.engine.update_belief(obs)
    diag, conf, _ = st.session_state.engine.get_diagnosis()
    st.session_state.history.append({
        'Hour': current_row['Hour'],
        'HR': current_row['HR'], 'MAP': current_row['MAP'], 'Lactate': current_row['Lactate'],
        'Healthy': belief[0], 'Sepsis': belief[1], 'Shock': belief[2],
        'Diagnosis': diag
    })

# 3. Vitals Grid (Glass Cards)
c1, c2, c3, c4 = st.columns(4)

with c1:
    val = current_row['HR']
    color = "#FF3B30" if (val < 70 or val > 90) else "#34C759" 
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">HEART RATE</div>
        <div class="metric-value" style="color: {color}; text-shadow: 0 0 20px {color}aa;">{val:.0f} <span style="font-size:16px; color:#666;">BPM</span></div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    val = current_row['MAP']
    color = "#FF3B30" if (val < 75 or val > 95) else "#34C759"
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">MEAN ARTERIAL PRESSURE</div>
        <div class="metric-value" style="color: {color}; text-shadow: 0 0 20px {color}aa;">{val:.0f} <span style="font-size:16px; color:#666;">mmHg</span></div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    val = current_row['Lactate']
    color = "#FF3B30" if val >= 1.5 else "#34C759"
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">LACTATE CONCENTRATION</div>
        <div class="metric-value" style="color: {color}; text-shadow: 0 0 20px {color}aa;">{val:.1f} <span style="font-size:16px; color:#666;">mmol/L</span></div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    diag = st.session_state.history[-1]['Diagnosis']
    color_class = "orb-green" if diag == "Healthy" else "orb-red"
    diag_color = "#34C759" if diag == "Healthy" else "#FF3B30"
    st.markdown(f"""
    <div class="glass-card" style="border: 1px solid {diag_color}40;">
        <div class="metric-label">AI PREDICTION</div>
        <div style="font-size: 24px; font-weight: 600; color: {diag_color}; text-shadow: 0 0 15px {diag_color}80;">
            <div class="status-orb {color_class}"></div>{diag.upper()}
        </div>
    </div>
    """, unsafe_allow_html=True)

# 4. Main Visuals
col_main, col_brain = st.columns([2, 1])
hist_df = pd.DataFrame(st.session_state.history)

with col_main:
    st.markdown('<div class="metric-label" style="margin-left: 10px;">PATIENT TELEMETRY STREAM</div>', unsafe_allow_html=True)
    
    # Advanced Plotly Chart
    fig = go.Figure()
    
    # HR Line (Gradient Fill)
    fig.add_trace(go.Scatter(
        x=hist_df['Hour'], y=hist_df['HR'], 
        name='HR', 
        line=dict(color='#00F2FF', width=3, shape='spline'),
        fill='tozeroy', fillcolor='rgba(0, 242, 255, 0.1)'
    ))
    
    # MAP Line
    fig.add_trace(go.Scatter(
        x=hist_df['Hour'], y=hist_df['MAP'], 
        name='MAP', 
        line=dict(color='#A855F7', width=3, shape='spline')
    ))

    # Grid Cleanup & Glass Style
    fig.update_layout(
        paper_bgcolor='rgba(255, 255, 255, 0.05)', # Glass effect inside chart
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="SF Pro Display", color="#8E8E93"),
        xaxis=dict(showgrid=False, title="HOURS PRE-OP"),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", y=1.1, x=0.5, xanchor="center"),
        height=420
    )
    st.plotly_chart(fig, use_container_width=True)

with col_brain:
    st.markdown('<div class="metric-label" style="margin-left: 10px;">NEURAL BELIEF STATE</div>', unsafe_allow_html=True)
    
    current_beliefs = [hist_df.iloc[-1]['Healthy'], hist_df.iloc[-1]['Sepsis'], hist_df.iloc[-1]['Shock']]
    
    # Holographic Bar Chart
    fig_bar = go.Figure()
    
    states = ['HEALTHY', 'EARLY SEPSIS', 'SHOCK']
    colors = ['#34C759', '#FF9F0A', '#FF3B30'] # Green, Orange, Red (Apple Colors)
    
    for i, state in enumerate(states):
        fig_bar.add_trace(go.Bar(
            name=state,
            x=[state], y=[current_beliefs[i]],
            marker=dict(
                color=colors[i],
                line=dict(color='rgba(255,255,255,0.5)', width=1)
            )
        ))
    
    fig_bar.update_layout(
        paper_bgcolor='rgba(255, 255, 255, 0.05)', # Glass effect
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="SF Pro Display", color="#FFFFFF"),
        yaxis=dict(range=[0, 1], showgrid=False, visible=False),
        xaxis=dict(showgrid=False),
        margin=dict(l=20, r=20, t=30, b=20),
        showlegend=False,
        height=420
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Active Thought Process
    st.markdown("---")
    st.markdown('<div class="metric-label" style="margin-bottom: 5px;">ACTIVE INFERENCE LOG</div>', unsafe_allow_html=True)
    last_obs = discretize_observation(current_row)
    log_text = f"> INPUT_VECTOR: [HR:{last_obs[0]}, MAP:{last_obs[1]}, LAC:{last_obs[2]}]\n"
    log_text += f"> MINIMIZING FREE ENERGY...\n"
    log_text += f"> POSTERIOR: {current_beliefs[0]:.2f} / {current_beliefs[1]:.2f} / {current_beliefs[2]:.2f}"
    st.code(log_text, language="bash")
    st.markdown('</div>', unsafe_allow_html=True)
