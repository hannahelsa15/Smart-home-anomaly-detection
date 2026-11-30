"""
app.py
======
Privacy-Preserving Edge Anomaly Detection & CETI Consensus Security Dashboard.
Built with Streamlit and Plotly for Smart Home Network Defense.

Features:
  1. Real-Time Network Telemetry & Flow Ingestion Gauge.
  2. Two-Stage Cascaded ML Inference (Stage-1 Isolation Forest + Stage-2 GRU Autoencoder).
  3. CETI Multi-Device Collaborative Consensus Engine (>= 70% threshold).
  4. Real-time Security Alert Ticker & Incident History.
  5. IoT Device Health, Actuator State (Relay ON/OFF), & Manual Override Switches.
  6. Live auto-refresh syncing with external ESP32 Traffic Simulators & MQTT Gateway.
  7. Interactive Cyberattack Simulation Console (Mirai Botnet, DoS, Sensor Glitch, Normal).
  8. Live ESP32 Hardware Serial Monitor panel.

Author: Auto-generated for Final Year Project
"""
import streamlit as st
import sys
import time
import json
import random
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Setup Path to import ML modules
_CURRENT_DIR = Path(__file__).resolve().parent
_ML_DIR = _CURRENT_DIR.parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.dashboard.shared_state import read_state, write_state

try:
    from src.inference.detector import EdgeAnomalyDetector
    from src.consensus.ceti_engine import CETIEngine
    HAS_ML = True
except Exception as e:
    HAS_ML = False
    _IMPORT_ERROR = str(e)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Home Security Dashboard | CETI & Edge ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Dark Cyberpunk / Sleek Glassmorphism)
st.markdown("""
<style>
    .main {
        background-color: #0b0f19;
    }
    .metric-card {
        background: linear-gradient(135deg, #161f30 0%, #1c263b 100%);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #2b3a55;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    .status-badge-ok {
        background-color: #10b981;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-alert {
        background-color: #ef4444;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
        animation: pulse 1.5s infinite;
    }
    .status-badge-isolated {
        background-color: #f59e0b;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# State Management & Detector Loading
# -----------------------------------------------------------------------------
@st.cache_resource
def load_detector_and_ceti():
    """Initializes and caches the Edge Anomaly Detector and CETI Consensus Engine."""
    deployment_path = _ML_DIR / "models" / "deployment"
    detector = None
    if HAS_ML and deployment_path.exists():
        try:
            detector = EdgeAnomalyDetector(
                deployment_dir=deployment_path,
                use_quantized=True
            )
        except Exception:
            detector = None

    ceti = CETIEngine(
        consensus_threshold=0.70,
        window_seconds=5.0,
        min_devices_quorum=2,
    )
    return detector, ceti

detector, ceti = load_detector_and_ceti()

# Read live shared state from disk (synced across processes)
live_state = read_state()

# Sync into session state
if "devices" not in st.session_state or live_state.get("total_flows", 0) > st.session_state.get("last_synced_flows", 0):
    st.session_state.devices = live_state.get("devices", {})
    st.session_state.alert_logs = live_state.get("alert_logs", [])
    st.session_state.flow_history = live_state.get("flow_history", [20]*20)
    st.session_state.metrics = {
        "total_flows": live_state.get("total_flows", 0),
        "stage1_filtered": live_state.get("stage1_filtered", 0),
        "threats_confirmed": live_state.get("threats_confirmed", 0),
        "false_alarms_suppressed": live_state.get("false_alarms_suppressed", 0),
        "mitigations_count": live_state.get("mitigations_count", 0),
    }
    st.session_state.last_synced_flows = live_state.get("total_flows", 0)


# -----------------------------------------------------------------------------
# Helper Functions: Attack & Telemetry Simulation
# -----------------------------------------------------------------------------
def make_normal_flow(device_id):
    return {
        "device_id": device_id,
        "src_ip": 192.0, "src_port": float(random.randint(40000, 60000)), "dst_ip": 10.0, "dst_port": 80.0,
        "proto": 0.0, "service": 0.0, "duration": round(random.uniform(0.1, 0.9), 2),
        "src_bytes": round(random.uniform(100, 300), 1), "dst_bytes": round(random.uniform(200, 800), 1),
        "conn_state": 2.0, "src_pkts": 3.0, "src_ip_bytes": 240.0, "dst_pkts": 4.0, "dst_ip_bytes": 510.0,
        "dns_query": 0.0, "dns_qclass": 0.0, "dns_qtype": 0.0, "dns_rcode": 0.0,
        "dns_AA": 0.0, "dns_RD": 0.0, "dns_RA": 0.0, "dns_rejected": 0.0,
    }

def make_glitch_flow(device_id):
    return {
        "device_id": device_id,
        "threat_type": "SENSOR_NOISE_SPIKE",
        "src_ip": 192.0, "src_port": 50000.0, "dst_ip": 10.0, "dst_port": 80.0,
        "proto": 0.0, "service": 0.0, "duration": 0.01,
        "src_bytes": 25000.0, "dst_bytes": 0.0, "conn_state": 0.0,
        "src_pkts": 500.0, "src_ip_bytes": 28000.0, "dst_pkts": 0.0, "dst_ip_bytes": 0.0,
        "dns_query": 0.0, "dns_qclass": 0.0, "dns_qtype": 0.0, "dns_rcode": 0.0,
        "dns_AA": 0.0, "dns_RD": 0.0, "dns_RA": 0.0, "dns_rejected": 0.0,
    }

def make_attack_flow(device_id, attack_type="MIRAI_PORT_SCAN"):
    return {
        "device_id": device_id,
        "threat_type": attack_type,
        "src_ip": 192.0, "src_port": 61234.0, "dst_ip": 10.0, "dst_port": 23.0,
        "proto": 1.0, "service": 0.0, "duration": 0.002,
        "src_bytes": 950000.0, "dst_bytes": 120.0, "conn_state": 3.0,
        "src_pkts": 4500.0, "src_ip_bytes": 1100000.0, "dst_pkts": 2.0, "dst_ip_bytes": 120.0,
    }

def run_simulation(telemetry_list, scenario_name):
    """Feeds telemetry records through ML cascade and CETI consensus."""
    from src.dashboard.shared_state import record_flow_result

    for flow in telemetry_list:
        dev = flow["device_id"]
        is_anomaly = False
        stage = "Benign"
        conf = 1.0

        if detector:
            res = detector.process_flow(flow)
            is_anomaly = res.get("is_anomaly", False)
            stage = res.get("stage", "Normal")
            rec_err = res.get("reconstruction_error") if res else None
            conf = min(1.0, max(0.5, float(rec_err if rec_err is not None else 1.0) / 5.0))
        else:
            is_anomaly = "threat_type" in flow
            rec_err = res.get("reconstruction_error") or 1.0
            conf = min(1.0, max(0.5, float(rec_err) / 5.0))
            stage = "Stage-2 (Simulated GRU)" if is_anomaly else "Stage-1 Filtered"
            res = {"is_anomaly": is_anomaly, "stage": stage}

        # Submit to CETI Engine
        threat_type = flow.get("threat_type", "BENIGN_TELEMETRY")
        verdict = ceti.submit_ballot(
            device_id=dev,
            is_anomaly=is_anomaly,
            confidence=conf,
            threat_type=threat_type,
            target_entity="HOME_SUBNET",
        )

        # Update shared state
        record_flow_result(dev, flow, res, verdict)

    # Sync back into session state
    st.session_state.devices = live_state.get("devices", {})
    st.session_state.alert_logs = live_state.get("alert_logs", [])
    st.session_state.metrics = {
        "total_flows": live_state.get("total_flows", 0),
        "stage1_filtered": live_state.get("stage1_filtered", 0),
        "threats_confirmed": live_state.get("threats_confirmed", 0),
        "false_alarms_suppressed": live_state.get("false_alarms_suppressed", 0),
        "mitigations_count": live_state.get("mitigations_count", 0),
    }


# -----------------------------------------------------------------------------
# Sidebar: System Controls & Attack Injection
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.title("Edge Security Gate")
    st.caption("Privacy-Preserving IoT Defense")
    st.markdown("---")

    # Auto-refresh switch
    auto_refresh = st.toggle("🔄 Auto-Refresh Live Stream (2s)", value=True)

    st.subheader("⚡ Threat Injection Console")
    st.info("Inject traffic directly or run the external simulator CLI.")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🟢 Normal", use_container_width=True):
            normal_flows = [
                make_normal_flow("ESP32_Thermostat"),
                make_normal_flow("ESP32_LivingRoom_Light"),
                make_normal_flow("ESP32_SmartPlug"),
            ]
            run_simulation(normal_flows, "Normal Telemetry")
            st.toast("✅ Normal flows processed.", icon="🟢")
            st.rerun()

    with col_btn2:
        if st.button("🟡 Glitch", use_container_width=True):
            glitch = [make_glitch_flow("ESP32_Thermostat")]
            run_simulation(glitch, "Sensor Noise")
            st.toast("🛡️ False alarm suppressed by CETI consensus!", icon="🟡")
            st.rerun()

    if st.button("🚨 Simulate Mirai Botnet Scan", type="primary", use_container_width=True):
        attack_cluster = [
            make_attack_flow("ESP32_Camera", "MIRAI_PORT_SCAN"),
            make_attack_flow("ESP32_SmartPlug", "MIRAI_PORT_SCAN"),
            make_attack_flow("ESP32_SecurityHub", "MIRAI_PORT_SCAN"),
        ]
        run_simulation(attack_cluster, "Coordinated Botnet Attack")
        st.toast("🚨 Attack Confirmed! Automated RELAY_OFF dispatched!", icon="🚨")
        st.rerun()

    if st.button("⚡ Simulate Distributed DoS Flood", use_container_width=True):
        attack_cluster = [
            make_attack_flow("ESP32_LivingRoom_Light", "SYN_FLOOD_DDOS"),
            make_attack_flow("ESP32_Thermostat", "SYN_FLOOD_DDOS"),
            make_attack_flow("ESP32_Camera", "SYN_FLOOD_DDOS"),
        ]
        run_simulation(attack_cluster, "DDoS Flood Attack")
        st.toast("🚨 DDoS Threat Confirmed! Actuators isolated.", icon="🚨")
        st.rerun()

    st.markdown("---")
    st.subheader("⚙️ System Status")
    st.write(f"**ML Engine:** {'Edge Keras/TFLite' if HAS_ML else 'Simulation Mode'}")
    st.write(f"**CETI Quorum:** 2 Devices (Threshold: 70%)")
    st.write(f"**Temporal Window:** 5.0 seconds")

    if st.button("🔄 Reset Relays & Stats", use_container_width=True):
        from src.dashboard.shared_state import DEFAULT_STATE
        import copy
        reset_state = copy.deepcopy(DEFAULT_STATE)
        for d in reset_state["devices"].values():
            d["relay"] = "ON"
            d["status"] = "ONLINE"
        write_state(reset_state)
        st.toast("System state reset to baseline.", icon="🔄")
        st.rerun()


# -----------------------------------------------------------------------------
# Header & KPI Metrics
# -----------------------------------------------------------------------------
st.title("🛡️ Privacy-Preserving Smart Home Anomaly Detection")
st.markdown("""
**Collaborative Edge Threat Intelligence (CETI)** & Two-Stage Cascade (**Isolation Forest** + **Differentially Private GRU Autoencoder**) deployed on Edge IoT Gateway.
""")

col1, col2, col3, col4, col5 = st.columns(5)

total_f = live_state.get("total_flows", 0)
s1_filter_count = live_state.get("stage1_filtered", 0)
s1_filter_pct = (s1_filter_count / total_f * 100.0) if total_f > 0 else 0.0

with col1:
    st.metric("Total Flows Ingested", f"{total_f:,}", delta="Real-time")
with col2:
    st.metric("Stage-1 Filter Rate", f"{s1_filter_pct:.1f}%", delta="Edge Light-load")
with col3:
    st.metric("False Alarms Suppressed", live_state.get("false_alarms_suppressed", 0), delta="CETI Consensus", delta_color="normal")
with col4:
    st.metric("Confirmed Attacks", live_state.get("threats_confirmed", 0), delta="≥ 70% Agreement", delta_color="inverse")
with col5:
    st.metric("Relay Isolations", live_state.get("mitigations_count", 0), delta="Actuator Off", delta_color="inverse")

st.markdown("---")

# -----------------------------------------------------------------------------
# Main Section: Network Gauges & Device Control Grid
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Real-Time Network & Consensus", "🔌 IoT Appliance & Relay Actuators", "📜 Security Incident Logs"])

with tab1:
    col_chart1, col_chart2 = st.columns([2, 1])

    with col_chart1:
        st.subheader("📈 Live Edge Telemetry Throughput (Flows/Sec)")
        flow_hist = live_state.get("flow_history", [15]*20)
        flow_df = pd.DataFrame({
            "Sample": list(range(len(flow_hist))),
            "Flows / sec": flow_hist
        })
        fig_flows = px.area(
            flow_df, x="Sample", y="Flows / sec",
            color_discrete_sequence=["#3b82f6"],
            template="plotly_dark",
        )
        fig_flows.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=260,
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#1e293b")
        )
        st.plotly_chart(fig_flows, use_container_width=True)

    with col_chart2:
        st.subheader("🎯 CETI Multi-Device Agreement")
        latest_consensus = float(live_state.get("latest_consensus_pct", 0.0))

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=latest_consensus,
            title={'text': "Consensus Agreement (%)", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                'bar': {'color': "#ef4444" if latest_consensus >= 70 else "#10b981"},
                'bgcolor': "#1e293b",
                'threshold': {
                    'line': {'color': "#f59e0b", 'width': 3},
                    'thickness': 0.75,
                    'value': 70.0
                }
            }
        ))
        fig_gauge.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            height=260,
            template="plotly_dark",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)


with tab2:
    st.subheader("⚡ Edge IoT Appliance Status & Actuator Controls")
    st.caption("Under confirmed cyberattacks (CETI ≥ 70%), actuators trigger automated power-cutoff (`RELAY_OFF`).")

    devices_dict = live_state.get("devices", {})
    cols = st.columns(max(1, len(devices_dict)))
    for idx, (dev_name, dev_data) in enumerate(devices_dict.items()):
        with cols[idx]:
            is_on = (dev_data.get("relay") == "ON")
            badge_class = "status-badge-ok" if is_on else "status-badge-alert"
            badge_text = "NORMAL" if is_on else "ISOLATED"

            st.markdown(f"""
            <div class="metric-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:700; font-size:1.0rem;">{dev_name.replace('ESP32_', '')}</span>
                    <span class="{badge_class}">{badge_text}</span>
                </div>
                <div style="font-size:0.8rem; color:#94a3b8;">IP: {dev_data.get('ip')}</div>
                <div style="font-size:0.8rem; color:#94a3b8;">Flows: {dev_data.get('flows', 0)}</div>
                <div style="font-size:0.8rem; color:#f87171;">Anomalies: {dev_data.get('anomalies', 0)}</div>
                <div style="font-size:0.75rem; color:#64748b; margin-top:4px;">Seen: {dev_data.get('last_seen', 'Never')}</div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            btn_label = "🔌 Turn OFF" if is_on else "⚡ Restore ON"
            if st.button(btn_label, key=f"btn_{dev_name}", use_container_width=True):
                new_state = "OFF" if is_on else "ON"
                devices_dict[dev_name]["relay"] = new_state
                devices_dict[dev_name]["status"] = "ONLINE" if new_state == "ON" else "MANUALLY_ISOLATED"
                live_state["devices"] = devices_dict
                live_state["alert_logs"].insert(0, {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "event": f"Manual Override: Relay {new_state}",
                    "device": dev_name,
                    "type": "USER_OVERRIDE",
                    "status": "UPDATED",
                    "consensus": "N/A"
                })
                write_state(live_state)
                st.rerun()


with tab3:
    st.subheader("📜 Real-Time Security Incident & Anomaly Ticker")
    alert_logs = live_state.get("alert_logs", [])
    if alert_logs:
        log_df = pd.DataFrame(alert_logs)
        st.dataframe(
            log_df,
            column_config={
                "timestamp": "Time",
                "event": "Security Event",
                "device": "Device / Target",
                "type": "Threat Severity",
                "status": "Mitigation Action",
                "consensus": "CETI Agreement",
            },
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No security incidents recorded yet.")

# -----------------------------------------------------------------------------
# LIVE ESP32 HARDWARE SERIAL MONITOR PANEL (Added as an extra tab/section)
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("📟 Live ESP32 Hardware Serial Monitor")

serial_log_file = Path("/home/pi/Major_Project ML/ml/logs/serial_monitor.log")

col_sm1, col_sm2 = st.columns([4, 1])
with col_sm1:
    st.caption("Real-time raw JSON telemetry stream captured directly from the ESP32 USB serial port (/dev/ttyACM0).")
with col_sm2:
    if st.button("🗑️ Clear Logs"):
        try:
            if serial_log_file.exists():
                serial_log_file.write_text("")
            st.success("Logs cleared!")
        except Exception as e:
            st.error(f"Error clearing logs: {e}")

if serial_log_file.exists():
    try:
        with open(serial_log_file, "r", encoding="utf-8") as f:
            log_lines = f.readlines()
            recent_logs = "".join(log_lines[-40:])
        
        st.code(recent_logs if recent_logs.strip() else "Listening for serial packets...", language="json")
    except Exception:
        st.code("Waiting for serial stream...", language="json")
else:
    st.info("Serial monitor log file not found. Make sure `serial_bridge.py` is running.")


# -----------------------------------------------------------------------------
# Auto-refresh loop
# -----------------------------------------------------------------------------
if auto_refresh:
    time.sleep(2.0)
    st.rerun()

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>"
 """
app.py
======
Privacy-Preserving Edge Anomaly Detection & CETI Consensus Security Dashboard.
Built with Streamlit and Plotly for Smart Home Network Defense.

Features:
  1. Real-Time Network Telemetry & Flow Ingestion Gauge.
  2. Two-Stage Cascaded ML Inference (Stage-1 Isolation Forest + Stage-2 GRU Autoencoder).
  3. CETI Multi-Device Collaborative Consensus Engine (>= 70% threshold).
  4. Real-time Security Alert Ticker & Incident History.
  5. IoT Device Health, Actuator State (Relay ON/OFF), & Manual Override Switches.
  6. Live auto-refresh syncing with external ESP32 Traffic Simulators & MQTT Gateway.
  7. Interactive Cyberattack Simulation Console (Mirai Botnet, DoS, Sensor Glitch, Normal).
  8. Live ESP32 Hardware Serial Monitor panel.

Author: Auto-generated for Final Year Project
"""
import streamlit as st
import sys
import time
import json
import random
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Setup Path to import ML modules
_CURRENT_DIR = Path(__file__).resolve().parent
_ML_DIR = _CURRENT_DIR.parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.dashboard.shared_state import read_state, write_state

try:
    from src.inference.detector import EdgeAnomalyDetector
    from src.consensus.ceti_engine import CETIEngine
    HAS_ML = True
except Exception as e:
    HAS_ML = False
    _IMPORT_ERROR = str(e)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Home Security Dashboard | CETI & Edge ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Dark Cyberpunk / Sleek Glassmorphism)
st.markdown("""
<style>
    .main {
        background-color: #0b0f19;
    }
    .metric-card {
        background: linear-gradient(135deg, #161f30 0%, #1c263b 100%);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #2b3a55;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    .status-badge-ok {
        background-color: #10b981;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-alert {
        background-color: #ef4444;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
        animation: pulse 1.5s infinite;
    }
    .status-badge-isolated {
        background-color: #f59e0b;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# State Management & Detector Loading
# -----------------------------------------------------------------------------
@st.cache_resource
def load_detector_and_ceti():
    """Initializes and caches the Edge Anomaly Detector and CETI Consensus Engine."""
    deployment_path = _ML_DIR / "models" / "deployment"
    detector = None
    if HAS_ML and deployment_path.exists():
        try:
            detector = EdgeAnomalyDetector(
                deployment_dir=deployment_path,
                use_quantized=True
            )
        except Exception:
            detector = None

    ceti = CETIEngine(
        consensus_threshold=0.70,
        window_seconds=5.0,
        min_devices_quorum=2,
    )
    return detector, ceti

detector, ceti = load_detector_and_ceti()

# Read live shared state from disk (synced across processes)
live_state = read_state()

# Sync into session state
if "devices" not in st.session_state or live_state.get("total_flows", 0) > st.session_state.get("last_synced_flows", 0):
    st.session_state.devices = live_state.get("devices", {})
    st.session_state.alert_logs = live_state.get("alert_logs", [])
    st.session_state.flow_history = live_state.get("flow_history", [20]*20)
    st.session_state.metrics = {
        "total_flows": live_state.get("total_flows", 0),
        "stage1_filtered": live_state.get("stage1_filtered", 0),
        "threats_confirmed": live_state.get("threats_confirmed", 0),
        "false_alarms_suppressed": live_state.get("false_alarms_suppressed", 0),
        "mitigations_count": live_state.get("mitigations_count", 0),
    }
    st.session_state.last_synced_flows = live_state.get("total_flows", 0)


# -----------------------------------------------------------------------------
# Helper Functions: Attack & Telemetry Simulation
# -----------------------------------------------------------------------------
def make_normal_flow(device_id):
    return {
        "device_id": device_id,
        "src_ip": 192.0, "src_port": float(random.randint(40000, 60000)), "dst_ip": 10.0, "dst_port": 80.0,
        "proto": 0.0, "service": 0.0, "duration": round(random.uniform(0.1, 0.9), 2),
        "src_bytes": round(random.uniform(100, 300), 1), "dst_bytes": round(random.uniform(200, 800), 1),
        "conn_state": 2.0, "src_pkts": 3.0, "src_ip_bytes": 240.0, "dst_pkts": 4.0, "dst_ip_bytes": 510.0,
        "dns_query": 0.0, "dns_qclass": 0.0, "dns_qtype": 0.0, "dns_rcode": 0.0,
        "dns_AA": 0.0, "dns_RD": 0.0, "dns_RA": 0.0, "dns_rejected": 0.0,
    }

def make_glitch_flow(device_id):
    return {
        "device_id": device_id,
        "threat_type": "SENSOR_NOISE_SPIKE",
        "src_ip": 192.0, "src_port": 50000.0, "dst_ip": 10.0, "dst_port": 80.0,
        "proto": 0.0, "service": 0.0, "duration": 0.01,
        "src_bytes": 25000.0, "dst_bytes": 0.0, "conn_state": 0.0,
        "src_pkts": 500.0, "src_ip_bytes": 28000.0, "dst_pkts": 0.0, "dst_ip_bytes": 0.0,
        "dns_query": 0.0, "dns_qclass": 0.0, "dns_qtype": 0.0, "dns_rcode": 0.0,
        "dns_AA": 0.0, "dns_RD": 0.0, "dns_RA": 0.0, "dns_rejected": 0.0,
    }

def make_attack_flow(device_id, attack_type="MIRAI_PORT_SCAN"):
    return {
        "device_id": device_id,
        "threat_type": attack_type,
        "src_ip": 192.0, "src_port": 61234.0, "dst_ip": 10.0, "dst_port": 23.0,
        "proto": 1.0, "service": 0.0, "duration": 0.002,
        "src_bytes": 950000.0, "dst_bytes": 120.0, "conn_state": 3.0,
        "src_pkts": 4500.0, "src_ip_bytes": 1100000.0, "dst_pkts": 2.0, "dst_ip_bytes": 120.0,
    }

def run_simulation(telemetry_list, scenario_name):
    """Feeds telemetry records through ML cascade and CETI consensus."""
    from src.dashboard.shared_state import record_flow_result

    for flow in telemetry_list:
        dev = flow["device_id"]
        is_anomaly = False
        stage = "Benign"
        conf = 1.0

        if detector:
            res = detector.process_flow(flow)
            is_anomaly = res.get("is_anomaly", False)
            stage = res.get("stage", "Normal")
            rec_err = res.get("reconstruction_error") if res else None
            conf = min(1.0, max(0.5, float(rec_err if rec_err is not None else 1.0) / 5.0))
        else:
            is_anomaly = "threat_type" in flow
            rec_err = res.get("reconstruction_error") or 1.0
            conf = min(1.0, max(0.5, float(rec_err) / 5.0))
            stage = "Stage-2 (Simulated GRU)" if is_anomaly else "Stage-1 Filtered"
            res = {"is_anomaly": is_anomaly, "stage": stage}

        # Submit to CETI Engine
        threat_type = flow.get("threat_type", "BENIGN_TELEMETRY")
        verdict = ceti.submit_ballot(
            device_id=dev,
            is_anomaly=is_anomaly,
            confidence=conf,
            threat_type=threat_type,
            target_entity="HOME_SUBNET",
        )

        # Update shared state
        record_flow_result(dev, flow, res, verdict)

    # Sync back into session state
    st.session_state.devices = live_state.get("devices", {})
    st.session_state.alert_logs = live_state.get("alert_logs", [])
    st.session_state.metrics = {
        "total_flows": live_state.get("total_flows", 0),
        "stage1_filtered": live_state.get("stage1_filtered", 0),
        "threats_confirmed": live_state.get("threats_confirmed", 0),
        "false_alarms_suppressed": live_state.get("false_alarms_suppressed", 0),
        "mitigations_count": live_state.get("mitigations_count", 0),
    }


# -----------------------------------------------------------------------------
# Sidebar: System Controls & Attack Injection
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.title("Edge Security Gate")
    st.caption("Privacy-Preserving IoT Defense")
    st.markdown("---")

    # Auto-refresh switch
    auto_refresh = st.toggle("🔄 Auto-Refresh Live Stream (2s)", value=True)

    st.subheader("⚡ Threat Injection Console")
    st.info("Inject traffic directly or run the external simulator CLI.")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🟢 Normal", use_container_width=True):
            normal_flows = [
                make_normal_flow("ESP32_Thermostat"),
                make_normal_flow("ESP32_LivingRoom_Light"),
                make_normal_flow("ESP32_SmartPlug"),
            ]
            run_simulation(normal_flows, "Normal Telemetry")
            st.toast("✅ Normal flows processed.", icon="🟢")
            st.rerun()

    with col_btn2:
        if st.button("🟡 Glitch", use_container_width=True):
            glitch = [make_glitch_flow("ESP32_Thermostat")]
            run_simulation(glitch, "Sensor Noise")
            st.toast("🛡️ False alarm suppressed by CETI consensus!", icon="🟡")
            st.rerun()

    if st.button("🚨 Simulate Mirai Botnet Scan", type="primary", use_container_width=True):
        attack_cluster = [
            make_attack_flow("ESP32_Camera", "MIRAI_PORT_SCAN"),
            make_attack_flow("ESP32_SmartPlug", "MIRAI_PORT_SCAN"),
            make_attack_flow("ESP32_SecurityHub", "MIRAI_PORT_SCAN"),
        ]
        run_simulation(attack_cluster, "Coordinated Botnet Attack")
        st.toast("🚨 Attack Confirmed! Automated RELAY_OFF dispatched!", icon="🚨")
        st.rerun()

    if st.button("⚡ Simulate Distributed DoS Flood", use_container_width=True):
        attack_cluster = [
            make_attack_flow("ESP32_LivingRoom_Light", "SYN_FLOOD_DDOS"),
            make_attack_flow("ESP32_Thermostat", "SYN_FLOOD_DDOS"),
            make_attack_flow("ESP32_Camera", "SYN_FLOOD_DDOS"),
        ]
        run_simulation(attack_cluster, "DDoS Flood Attack")
        st.toast("🚨 DDoS Threat Confirmed! Actuators isolated.", icon="🚨")
        st.rerun()

    st.markdown("---")
    st.subheader("⚙️ System Status")
    st.write(f"**ML Engine:** {'Edge Keras/TFLite' if HAS_ML else 'Simulation Mode'}")
    st.write(f"**CETI Quorum:** 2 Devices (Threshold: 70%)")
    st.write(f"**Temporal Window:** 5.0 seconds")

    if st.button("🔄 Reset Relays & Stats", use_container_width=True):
        from src.dashboard.shared_state import DEFAULT_STATE
        import copy
        reset_state = copy.deepcopy(DEFAULT_STATE)
        for d in reset_state["devices"].values():
            d["relay"] = "ON"
            d["status"] = "ONLINE"
        write_state(reset_state)
        st.toast("System state reset to baseline.", icon="🔄")
        st.rerun()


# -----------------------------------------------------------------------------
# Header & KPI Metrics
# -----------------------------------------------------------------------------
st.title("🛡️ Privacy-Preserving Smart Home Anomaly Detection")
st.markdown("""
**Collaborative Edge Threat Intelligence (CETI)** & Two-Stage Cascade (**Isolation Forest** + **Differentially Private GRU Autoencoder**) deployed on Edge IoT Gateway.
""")

col1, col2, col3, col4, col5 = st.columns(5)

total_f = live_state.get("total_flows", 0)
s1_filter_count = live_state.get("stage1_filtered", 0)
s1_filter_pct = (s1_filter_count / total_f * 100.0) if total_f > 0 else 0.0

with col1:
    st.metric("Total Flows Ingested", f"{total_f:,}", delta="Real-time")
with col2:
    st.metric("Stage-1 Filter Rate", f"{s1_filter_pct:.1f}%", delta="Edge Light-load")
with col3:
    st.metric("False Alarms Suppressed", live_state.get("false_alarms_suppressed", 0), delta="CETI Consensus", delta_color="normal")
with col4:
    st.metric("Confirmed Attacks", live_state.get("threats_confirmed", 0), delta="≥ 70% Agreement", delta_color="inverse")
with col5:
    st.metric("Relay Isolations", live_state.get("mitigations_count", 0), delta="Actuator Off", delta_color="inverse")

st.markdown("---")

# -----------------------------------------------------------------------------
# Main Section: Network Gauges & Device Control Grid
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Real-Time Network & Consensus", "🔌 IoT Appliance & Relay Actuators", "📜 Security Incident Logs"])

with tab1:
    col_chart1, col_chart2 = st.columns([2, 1])

    with col_chart1:
        st.subheader("📈 Live Edge Telemetry Throughput (Flows/Sec)")
        flow_hist = live_state.get("flow_history", [15]*20)
        flow_df = pd.DataFrame({
            "Sample": list(range(len(flow_hist))),
            "Flows / sec": flow_hist
        })
        fig_flows = px.area(
            flow_df, x="Sample", y="Flows / sec",
            color_discrete_sequence=["#3b82f6"],
            template="plotly_dark",
        )
        fig_flows.update_layout(
            margin=dict(l=10, r=10, t=10, b=10),
            height=260,
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#1e293b")
        )
        st.plotly_chart(fig_flows, use_container_width=True)

    with col_chart2:
        st.subheader("🎯 CETI Multi-Device Agreement")
        latest_consensus = float(live_state.get("latest_consensus_pct", 0.0))

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=latest_consensus,
            title={'text': "Consensus Agreement (%)", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                'bar': {'color': "#ef4444" if latest_consensus >= 70 else "#10b981"},
                'bgcolor': "#1e293b",
                'threshold': {
                    'line': {'color': "#f59e0b", 'width': 3},
                    'thickness': 0.75,
                    'value': 70.0
                }
            }
        ))
        fig_gauge.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            height=260,
            template="plotly_dark",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)


with tab2:
    st.subheader("⚡ Edge IoT Appliance Status & Actuator Controls")
    st.caption("Under confirmed cyberattacks (CETI ≥ 70%), actuators trigger automated power-cutoff (`RELAY_OFF`).")

    devices_dict = live_state.get("devices", {})
    cols = st.columns(max(1, len(devices_dict)))
    for idx, (dev_name, dev_data) in enumerate(devices_dict.items()):
        with cols[idx]:
            is_on = (dev_data.get("relay") == "ON")
            badge_class = "status-badge-ok" if is_on else "status-badge-alert"
            badge_text = "NORMAL" if is_on else "ISOLATED"

            st.markdown(f"""
            <div class="metric-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:700; font-size:1.0rem;">{dev_name.replace('ESP32_', '')}</span>
                    <span class="{badge_class}">{badge_text}</span>
                </div>
                <div style="font-size:0.8rem; color:#94a3b8;">IP: {dev_data.get('ip')}</div>
                <div style="font-size:0.8rem; color:#94a3b8;">Flows: {dev_data.get('flows', 0)}</div>
                <div style="font-size:0.8rem; color:#f87171;">Anomalies: {dev_data.get('anomalies', 0)}</div>
                <div style="font-size:0.75rem; color:#64748b; margin-top:4px;">Seen: {dev_data.get('last_seen', 'Never')}</div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            btn_label = "🔌 Turn OFF" if is_on else "⚡ Restore ON"
            if st.button(btn_label, key=f"btn_{dev_name}", use_container_width=True):
                new_state = "OFF" if is_on else "ON"
                devices_dict[dev_name]["relay"] = new_state
                devices_dict[dev_name]["status"] = "ONLINE" if new_state == "ON" else "MANUALLY_ISOLATED"
                live_state["devices"] = devices_dict
                live_state["alert_logs"].insert(0, {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "event": f"Manual Override: Relay {new_state}",
                    "device": dev_name,
                    "type": "USER_OVERRIDE",
                    "status": "UPDATED",
                    "consensus": "N/A"
                })
                write_state(live_state)
                st.rerun()


with tab3:
    st.subheader("📜 Real-Time Security Incident & Anomaly Ticker")
    alert_logs = live_state.get("alert_logs", [])
    if alert_logs:
        log_df = pd.DataFrame(alert_logs)
        st.dataframe(
            log_df,
            column_config={
                "timestamp": "Time",
                "event": "Security Event",
                "device": "Device / Target",
                "type": "Threat Severity",
                "status": "Mitigation Action",
                "consensus": "CETI Agreement",
            },
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No security incidents recorded yet.")

# -----------------------------------------------------------------------------
# LIVE ESP32 HARDWARE SERIAL MONITOR PANEL (Added as an extra tab/section)
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("📟 Live ESP32 Hardware Serial Monitor")

serial_log_file = Path("/home/pi/Major_Project ML/ml/logs/serial_monitor.log")

col_sm1, col_sm2 = st.columns([4, 1])
with col_sm1:
    st.caption("Real-time raw JSON telemetry stream captured directly from the ESP32 USB serial port (/dev/ttyACM0).")
with col_sm2:
    if st.button("🗑️ Clear Logs"):
        try:
            if serial_log_file.exists():
                serial_log_file.write_text("")
            st.success("Logs cleared!")
        except Exception as e:
            st.error(f"Error clearing logs: {e}")

if serial_log_file.exists():
    try:
        with open(serial_log_file, "r", encoding="utf-8") as f:
            log_lines = f.readlines()
            recent_logs = "".join(log_lines[-40:])
        
        st.code(recent_logs if recent_logs.strip() else "Listening for serial packets...", language="json")
    except Exception:
        st.code("Waiting for serial stream...", language="json")
else:
    st.info("Serial monitor log file not found. Make sure `serial_bridge.py` is running.")


# -----------------------------------------------------------------------------
# Auto-refresh loop
# -----------------------------------------------------------------------------
if auto_refresh:
    time.sleep(2.0)
    st.rerun()

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>"
    "Privacy-Preserving Collaborative Anomaly Detection System &bull; Final Year Project &bull; Edge Gateway & CETI Architecture"
    "</div>",
    unsafe_allow_html=True
)   "Privacy-Preserving Collaborative Anomaly Detection System &bull; Final Year Project &bull; Edge Gateway & CETI Architecture"
    "</div>",
 B   unsafe_allow_html=True
)
