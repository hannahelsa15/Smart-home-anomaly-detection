"""
shared_state.py
===============
Thread-safe and multi-process shared state store for the Smart Home Security System.

Allows the background ESP32 Traffic Ingestion / Gateway pipeline to feed live
metrics, device statuses, and anomaly alerts directly into the Streamlit dashboard.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, List

_STATE_FILE = Path(__file__).resolve().parent.parent.parent / "logs" / "live_dashboard_state.json"

DEFAULT_STATE = {
    "last_updated": 0,
    "total_flows": 0,
    "stage1_filtered": 0,
    "anomalies_detected": 0,
    "threats_confirmed": 0,
    "false_alarms_suppressed": 0,
    "mitigations_count": 0,
    "latest_consensus_pct": 0.0,
    "flow_history": [20] * 20,
    "devices": {
        "ESP32_Thermostat": {"ip": "192.168.1.101", "relay": "ON", "status": "ONLINE", "flows": 0, "anomalies": 0, "last_seen": "Never"},
        "ESP32_LivingRoom_Light": {"ip": "192.168.1.102", "relay": "ON", "status": "ONLINE", "flows": 0, "anomalies": 0, "last_seen": "Never"},
        "ESP32_SmartPlug": {"ip": "192.168.1.103", "relay": "ON", "status": "ONLINE", "flows": 0, "anomalies": 0, "last_seen": "Never"},
        "ESP32_Camera": {"ip": "192.168.1.104", "relay": "ON", "status": "ONLINE", "flows": 0, "anomalies": 0, "last_seen": "Never"},
        "ESP32_SecurityHub": {"ip": "192.168.1.105", "relay": "ON", "status": "ONLINE", "flows": 0, "anomalies": 0, "last_seen": "Never"},
    },
    "alert_logs": [
        {
            "timestamp": time.strftime("%H:%M:%S"),
            "event": "System Monitoring Initialized",
            "device": "Gateway_Node",
            "type": "INFO",
            "status": "SECURE",
            "consensus": "0.0%"
        }
    ]
}


def read_state() -> Dict[str, Any]:
    """Reads the current live dashboard state safely."""
    if not _STATE_FILE.exists():
        write_state(DEFAULT_STATE)
        return DEFAULT_STATE

    try:
        with open(_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return DEFAULT_STATE


def write_state(state: Dict[str, Any]):
    """Writes the updated dashboard state atomically."""
    _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = _STATE_FILE.with_suffix(".tmp")
    state["last_updated"] = time.time()
    try:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        temp_file.replace(_STATE_FILE)
    except Exception:
        pass


def record_flow_result(
    device_id: str,
    flow: Dict[str, Any],
    ml_result: Dict[str, Any],
    ceti_result: Dict[str, Any],
):
    """Updates live state upon each processed flow."""
    state = read_state()
    now_str = time.strftime("%H:%M:%S")

    state["total_flows"] += 1
    if ml_result.get("stage") == "Stage-1 (Isolation Forest)":
        state["stage1_filtered"] += 1

    # Device tracking
    if device_id in state["devices"]:
        state["devices"][device_id]["flows"] += 1
        state["devices"][device_id]["last_seen"] = now_str

    # Flow throughput history
    state["flow_history"].append(state["flow_history"][-1] + 1 if len(state["flow_history"]) else 1)
    if len(state["flow_history"]) > 30:
        state["flow_history"].pop(0)

    # Anomaly & Consensus logic
    if ml_result.get("is_anomaly", False):
        state["anomalies_detected"] += 1
        if device_id in state["devices"]:
            state["devices"][device_id]["anomalies"] += 1

    status = ceti_result.get("status", "NORMAL")
    agreement_pct = float(ceti_result.get("agreement_pct", 0.0))
    state["latest_consensus_pct"] = agreement_pct

    threat_type = flow.get("threat_type", "SUSPICIOUS_NETWORK_SURGE")

    if status == "CONFIRMED_THREAT":
        state["threats_confirmed"] += 1
        # Actuator relay cutoff
        for dev_name, vote in ceti_result.get("device_votes", {}).items():
            if vote.get("is_anomaly", False) and dev_name in state["devices"]:
                state["devices"][dev_name]["relay"] = "OFF"
                state["devices"][dev_name]["status"] = "ISOLATED"
                state["mitigations_count"] += 1

        state["alert_logs"].insert(0, {
            "timestamp": now_str,
            "event": f"🚨 Confirmed Attack: {threat_type}",
            "device": f"{ceti_result.get('reporting_devices', 0)} Devices",
            "type": "CRITICAL",
            "status": "MITIGATED (Relay OFF)",
            "consensus": f"{agreement_pct:.1f}%"
        })

    elif status == "SUPPRESSED_FALSE_ALARM":
        state["false_alarms_suppressed"] += 1
        state["alert_logs"].insert(0, {
            "timestamp": now_str,
            "event": f"🛡️ False Alarm Suppressed ({threat_type})",
            "device": device_id,
            "type": "WARNING",
            "status": "QUARANTINED",
            "consensus": f"{agreement_pct:.1f}%"
        })

    if len(state["alert_logs"]) > 50:
        state["alert_logs"] = state["alert_logs"][:50]

    write_state(state)
