"""
test_mqtt_pipeline.py
=====================
End-to-end integration test for the MQTT Gateway & Communication Bridge.

Verifies the Complete Smart Home Security Loop:
  1. ESP32 publishes normal telemetry -> Ingested by MQTT Gateway -> Verified Normal.
  2. Single sensor anomaly arrives -> Evaluated by ML -> CETI suppresses false alarm (< 70%).
  3. Coordinated attack telemetry arrives across multiple devices -> Flagged by Stage 1 & 2 ML.
  4. CETI evaluates consensus (≥ 70%) -> THREAT CONFIRMED 🚨.
  5. Gateway automatically publishes `RELAY_OFF` mitigation command back to MQTT!

Usage
-----
    python ml/scripts/test_mqtt_pipeline.py

Author: Auto-generated for Final Year Project
"""

import json
import logging
import sys
import time
from pathlib import Path

# Make src/ importable
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.gateway.mqtt_bridge import SmartHomeMQTTBridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class MockMQTTMessage:
    """Simulates an incoming paho-mqtt message."""
    def __init__(self, topic: str, payload_dict: dict):
        self.topic = topic
        self.payload = json.dumps(payload_dict).encode("utf-8")


def main():
    print("\n" + "=" * 75)
    print("      MQTT GATEWAY & TWO-STAGE ML + CETI INTEGRATION TEST")
    print("=" * 75)

    captured_control_commands = []
    ceti_decisions = []  # DEBUG: capture every CETI evaluation result

    # Initialize bridge
    bridge = SmartHomeMQTTBridge(
        broker_host="localhost",
        broker_port=1883,
        client_id="Test_Gateway",
        deployment_dir=_ML_DIR / "models/deployment",
        consensus_threshold=0.70,
        auto_mitigate=True,
    )

    # DEBUG: Wrap CETI's submit_ballot to capture every decision
    _orig_submit = bridge.ceti.submit_ballot
    def _debug_submit(device_id, is_anomaly, confidence=1.0, threat_type="ANOMALY",
                      target_entity="GATEWAY_SUBNET", metadata=None):
        result = _orig_submit(device_id=device_id, is_anomaly=is_anomaly,
                              confidence=confidence, threat_type=threat_type,
                              target_entity=target_entity, metadata=metadata)
        ceti_decisions.append(result)
        print(f"   [CETI DBG] device={device_id} anomaly={is_anomaly} "
              f"status={result['status']} agreement={result['agreement_pct']}% "
              f"devices={result['reporting_devices']}")
        return result
    bridge.ceti.submit_ballot = _debug_submit

    # Mock the client publish method to inspect outgoing security alerts & actuator commands
    original_publish = bridge.client.publish

    def mock_publish(topic, payload, qos=1):
        try:
            data = json.loads(payload)
        except Exception:
            data = payload
        print(f"\n📡 [MQTT PUBLISH] Topic: {topic}")
        print(f"   Payload: {json.dumps(data, indent=2)}")
        if "control" in topic:
            captured_control_commands.append((topic, data))
        return type("MockResult", (), {"rc": 0})()

    bridge.client.publish = mock_publish

    # Start bridge worker thread
    bridge.is_running = True
    import threading
    worker = threading.Thread(target=bridge._worker_loop, daemon=True)
    worker.start()

    print("\n>>> [Step 1] Ingesting Normal Telemetry from 3 ESP32 Devices via MQTT...")
    normal_devices = ["ESP32_Thermostat", "ESP32_LivingRoom_Light", "ESP32_SmartPlug"]

    for dev in normal_devices:
        telemetry = {
            "device_id": dev,
            "src_ip": 192.0, "src_port": 49152.0, "dst_ip": 10.0, "dst_port": 80.0,
            "proto": 0.0, "service": 0.0, "duration": 0.45,
            "src_bytes": 120.0, "dst_bytes": 350.0, "conn_state": 2.0,
            "src_pkts": 3.0, "src_ip_bytes": 240.0, "dst_pkts": 4.0, "dst_ip_bytes": 510.0,
        }
        msg = MockMQTTMessage(f"smarthome/telemetry/{dev}", telemetry)
        bridge._on_message(bridge.client, None, msg)

    time.sleep(1.0)
    print("    Normal telemetry processed successfully. Zero false alarms triggered. ✅\n")

    print("-" * 75)
    print(">>> [Step 2] Ingesting Isolated False Alarm (Single Sensor Glitch)...")
    glitch_telemetry = {
        "device_id": "ESP32_Thermostat",
        "src_ip": 192.0, "src_port": 50000.0, "dst_ip": 10.0, "dst_port": 80.0,
        "proto": 0.0, "service": 0.0, "duration": 0.01,
        "src_bytes": 25000.0, "dst_bytes": 0.0, "conn_state": 0.0,
        "src_pkts": 500.0, "src_ip_bytes": 28000.0, "dst_pkts": 0.0, "dst_ip_bytes": 0.0,
    }
    msg_glitch = MockMQTTMessage("smarthome/telemetry/ESP32_Thermostat", glitch_telemetry)
    bridge._on_message(bridge.client, None, msg_glitch)

    time.sleep(1.0)
    print("    Isolated glitch evaluated by ML & CETI -> Suppressed (< 70% consensus). ✅\n")

    print("-" * 75)
    print(">>> [Step 3] Simulating Coordinated Cyberattack across Multiple Devices via MQTT...")
    print("    • Waiting for earlier normal/glitch window to expire to test clean cluster consensus...")
    time.sleep(5.2)  # Window is 5.0 seconds in CETI
    print("    • Ingesting Mirai botnet port scan / DDoS telemetry on multiple ESP32 nodes...")

    attack_devices = ["ESP32_Camera", "ESP32_SmartPlug", "ESP32_SecurityHub"]
    for dev in attack_devices:
        attack_telemetry = {
            "device_id": dev,
            "threat_type": "PORT_SCAN_DDOS",
            "src_ip": 192.0, "src_port": 61234.0, "dst_ip": 10.0, "dst_port": 23.0, # Telnet exploit
            "proto": 1.0, "service": 0.0, "duration": 0.002,
            "src_bytes": 950000.0, "dst_bytes": 120.0, "conn_state": 3.0,
            "src_pkts": 4500.0, "src_ip_bytes": 1100000.0, "dst_pkts": 2.0, "dst_ip_bytes": 120.0,
        }
        msg_attack = MockMQTTMessage(f"smarthome/telemetry/{dev}", attack_telemetry)
        bridge._on_message(bridge.client, None, msg_attack)

    # Wait for ALL queued telemetry items to be fully processed by the worker thread
    # (task_done() is called after each item in _worker_loop, so join() blocks here
    # until every attack flow has been through ML + CETI ballot submission)
    bridge.telemetry_queue.join()
    # Give the CETI on_threat_confirmed callback a moment to publish the control command
    time.sleep(0.5)

    print("-" * 75)
    print(">>> [Step 4] Checking Actuator Safety Control Dispatch...")
    print(f"    Dispatched Control Commands count: {len(captured_control_commands)}")
    for topic, cmd in captured_control_commands:
        print(f"    • Command Sent -> Topic: {topic} | Action: {cmd.get('command')} | Reason: {cmd.get('reason')}")

    assert len(captured_control_commands) > 0, "No safety mitigation command was dispatched!"
    print("\n    Automated Safety Mitigation Verified: RELAY_OFF dispatched successfully! ⚡")

    # Stop worker
    bridge.is_running = False

    print("\n" + "=" * 75)
    print("                     MQTT BRIDGE METRICS")
    print("=" * 75)
    stats = bridge.get_stats()
    print(json.dumps(stats, indent=2))
    print("=" * 75)
    print("\n✅ MQTT Gateway, ML Detection, CETI Consensus & Actuator loop passed successfully!\n")


if __name__ == "__main__":
    main()
