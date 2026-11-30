"""
mqtt_bridge.py
==============
MQTT Gateway & Communication Bridge for Smart Home Edge Deployment.

Architecture
------------
  [ ESP32 Devices / Sensors ]
              │
              ▼  (MQTT Pub: smarthome/telemetry/<device_id>)
  ┌─────────────────────────────────────────────────────────────┐
  │                 SmartHomeMQTTBridge                         │
  │                                                             │
  │   1. Telemetry Ingestion -> Feature Preprocessing           │
  │   2. Two-Stage Detection: IF (Stage 1) -> GRU (Stage 2)     │
  │   3. CETI Multi-Device Consensus Evaluation (≥ 70%)         │
  │                                                             │
  │   • If Threat Confirmed:                                    │
  │       a) Publish to `smarthome/alerts`                      │
  │       b) Publish to `smarthome/control/<device_id>`         │
  │          (e.g., {"command": "RELAY_OFF"})                   │
  └─────────────────────────────────────────────────────────────┘
              │
              ├──────► Dashboard & Mobile App (smarthome/alerts)
              └──────► ESP32 Relay Actuators (smarthome/control/#)

Author: Auto-generated for Final Year Project
"""

import json
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Union
from pathlib import Path

import paho.mqtt.client as mqtt

from src.inference.detector import EdgeAnomalyDetector
from src.consensus.ceti_engine import CETIEngine

logger = logging.getLogger(__name__)


class SmartHomeMQTTBridge:
    """
    MQTT Communication Bridge connecting IoT telemetry to edge ML and CETI consensus.

    Parameters
    ----------
    broker_host    : MQTT broker hostname/IP (default: 'localhost').
    broker_port    : MQTT broker port (default: 1883).
    client_id      : MQTT client identifier for the edge gateway.
    deployment_dir : Path to the exported model artifacts.
    use_quantized  : Use INT8 quantized TFLite model.
    """

    # MQTT Topic Namespaces
    TOPIC_TELEMETRY = "smarthome/telemetry/+"
    TOPIC_STATUS    = "smarthome/status/+"
    TOPIC_ALERTS    = "smarthome/alerts"
    TOPIC_CONTROL   = "smarthome/control/{device_id}"

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        client_id: str = "RPi_Security_Gateway",
        deployment_dir: Union[str, Path] = "ml/models/deployment",
        use_quantized: bool = True,
        consensus_threshold: float = 0.70,
        auto_mitigate: bool = True,
    ):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client_id = client_id
        self.auto_mitigate = auto_mitigate

        # 1. Initialize Edge Machine Learning Detector (IF + TFLite GRU)
        logger.info("Initializing Edge ML Anomaly Detector...")
        self.detector = EdgeAnomalyDetector(
            deployment_dir=deployment_dir,
            use_quantized=use_quantized,
        )

        # 2. Initialize CETI Consensus Engine (≥ 70% threshold)
        logger.info("Initializing CETI Consensus Engine (threshold=%.1f%%)...", consensus_threshold * 100)
        self.ceti = CETIEngine(
            consensus_threshold=consensus_threshold,
            window_seconds=5.0,
            min_devices_quorum=2,
            on_threat_confirmed=self._handle_confirmed_threat,
        )

        # 3. Setup MQTT Client (supports paho-mqtt v2 and v1)
        try:
            self.client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=client_id,
            )
        except AttributeError:
            self.client = mqtt.Client(client_id=client_id)

        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect

        # Threading and metrics
        self.is_running = False
        self.telemetry_queue: queue.Queue = queue.Queue(maxsize=1000)
        self.worker_thread: Optional[threading.Thread] = None

        # Statistics
        self.stats = {
            "messages_received": 0,
            "flows_analyzed": 0,
            "anomalies_flagged": 0,
            "threats_confirmed": 0,
            "mitigations_dispatched": 0,
        }

    # ═════════════════════════════════════════════════════════════════════════
    # MQTT Lifecycle Callbacks
    # ═════════════════════════════════════════════════════════════════════════

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        """Callback triggered when connected to the broker."""
        rc_code = rc if isinstance(rc, int) else rc.value
        if rc_code == 0:
            logger.info("Connected to MQTT Broker (%s:%d)", self.broker_host, self.broker_port)
            # Subscribe to telemetry from all ESP32 smart home devices
            client.subscribe(self.TOPIC_TELEMETRY, qos=1)
            client.subscribe(self.TOPIC_STATUS, qos=1)
            logger.info("Subscribed to %s and %s", self.TOPIC_TELEMETRY, self.TOPIC_STATUS)
        else:
            logger.error("Failed to connect to MQTT broker, return code: %d", rc_code)

    def _on_disconnect(self, client, userdata, disconnect_flags, rc, properties=None):
        logger.warning("Disconnected from MQTT Broker (rc=%s)", str(rc))

    def _on_message(self, client, userdata, msg):
        """Callback triggered when a message arrives on a subscribed topic."""
        self.stats["messages_received"] += 1
        topic = msg.topic
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception as e:
            logger.warning("Invalid JSON payload on topic %s: %s", topic, e)
            return

        # Queue telemetry for asynchronous processing without blocking MQTT network loop
        if "telemetry" in topic:
            device_id = topic.split("/")[-1]
            payload["_device_id"] = device_id
            payload["_topic"] = topic
            try:
                self.telemetry_queue.put_nowait(payload)
            except queue.Full:
                logger.warning("Telemetry queue is full; dropping flow record.")

    # ═════════════════════════════════════════════════════════════════════════
    # Asynchronous Telemetry Processing Pipeline
    # ═════════════════════════════════════════════════════════════════════════

    def _worker_loop(self):
        """Worker thread that continuously pulls flows, runs ML, and invokes CETI."""
        logger.info("MQTT Telemetry processing worker thread started.")
        while self.is_running:
            try:
                flow = self.telemetry_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            device_id = flow.get("_device_id", "unknown_device")
            self.stats["flows_analyzed"] += 1

            # 1. Process flow through Two-Stage Cascaded ML Detector
            ml_result = self.detector.process_flow(flow)

            # 2. If anomaly is detected, submit a ballot to CETI Consensus
            if ml_result["is_anomaly"]:
                self.stats["anomalies_flagged"] += 1
                threat_type = flow.get("threat_type", "SUSPICIOUS_NETWORK_SURGE")
                confidence = float(ml_result.get("reconstruction_error", 1.0) or 1.0)
                # Normalize confidence to 0.5 - 1.0 range
                confidence_norm = min(1.0, max(0.5, confidence / 5.0))

                logger.warning(
                    "[ML ALERT] Device %s flagged anomaly (%s, score=%.4f)",
                    device_id, ml_result["stage"], ml_result.get("if_score", 0.0)
                )

                # Submit to CETI Engine
                ceti_res = self.ceti.submit_ballot(
                    device_id=device_id,
                    is_anomaly=True,
                    confidence=confidence_norm,
                    threat_type=threat_type,
                    target_entity="HOME_SUBNET",
                    metadata=ml_result,
                )
            else:
                # Submit normal ballot to prevent stale consensus
                ceti_res = self.ceti.submit_ballot(
                    device_id=device_id,
                    is_anomaly=False,
                    confidence=1.0,
                    target_entity="HOME_SUBNET",
                )

            # Update shared dashboard state so UI updates in real-time
            try:
                from src.dashboard.shared_state import record_flow_result
                record_flow_result(device_id, flow, ml_result, ceti_res)
            except Exception:
                pass

            self.telemetry_queue.task_done()

    # ═════════════════════════════════════════════════════════════════════════
    # Threat Confirmation & Safety Actuation
    # ═════════════════════════════════════════════════════════════════════════

    def _handle_confirmed_threat(self, ceti_alert: Dict[str, Any]):
        """Triggered automatically when CETI reaches consensus agreement (≥ 70%)."""
        self.stats["threats_confirmed"] += 1
        logger.critical(
            "🚨 [CETI THREAT CONFIRMED] Agreement: %.1f%% across %d devices! Primary Threat: %s",
            ceti_alert["agreement_pct"], ceti_alert["reporting_devices"], ceti_alert["primary_threat_type"]
        )

        # 1. Publish critical security alert to Dashboard / Mobile App
        alert_payload = {
            "type": "CONFIRMED_THREAT_ALERT",
            "threat_level": "CRITICAL",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **ceti_alert,
        }
        self.publish(self.TOPIC_ALERTS, alert_payload, qos=2)

        # 2. Automated Safety Mitigation (Device Control)
        if self.auto_mitigate:
            # Send control command to isolate or power off suspicious devices
            for dev_id, vote_info in ceti_alert.get("device_votes", {}).items():
                if vote_info.get("is_anomaly", False):
                    control_topic = self.TOPIC_CONTROL.format(device_id=dev_id)
                    control_cmd = {
                        "command": "RELAY_OFF",
                        "reason": "CETI_SECURITY_MITIGATION",
                        "target_device": dev_id,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    self.publish(control_topic, control_cmd, qos=2)
                    self.stats["mitigations_dispatched"] += 1
                    logger.info("Dispatched safety actuator command to %s -> RELAY_OFF", control_topic)

    # ═════════════════════════════════════════════════════════════════════════
    # Publishing API & Management
    # ═════════════════════════════════════════════════════════════════════════

    def publish(self, topic: str, payload: Union[dict, str], qos: int = 1):
        """Publishes a JSON or string message to the MQTT broker."""
        msg_str = json.dumps(payload) if isinstance(payload, dict) else str(payload)
        self.client.publish(topic, msg_str, qos=qos)

    def start(self, non_blocking: bool = True):
        """Starts the MQTT network loop and the telemetry worker thread."""
        logger.info("Connecting MQTT Bridge to %s:%d...", self.broker_host, self.broker_port)
        self.is_running = True

        # Start worker thread
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

        # Connect and start network loop
        self.client.connect(self.broker_host, self.broker_port, keepalive=60)
        if non_blocking:
            self.client.loop_start()
        else:
            self.client.loop_forever()

    def stop(self):
        """Stops the bridge cleanly."""
        logger.info("Stopping SmartHomeMQTTBridge...")
        self.is_running = False
        self.client.loop_stop()
        self.client.disconnect()
        if self.worker_thread is not None:
            self.worker_thread.join(timeout=2.0)
        logger.info("SmartHomeMQTTBridge stopped.")

    def get_stats(self) -> Dict[str, Any]:
        """Returns bridge throughput and security stats."""
        ceti_stats = self.ceti.get_stats()
        return {
            "bridge": self.stats,
            "ceti_consensus": ceti_stats,
            "ml_detector": self.detector.get_stats(),
        }
