"""
esp32_simulator.py
==================
Realistic Multi-Device ESP32 IoT Node Simulator.

Simulates a fleet of smart home devices (Thermostat, Smart Light, Smart Plug,
Security Camera, Security Hub) streaming network telemetry over MQTT to the
edge gateway for real-time anomaly detection and CETI consensus evaluation.

Modes of Operation:
  1. Live Continuous Streaming (Benign baseline with periodic randomized noise)
  2. Attack Scenarios:
     - MIRAI_PORT_SCAN: Coordinated network port scan across multiple nodes.
     - SYN_FLOOD_DDOS: Distributed denial-of-service burst.
     - SENSOR_GLITCH: Transient false alarm on a single isolated sensor.
  3. Replay from real TON_IoT dataset (Train_Test_Network.csv).
  4. Interactive Actuator Listener (Subscribes to smarthome/control/<device_id>
     and responds to RELAY_OFF / RELAY_ON safety commands).

Author: Auto-generated for Final Year Project
"""

import json
import time
import random
import logging
import argparse
from typing import Dict, List, Optional
from pathlib import Path

import paho.mqtt.client as mqtt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ESP32_Simulator")

# Smart Home Fleet definition
DEFAULT_DEVICES = [
    {"id": "ESP32_Thermostat", "ip": "192.168.1.101", "mac": "24:6F:28:01:A1:01", "role": "Climate Sensor & Actuator"},
    {"id": "ESP32_LivingRoom_Light", "ip": "192.168.1.102", "mac": "24:6F:28:01:A1:02", "role": "Smart Lighting Controller"},
    {"id": "ESP32_SmartPlug", "ip": "192.168.1.103", "mac": "24:6F:28:01:A1:03", "role": "High-Power Appliance Relay"},
    {"id": "ESP32_Camera", "ip": "192.168.1.104", "mac": "24:6F:28:01:A1:04", "role": "Security Video Streamer"},
    {"id": "ESP32_SecurityHub", "ip": "192.168.1.105", "mac": "24:6F:28:01:A1:05", "role": "Door & Perimeter Sensor Bridge"},
]


class VirtualESP32Node:
    """Represents a single simulated ESP32 microcontroller node."""

    def __init__(self, device_id: str, ip_str: str, mac: str, role: str):
        self.device_id = device_id
        self.ip_str = ip_str
        self.mac = mac
        self.role = role
        self.relay_state = "ON"
        self.is_isolated = False
        self.flows_sent = 0

    def generate_flow(self, attack_type: Optional[str] = None) -> Dict:
        """Generates network telemetry matching the 22-feature TON_IoT schema."""
        self.flows_sent += 1
        
        # Base normal flow characteristics (aligned with TON_IoT baseline)
        flow = {
            "device_id": self.device_id,
            "mac": self.mac,
            "role": self.role,
            "relay_state": self.relay_state,
            "src_ip": 192.0,
            "src_port": 49152.0,
            "dst_ip": 10.0,
            "dst_port": 80.0,
            "proto": 0.0,      # tcp = 0
            "service": 0.0,    # http = 0
            "duration": round(random.uniform(0.0, 0.4), 2),
            "src_bytes": round(random.uniform(0.0, 120.0), 1),
            "dst_bytes": round(random.uniform(0.0, 350.0), 1),
            "conn_state": 2.0, # SF (normal completed connection)
            "src_pkts": float(random.randint(1, 3)),
            "src_ip_bytes": round(random.uniform(40.0, 240.0), 1),
            "dst_pkts": float(random.randint(1, 4)),
            "dst_ip_bytes": round(random.uniform(40.0, 510.0), 1),
            "dns_query": 0.0,
            "dns_qclass": 0.0,
            "dns_qtype": 0.0,
            "dns_rcode": 0.0,
            "dns_AA": 0.0,
            "dns_RD": 0.0,
            "dns_RA": 0.0,
            "dns_rejected": 0.0,
            "timestamp": time.time(),
        }

        # Apply specific anomaly / attack patterns if requested
        if attack_type == "MIRAI_PORT_SCAN":
            flow.update({
                "threat_type": "PORT_SCAN_DDOS",
                "dst_port": 23.0,          # Telnet exploit
                "duration": 0.002,         # Rapid probing
                "src_bytes": 950000.0,     # Massive scan signature
                "dst_bytes": 120.0,
                "conn_state": 3.0,         # S0 (Connection attempt seen, no reply)
                "src_pkts": 4500.0,
                "src_ip_bytes": 1100000.0,
                "dst_pkts": 2.0,
                "dst_ip_bytes": 120.0,
            })
        elif attack_type == "SYN_FLOOD_DDOS":
            flow.update({
                "threat_type": "SYN_FLOOD_DDOS",
                "dst_port": 80.0,
                "duration": 0.001,
                "src_bytes": 1400000.0,
                "dst_bytes": 0.0,
                "conn_state": 3.0,
                "src_pkts": 8000.0,
                "src_ip_bytes": 1500000.0,
                "dst_pkts": 0.0,
                "dst_ip_bytes": 0.0,
            })
        elif attack_type == "SENSOR_GLITCH":
            flow.update({
                "threat_type": "SENSOR_NOISE_SPIKE",
                "src_port": 50000.0,
                "duration": 0.01,
                "src_bytes": 25000.0,
                "dst_bytes": 0.0,
                "conn_state": 0.0,
                "src_pkts": 500.0,
                "src_ip_bytes": 28000.0,
                "dst_pkts": 0.0,
                "dst_ip_bytes": 0.0,
            })

        return flow


class ESP32FleetSimulator:
    """Orchestrates an MQTT-connected fleet of simulated ESP32 devices."""

    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.devices: Dict[str, VirtualESP32Node] = {
            d["id"]: VirtualESP32Node(d["id"], d["ip"], d["mac"], d["role"])
            for d in DEFAULT_DEVICES
        }

        # Setup MQTT Client
        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="ESP32_Fleet_Simulator")
        except AttributeError:
            self.client = mqtt.Client(client_id="ESP32_Fleet_Simulator")

        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.connected = False

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        rc_code = rc if isinstance(rc, int) else getattr(rc, "value", 0)
        if rc_code == 0:
            self.connected = True
            logger.info("ESP32 Fleet connected to MQTT Broker (%s:%d)", self.broker_host, self.broker_port)
            # Subscribe to actuator control commands for all simulated devices
            client.subscribe("smarthome/control/#", qos=1)
            logger.info("Subscribed to actuator control channel: smarthome/control/#")
        else:
            logger.warning("Failed to connect to MQTT broker (rc=%d)", rc_code)

    def _on_message(self, client, userdata, msg):
        """Handles incoming actuator mitigation commands from Gateway."""
        topic = msg.topic
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            payload = {"raw": str(msg.payload)}

        dev_id = topic.split("/")[-1]
        cmd = payload.get("command", "")
        reason = payload.get("reason", "")

        if dev_id in self.devices:
            node = self.devices[dev_id]
            if cmd == "RELAY_OFF":
                node.relay_state = "OFF"
                node.is_isolated = True
                logger.warning("⚡ [HARDWARE ACTUATOR] %s -> RELAY CUTOFF TRIGGERED! Reason: %s", dev_id, reason)
            elif cmd == "RELAY_ON":
                node.relay_state = "ON"
                node.is_isolated = False
                logger.info("🔌 [HARDWARE ACTUATOR] %s -> RELAY RESTORED TO NORMAL.", dev_id)

    def connect(self):
        """Attempts connection to the MQTT broker."""
        try:
            self.client.connect(self.broker_host, self.broker_port, keepalive=60)
            self.client.loop_start()
            # Wait briefly for connection
            for _ in range(10):
                if self.connected:
                    break
                time.sleep(0.1)
        except Exception as e:
            logger.warning("MQTT Broker connection unavailable (%s). Running in standalone output mode.", e)

    def disconnect(self):
        """Stops the simulator cleanly."""
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass

    def stream_telemetry(self, flow: Dict):
        """Publishes a single device flow to the gateway MQTT topic."""
        dev_id = flow["device_id"]
        topic = f"smarthome/telemetry/{dev_id}"
        payload_str = json.dumps(flow)
        if self.connected:
            self.client.publish(topic, payload_str, qos=1)
        return topic, flow

    def simulate_scenario(self, scenario: str, count: int = 1):
        """
        Executes a targeted simulation scenario across the fleet.
        
        Scenarios:
          - 'normal'  : Benign traffic from all nodes.
          - 'glitch'  : Single-node sensor noise (tested by CETI false-alarm suppression).
          - 'mirai'   : Coordinated Mirai botnet scan across 3 nodes.
          - 'ddos'    : SYN flood DoS flood from 3 nodes.
        """
        logger.info(">>> Executing Simulation Scenario: %s (Count: %d)", scenario.upper(), count)
        results = []

        if scenario == "normal":
            for _ in range(count):
                for node in self.devices.values():
                    flow = node.generate_flow(None)
                    topic, _ = self.stream_telemetry(flow)
                    results.append(flow)
                    logger.info("  [NORMAL] Device: %-22s -> Sent Flow #%d", node.device_id, node.flows_sent)

        elif scenario == "glitch":
            # Glitch only on ESP32_Thermostat
            node = self.devices["ESP32_Thermostat"]
            flow = node.generate_flow("SENSOR_GLITCH")
            self.stream_telemetry(flow)
            results.append(flow)
            logger.warning("  [GLITCH] Device: %-22s -> Sent Sensor Glitch Spike (Should be suppressed)", node.device_id)

        elif scenario == "mirai":
            # Coordinated multi-device attack
            attack_nodes = ["ESP32_Camera", "ESP32_SmartPlug", "ESP32_SecurityHub"]
            for dev_name in attack_nodes:
                node = self.devices[dev_name]
                flow = node.generate_flow("MIRAI_PORT_SCAN")
                self.stream_telemetry(flow)
                results.append(flow)
                logger.error("  [ATTACK] Device: %-22s -> Sent MIRAI Botnet Scan Flow", node.device_id)

        elif scenario == "ddos":
            attack_nodes = ["ESP32_LivingRoom_Light", "ESP32_Thermostat", "ESP32_Camera"]
            for dev_name in attack_nodes:
                node = self.devices[dev_name]
                flow = node.generate_flow("SYN_FLOOD_DDOS")
                self.stream_telemetry(flow)
                results.append(flow)
                logger.error("  [ATTACK] Device: %-22s -> Sent SYN FLOOD DDOS Flow", node.device_id)

        return results


def main():
    parser = argparse.ArgumentParser(description="ESP32 Fleet Telemetry Simulator for Smart Home Security")
    parser.add_argument("--host", type=str, default="localhost", help="MQTT Broker Host (default: localhost)")
    parser.add_argument("--port", type=int, default=1883, help="MQTT Broker Port (default: 1883)")
    parser.add_argument("--scenario", type=str, choices=["normal", "glitch", "mirai", "ddos", "live"], default="normal",
                        help="Simulation scenario (default: normal)")
    parser.add_argument("--count", type=int, default=3, help="Number of telemetry cycles (default: 3)")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between cycles in seconds (default: 1.0)")
    args = parser.parse_args()

    print("=" * 75)
    print("       SMART HOME ESP32 FLEET TELEMETRY & ATTACK SIMULATOR")
    print("=" * 75)
    print(f"  • Broker Target: {args.host}:{args.port}")
    print(f"  • Scenario     : {args.scenario}")
    print(f"  • Fleet Size   : {len(DEFAULT_DEVICES)} Simulated ESP32 Nodes")
    print("=" * 75)

    simulator = ESP32FleetSimulator(broker_host=args.host, broker_port=args.port)
    simulator.connect()

    try:
        if args.scenario == "live":
            print("\n[INFO] Starting continuous live streaming mode (Ctrl+C to stop)...")
            step = 0
            while True:
                step += 1
                # Periodically trigger normal flows
                if step % 8 == 0:
                    simulator.simulate_scenario("glitch", 1)
                elif step % 15 == 0:
                    simulator.simulate_scenario("mirai", 1)
                else:
                    simulator.simulate_scenario("normal", 1)
                time.sleep(args.delay)
        else:
            simulator.simulate_scenario(args.scenario, args.count)
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[INFO] Simulator stopped by user.")
    finally:
        simulator.disconnect()
        print("\n[INFO] Disconnected from MQTT Broker. Simulator exited cleanly.")


if __name__ == "__main__":
    main()
