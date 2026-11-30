"""
random_traffic_generator.py
===========================
Generates continuous random and dynamic IoT traffic across 5 simulated ESP32 nodes.

Features:
  - Continuously sends randomized traffic over MQTT (smarthome/telemetry/<device_id>).
  - 85% probability: Benign, legitimate smart home socket traffic (normal TCP/UDP telemetry).
  - 10% probability: Transient sensor glitch / noise spike (single device - suppressed by CETI < 70%).
  - 5% probability: Coordinated cyberattack burst (Mirai port scan or DDoS SYN flood across 3+ devices - triggers CETI >= 70%).
  - Runs in real-time, feeding directly into the live Edge Gateway models (Isolation Forest + GRU Autoencoder).
  - Updates display immediately on the Web Security Dashboard.

Usage:
------
    python ml/scripts/random_traffic_generator.py
    python ml/scripts/random_traffic_generator.py --rate 1.5 --devices 5

Author: Auto-generated for Final Year Project
"""

import sys
import time
import random
import logging
import argparse
from pathlib import Path

_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.gateway.esp32_simulator import ESP32FleetSimulator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("TrafficGen")

def main():
    parser = argparse.ArgumentParser(description="Random ESP32 IoT Traffic Generator for Edge Security")
    parser.add_argument("--host", type=str, default="localhost", help="MQTT Broker Host (default: localhost)")
    parser.add_argument("--port", type=int, default=1883, help="MQTT Broker Port (default: 1883)")
    parser.add_argument("--rate", type=float, default=1.5, help="Seconds between telemetry bursts (default: 1.5s)")
    parser.add_argument("--attack-prob", type=float, default=0.15, help="Probability of coordinated attack (default: 0.15)")
    parser.add_argument("--glitch-prob", type=float, default=0.20, help="Probability of single-device glitch (default: 0.20)")
    args = parser.parse_args()

    print("=" * 75)
    print("      CONTINUOUS RANDOM ESP32 TRAFFIC GENERATOR FOR EDGE ML")
    print("=" * 75)
    print(f"  • MQTT Target         : {args.host}:{args.port}")
    print(f"  • Burst Interval      : {args.rate:.1f}s")
    print(f"  • Attack Probability  : {args.attack_prob*100:.0f}% (Triggers CETI >= 70% & Relay Cutoff)")
    print(f"  • Glitch Probability  : {args.glitch_prob*100:.0f}% (Suppressed by CETI Consensus)")
    print(f"  • Normal Probability  : {(1 - args.attack_prob - args.glitch_prob)*100:.0f}% (Stage-1 Filtered)")
    print(f"  • Dashboard URL       : http://localhost:8501")
    print("=" * 75)

    fleet = ESP32FleetSimulator(broker_host=args.host, broker_port=args.port)
    fleet.connect()

    logger.info("Starting real-time random traffic stream into Edge Gateway... (Press Ctrl+C to stop)\n")

    cycle = 0
    try:
        while True:
            cycle += 1
            roll = random.random()

            if roll < args.attack_prob:
                attack_type = random.choice(["mirai", "ddos"])
                logger.warning("⚡ [INJECTING ATTACK] Scenario: %s across multiple nodes!", attack_type.upper())
                fleet.simulate_scenario(attack_type, 1)
            elif roll < (args.attack_prob + args.glitch_prob):
                logger.info("🟡 [INJECTING GLITCH] Transient noise spike on single node...")
                fleet.simulate_scenario("glitch", 1)
            else:
                # Randomize normal traffic flows
                active_devs = random.sample(list(fleet.devices.keys()), k=random.randint(2, 5))
                for dev_id in active_devs:
                    node = fleet.devices[dev_id]
                    flow = node.generate_flow(None)
                    # Add small random jitter to bytes and duration
                    flow["duration"] = round(random.uniform(0.01, 0.45), 3)
                    flow["src_bytes"] = round(random.uniform(20.0, 150.0), 1)
                    flow["dst_bytes"] = round(random.uniform(50.0, 400.0), 1)
                    fleet.stream_telemetry(flow)
                logger.info("🟢 [STREAMING NORMAL] Pushed %d benign flows across fleet.", len(active_devs))

            time.sleep(args.rate)

    except KeyboardInterrupt:
        print("\n[INFO] Random traffic generator stopped by user.")
    finally:
        fleet.disconnect()
        print("[INFO] Simulator disconnected.")

if __name__ == "__main__":
    main()
