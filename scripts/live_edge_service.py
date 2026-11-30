"""
live_edge_service.py
====================
Standalone Edge Gateway Service.
Runs the SmartHomeMQTTBridge listening for live telemetry from ESP32 nodes / simulator,
evaluating Isolation Forest + GRU Autoencoder, computing CETI consensus, and updating
the shared state in real-time.

Usage:
------
    python ml/scripts/live_edge_service.py

Author: Auto-generated for Final Year Project
"""

import sys
import time
import logging
from pathlib import Path

_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.gateway.mqtt_bridge import SmartHomeMQTTBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("LiveEdgeGateway")

def main():
    print("=" * 75)
    print("      LIVE SMART HOME EDGE GATEWAY & CETI INFERENCE SERVICE")
    print("=" * 75)
    print("  • Listening for ESP32 telemetry on: smarthome/telemetry/#")
    print("  • Evaluating Two-Stage Cascade: Stage-1 (IF) -> Stage-2 (GRU Autoencoder)")
    print("  • CETI Collaborative Consensus: Quorum = 2, Threshold = 70.0%")
    print("  • Actuator Safety Mitigation  : Auto RELAY_OFF on confirmed attacks")
    print("=" * 75)

    bridge = SmartHomeMQTTBridge(
        broker_host="localhost",
        broker_port=1883,
        client_id="Live_RPi_Gateway",
        deployment_dir=_ML_DIR / "models" / "deployment",
        consensus_threshold=0.70,
        auto_mitigate=True,
    )

    bridge.start(non_blocking=True)
    logger.info("Edge Gateway is LIVE and actively processing network flows.")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[INFO] Stopping Edge Gateway service...")
        bridge.stop()
        print("[INFO] Gateway stopped cleanly.")

if __name__ == "__main__":
    main()
