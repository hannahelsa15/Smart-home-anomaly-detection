"""
run_inference.py
================
Real-time streaming inference runner for local PC simulation and Raspberry Pi deployment.

Features
--------
  1. Simulates real-time network flow arrival (streaming packet-by-packet or flow-by-flow).
  2. Runs two-stage edge detection (Isolation Forest pre-filter + TFLite GRU Autoencoder).
  3. Formatted live terminal alerts with color-coded severity.
  4. Appends all real-time security alerts to `ml/logs/live_alerts.jsonl`.
  5. Computes live edge throughput and latency statistics.

Usage
-----
    # Run in simulation mode (generates continuous live smart home traffic)
    python ml/scripts/run_inference.py --mode simulation --max-flows 100 --delay 0.02

    # Run on a CSV dataset file
    python ml/scripts/run_inference.py --mode csv --csv-path ml/data/splits/X_test.npy

Author: Auto-generated for Final Year Project
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Generator

import numpy as np

# Make src/ importable
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.inference.detector import EdgeAnomalyDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run real-time edge anomaly detection pipeline."
    )
    p.add_argument(
        "--deployment-dir",
        default="models/deployment",
        help="Directory containing exported TFLite models and scaler.",
    )
    p.add_argument(
        "--mode",
        choices=["simulation", "csv"],
        default="simulation",
        help="Input mode: 'simulation' (live streaming generator) or 'csv'.",
    )
    p.add_argument(
        "--csv-path",
        default="",
        help="Path to CSV or NPY file to stream from (used when --mode csv).",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.01,
        help="Simulated inter-arrival time between flows in seconds (default: 0.01s).",
    )
    p.add_argument(
        "--max-flows",
        type=int,
        default=60,
        help="Maximum number of flows to process before exiting (0 for infinite).",
    )
    p.add_argument(
        "--alerts-log",
        default="logs/live_alerts.jsonl",
        help="File path to append detected anomaly alerts.",
    )
    return p.parse_args()


def simulate_smart_home_traffic(
    feature_columns: list[str],
    max_flows: int,
) -> Generator[Dict[str, float], None, None]:
    """
    Simulates a continuous stream of IoT smart home traffic:
    Mostly normal device flows with periodic injection of network attacks
    (DDoS bursts, port scanning, unauthorized exfiltration).
    """
    rng = np.random.default_rng(42)
    count = 0

    while True:
        count += 1
        if max_flows > 0 and count > max_flows:
            break

        # Every ~10th packet is an anomalous spike/scan
        is_attack = (count % 10 == 0 or count % 27 == 0)

        flow = {}
        for col in feature_columns:
            if is_attack:
                # Attack signature: high volume, short duration or anomalous state
                if "bytes" in col or "pkts" in col:
                    val = float(rng.normal(loc=12.0, scale=3.0))
                else:
                    val = float(rng.normal(loc=6.0, scale=2.0))
            else:
                # Normal smart home flow: typical low-rate sensor communications
                val = float(rng.normal(loc=0.0, scale=0.8))

            flow[col] = val

        yield flow


def main() -> None:
    args = parse_args()

    deployment_dir = _ML_DIR / args.deployment_dir
    alerts_log_path = _ML_DIR / args.alerts_log
    alerts_log_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("      REAL-TIME EDGE ANOMALY DETECTION PIPELINE (Raspberry Pi)")
    print("=" * 70)
    print(f"Deployment Directory : {deployment_dir}")
    print(f"Streaming Mode       : {args.mode}")
    print(f"Alerts Log File      : {alerts_log_path}")
    print("=" * 70 + "\n")

    detector = EdgeAnomalyDetector(deployment_dir=deployment_dir, use_quantized=True)

    print("-" * 70)
    print(f"{'TIME':<10} {'FLOW ID':<8} {'STATUS':<12} {'STAGE':<25} {'LATENCY':<10}")
    print("-" * 70)

    flow_stream = simulate_smart_home_traffic(detector.feature_columns, args.max_flows)

    try:
        for raw_flow in flow_stream:
            # Process flow through two-stage edge pipeline
            result = detector.process_flow(raw_flow)
            flow_time = time.strftime("%H:%M:%S")

            # Format status output
            if result["is_anomaly"]:
                status_str = "🚨 ANOMALY"
                # Log alert to alerts.jsonl
                alert_entry = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    **result,
                }
                with open(alerts_log_path, "a") as f:
                    f.write(json.dumps(alert_entry) + "\n")
            else:
                status_str = "✅ NORMAL"

            print(
                f"{flow_time:<10} "
                f"#{result['flow_id']:<7} "
                f"{status_str:<12} "
                f"{result['stage']:<25} "
                f"{result['latency_ms']:>6.3f} ms"
            )

            if args.delay > 0:
                time.sleep(args.delay)

    except KeyboardInterrupt:
        print("\n\nDetection stopped by user.")

    # Print final summary statistics
    stats = detector.get_stats()
    print("\n" + "=" * 70)
    print("                   LIVE DETECTION SUMMARY")
    print("=" * 70)
    print(f"Total Flows Processed      : {stats['total_flows_processed']:,}")
    print(f"Stage 1 Filtered (Normal)  : {stats['stage1_filtered_flows']:,} ({stats['stage1_filter_ratio_pct']}%)")
    print(f"Anomalies Confirmed 🚨     : {stats['anomalies_detected']:,}")
    print(f"Saved Alerts Log           : {alerts_log_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
