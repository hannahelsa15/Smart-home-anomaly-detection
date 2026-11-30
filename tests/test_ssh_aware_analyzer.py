import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src/evaluation/ssh_aware_analyzer.py"

spec = importlib.util.spec_from_file_location("ssh_aware_analyzer", SCRIPT)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


class TestSSHAwareAnalyzer(unittest.TestCase):

    def test_tcp_port_22_detected(self):
        row = {"protocol": "TCP", "src_port": "59666", "dst_port": "22"}
        self.assertTrue(analyzer.is_tcp_ssh(row))

    def test_non_ssh_flow_not_detected(self):
        row = {"protocol": "TCP", "src_port": "50000", "dst_port": "8090"}
        self.assertFalse(analyzer.is_tcp_ssh(row))

    def test_non_tcp_port_22_not_detected(self):
        row = {"protocol": "UDP", "src_port": "50000", "dst_port": "22"}
        self.assertFalse(analyzer.is_tcp_ssh(row))

    def test_trusted_laptop_to_pi_direction(self):
        row = {"src_ip": "laptop", "dst_ip": "pi"}
        self.assertTrue(analyzer.is_trusted_peer(row, "laptop", "pi"))

    def test_trusted_pi_to_laptop_reverse_direction(self):
        row = {"src_ip": "pi", "dst_ip": "laptop"}
        self.assertTrue(analyzer.is_trusted_peer(row, "laptop", "pi"))

    def test_unrelated_peer_not_trusted(self):
        row = {"src_ip": "unknown", "dst_ip": "pi"}
        self.assertFalse(analyzer.is_trusted_peer(row, "laptop", "pi"))

    def test_exact_flow_key(self):
        row = {
            "timestamp": "2026-11-21T00:14:18",
            "src_ip": "laptop",
            "src_port": "59666",
            "dst_ip": "pi",
            "dst_port": "22",
            "protocol": "TCP",
        }
        self.assertEqual(
            analyzer.flow_key(row),
            (
                "2026-11-21T00:14:18",
                "laptop",
                "59666",
                "pi",
                "22",
                "TCP",
            ),
        )

    def test_end_to_end_preserves_original_prediction(self):
        fields = [
            "timestamp", "src_ip", "src_port",
            "dst_ip", "dst_port", "protocol",
        ]

        flow = {
            "timestamp": "2026-11-21T00:14:18",
            "src_ip": "laptop",
            "src_port": "59666",
            "dst_ip": "pi",
            "dst_port": "22",
            "protocol": "TCP",
        }

        prediction = {
            **flow,
            "prediction": "ANOMALY",
            "anomaly_score": "0.25",
            "threshold": "0.20",
        }

        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            flow_file = temp / "flows.csv"
            prediction_file = temp / "results.csv"
            output_dir = temp / "output"

            with flow_file.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerow(flow)

            prediction_fields = fields + [
                "prediction", "anomaly_score", "threshold"
            ]
            with prediction_file.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=prediction_fields)
                writer.writeheader()
                writer.writerow(prediction)

            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--flows", str(flow_file),
                    "--predictions", str(prediction_file),
                    "--output", str(output_dir),
                    "--laptop-ip", "laptop",
                    "--pi-ip", "pi",
                ],
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)

            summary = json.loads(
                (output_dir / "ssh_aware_summary.json").read_text()
            )
            self.assertEqual(summary["total_flows"], 1)
            self.assertEqual(summary["trusted_peer_flow_count"], 1)
            self.assertEqual(summary["trusted_peer_anomaly_count"], 1)
            self.assertEqual(summary["missing_predictions"], 0)

            with (output_dir / "ssh_aware_flow_analysis.csv").open() as f:
                output_row = next(csv.DictReader(f))

            self.assertEqual(
                output_row["ssh_classification"],
                "AUTHORIZED_SSH_CANDIDATE",
            )
            self.assertEqual(output_row["original_prediction"], "ANOMALY")


if __name__ == "__main__":
    unittest.main()
