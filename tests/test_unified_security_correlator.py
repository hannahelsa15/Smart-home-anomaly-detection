import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path("src/evaluation/unified_security_correlator.py")

spec = importlib.util.spec_from_file_location(
    "unified_security_correlator", MODULE_PATH
)
correlator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(correlator)


class TestUnifiedSecurityCorrelator(unittest.TestCase):

    def setUp(self):
        self.timestamp = "2026-11-21T01:00:01+05:30"
        self.window_start = "2026-11-20T19:30:00+00:00"

        self.flow = {
            "timestamp": self.timestamp,
            "src_ip": "192.168.29.63",
            "src_port": "49304",
            "dst_ip": "192.168.29.158",
            "dst_port": "8090",
            "protocol": "tcp"
        }

        self.prediction = {
            **self.flow,
            "capture_index": "376",
            "prediction": "ANOMALY",
            "anomaly_score": "0.24578879",
            "threshold": "0.20720465"
        }

        self.windows = [{
            "window_start_utc": self.window_start,
            "flow_count": "10",
            "unique_source_count": "2",
            "unique_destination_port_count": "5"
        }]

        self.sources = [{
            "src_ip": "192.168.29.63",
            "total_flows": "100",
            "active_windows": "20",
            "peak_flows_in_one_window": "10"
        }]

        self.port_changes = [{
            "previous_window_utc": "2026-11-20T19:29:55+00:00",
            "current_window_utc": self.window_start,
            "change_in_unique_ports": "3",
            "change_direction": "increase"
        }]

        self.behavior_summary = {
            "busy_window_reference_threshold": 8
        }

    def run_correlation(self, prediction=None, predictions=None):
        if predictions is None:
            predictions = [
                prediction if prediction is not None else self.prediction
            ]

        return correlator.correlate(
            [self.flow],
            predictions,
            self.windows,
            self.sources,
            self.port_changes,
            self.behavior_summary
        )

    def test_anomaly_with_all_context_indicators(self):
        rows = self.run_correlation()
        row = rows[0]

        self.assertEqual(row["prediction"], "ANOMALY")
        self.assertEqual(row["correlation_label"], "ANOMALY_WITH_CONTEXT")
        self.assertIn("BUSY_WINDOW", row["context_flags"])
        self.assertIn("HIGH_ACTIVITY_SOURCE", row["context_flags"])
        self.assertIn("SIGNIFICANT_PORT_CHANGE", row["context_flags"])

    def test_normal_status_is_preserved(self):
        prediction = {
            **self.prediction,
            "prediction": "NORMAL",
            "anomaly_score": "0.10"
        }

        row = self.run_correlation(prediction=prediction)[0]

        self.assertEqual(row["prediction"], "NORMAL")
        self.assertEqual(row["correlation_label"], "NORMAL")

    def test_excluded_is_not_scored_or_given_context(self):
        prediction = {
            **self.prediction,
            "prediction": "EXCLUDED",
            "anomaly_score": ""
        }

        row = self.run_correlation(prediction=prediction)[0]

        self.assertEqual(row["prediction"], "EXCLUDED")
        self.assertEqual(row["correlation_label"], "EXCLUDED_NOT_SCORED")
        self.assertEqual(row["context_flags"], "")

    def test_invalid_status_is_preserved(self):
        prediction = {
            **self.prediction,
            "prediction": "INVALID",
            "anomaly_score": ""
        }

        row = self.run_correlation(prediction=prediction)[0]

        self.assertEqual(row["prediction"], "INVALID")
        self.assertEqual(row["correlation_label"], "INVALID")
        self.assertEqual(row["context_flags"], "")

    def test_missing_prediction_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_correlation(predictions=[])

    def test_duplicate_prediction_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_correlation(
                predictions=[self.prediction, self.prediction]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
