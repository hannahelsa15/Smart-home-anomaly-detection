import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.live_security_event_processor import (
    EXPECTED_FIELDS,
    build_event,
    classify_ssh,
    initialize_position,
    process_new_rows,
)


LAPTOP = "2405:201:1004:385d:9035:7bd8:2fd9:1dc6"
PI = "2405:201:1004:385d:ba27:ebff:fea8:d5b9"


def sample_row(index=1, prediction="NORMAL"):
    return {
        "capture_index": str(index),
        "timestamp": "2026-11-21T00:14:18",
        "src_ip": LAPTOP,
        "src_port": "59666",
        "dst_ip": PI,
        "dst_port": "22",
        "protocol": "tcp",
        "traffic_category": "TCP",
        "duration": "1.0",
        "src_bytes": "100",
        "dst_bytes": "200",
        "src_pkts": "2",
        "dst_pkts": "3",
        "prediction": prediction,
        "anomaly_score": "0.25",
        "threshold": "0.20",
        "inference_ms": "1.5",
        "processed_at": "2026-11-21T00:14:19+00:00",
        "error_reason": "",
    }


class LiveEventProcessorTests(unittest.TestCase):

    def test_confirmed_endpoint_ssh_candidate(self):
        self.assertEqual(
            classify_ssh(sample_row(), LAPTOP, PI),
            "AUTHORIZED_SSH_ENDPOINT_CANDIDATE",
        )

    def test_unrelated_ssh_requires_review(self):
        row = sample_row()
        row["src_ip"] = "2001:db8::1"
        self.assertEqual(
            classify_ssh(row, LAPTOP, PI),
            "SSH_REQUIRES_REVIEW",
        )

    def test_non_ssh_flow(self):
        row = sample_row()
        row["dst_port"] = "8090"
        self.assertEqual(classify_ssh(row), "NON_SSH")

    def test_anomaly_prediction_preserved(self):
        event = build_event(sample_row(prediction="ANOMALY"))
        self.assertEqual(event["original_prediction"], "ANOMALY")
        self.assertEqual(event["event_type"], "ANOMALY_DETECTED")

    def test_excluded_is_not_scored(self):
        event = build_event(sample_row(prediction="EXCLUDED"))
        self.assertEqual(event["event_type"], "EXCLUDED_NOT_SCORED")
        self.assertEqual(event["original_prediction"], "EXCLUDED")

    def test_invalid_record_classification(self):
        row = sample_row(prediction="INVALID")
        row["error_reason"] = "Invalid feature"
        self.assertEqual(build_event(row)["event_type"], "INVALID_RECORD")

    def test_first_run_uses_current_end_as_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            with results.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS)
                writer.writeheader()
                writer.writerow(sample_row(1))
                writer.writerow(sample_row(2))

            self.assertEqual(
                initialize_position(results, events, state), 2
            )
            self.assertFalse(events.exists())

    def test_incremental_processing_and_restart_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            with results.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS)
                writer.writeheader()
                writer.writerow(sample_row(1))
                writer.writerow(sample_row(2, "ANOMALY"))

            last = 0
            last, count, malformed = process_new_rows(
                results, events, state, last
            )

            self.assertEqual((last, count, malformed), (2, 2, 0))

            # Re-running must not duplicate the same records.
            last, count, malformed = process_new_rows(
                results, events, state, last
            )
            self.assertEqual((last, count, malformed), (2, 0, 0))

            records = [
                json.loads(line)
                for line in events.read_text().splitlines()
            ]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["original_prediction"], "ANOMALY")

    def test_capture_index_gap_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            with results.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS)
                writer.writeheader()
                writer.writerow(sample_row(2))

            with self.assertRaises(ValueError):
                process_new_rows(results, events, state, 0)


if __name__ == "__main__":
    unittest.main()
