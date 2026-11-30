import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.live_security_event_processor_v2 import (
    EXPECTED_FIELDS,
    build_event,
    initialize_position,
    process_new_rows,
    read_header_and_offset,
    scan_latest_complete,
)


def sample_row(index=1, prediction="NORMAL"):
    return {
        "capture_index": str(index),
        "timestamp": "2026-11-21T00:14:18",
        "src_ip": "192.168.29.63",
        "src_port": "50000",
        "dst_ip": "192.168.29.158",
        "dst_port": "8090",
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


def create_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class LiveEventProcessorV2Tests(unittest.TestCase):

    def test_first_run_baselines_only_complete_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            create_csv(results, [sample_row(1), sample_row(2)])
            with results.open("ab") as f:
                f.write(b"3,unfinished")

            index, offset = initialize_position(results, events, state)

            self.assertEqual(index, 2)
            self.assertEqual(offset, scan_latest_complete(results)[1])
            self.assertFalse(events.exists())

    def test_partial_line_waits_for_newline(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            create_csv(results, [sample_row(1)])
            header_offset = read_header_and_offset(results)
            index, offset = scan_latest_complete(results)
            self.assertEqual(index, 1)

            complete_row = next(csv.DictWriter(
                open(temp / "unused.csv", "w", newline=""),
                fieldnames=EXPECTED_FIELDS
            ).writerows([]), None) if False else None

            import io
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=EXPECTED_FIELDS)
            writer.writerow(sample_row(2))
            row_bytes = buffer.getvalue().encode("utf-8")

            with results.open("ab") as f:
                f.write(row_bytes[:-1])

            last, new_offset, count, malformed = process_new_rows(
                results, events, state, index, offset
            )

            self.assertEqual((last, new_offset, count, malformed),
                             (1, offset, 0, 0))
            self.assertFalse(events.exists())

            with results.open("ab") as f:
                f.write(row_bytes[-1:])

            last, new_offset, count, malformed = process_new_rows(
                results, events, state, last, new_offset
            )

            self.assertEqual((last, count, malformed), (2, 1, 0))
            self.assertGreater(new_offset, offset)

    def test_incremental_processing_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            create_csv(results, [sample_row(1), sample_row(2, "ANOMALY")])
            index, offset = initialize_position(
                results, events, state, from_start=True
            )

            index, offset, count, malformed = process_new_rows(
                results, events, state, index, offset
            )
            self.assertEqual((index, count, malformed), (2, 2, 0))

            index, offset, count, malformed = process_new_rows(
                results, events, state, index, offset
            )
            self.assertEqual((index, count, malformed), (2, 0, 0))

            records = [json.loads(x) for x in events.read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["event_type"], "ANOMALY_DETECTED")
            self.assertIn("source_end_offset", records[1])

    def test_recover_event_written_before_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            create_csv(results, [sample_row(1)])
            header_offset = read_header_and_offset(results)
            index, end_offset = scan_latest_complete(results)

            # Simulate an older checkpoint: event was appended,
            # but checkpoint update did not happen.
            state.write_text(json.dumps({
                "last_capture_index": 0,
                "results_offset": header_offset,
                "updated_at": "test",
            }))

            event = build_event(sample_row(1))
            event["source_end_offset"] = end_offset
            events.write_text(json.dumps(event) + "\n")

            recovered_index, recovered_offset = initialize_position(
                results, events, state
            )

            self.assertEqual(recovered_index, 1)
            self.assertEqual(recovered_offset, end_offset)

    def test_truncated_results_file_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            create_csv(results, [sample_row(1)])
            index, offset = initialize_position(
                results, events, state, from_start=True
            )

            results.write_bytes(results.read_bytes()[:10])

            with self.assertRaises(ValueError):
                process_new_rows(results, events, state, index, offset)

    def test_checkpoint_contains_byte_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            results = temp / "results.csv"
            events = temp / "events.jsonl"
            state = temp / "state.json"

            create_csv(results, [sample_row(1)])
            index, offset = initialize_position(
                results, events, state, from_start=True
            )
            index, offset, count, malformed = process_new_rows(
                results, events, state, index, offset
            )

            saved = json.loads(state.read_text())
            self.assertEqual(saved["last_capture_index"], 1)
            self.assertEqual(saved["results_offset"], offset)

    def test_event_builder_preserves_original_prediction(self):
        event = build_event(sample_row(5, "ANOMALY"))
        self.assertEqual(event["original_prediction"], "ANOMALY")
        self.assertEqual(event["event_type"], "ANOMALY_DETECTED")


if __name__ == "__main__":
    unittest.main()
