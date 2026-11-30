import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RESULTS = Path(
    "live_sessions/session_20261120_01/results.csv"
)

DEFAULT_EVENTS = Path(
    "live_sessions/session_20261120_01/security_events.jsonl"
)

DEFAULT_STATE = Path(
    "live_sessions/session_20261120_01/security_event_processor_state.json"
)

EXPECTED_FIELDS = [
    "capture_index", "timestamp", "src_ip", "src_port",
    "dst_ip", "dst_port", "protocol", "traffic_category",
    "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts",
    "prediction", "anomaly_score", "threshold", "inference_ms",
    "processed_at", "error_reason"
]

LAPTOP_IP = "2405:201:1004:385d:9035:7bd8:2fd9:1dc6"
PI_IP = "2405:201:1004:385d:ba27:ebff:fea8:d5b9"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def classify_ssh(row, laptop_ip=LAPTOP_IP, pi_ip=PI_IP):
    protocol = str(row.get("protocol", "")).strip().upper()

    if protocol != "TCP":
        return "NON_SSH"

    source_port = str(row.get("src_port", "")).strip()
    destination_port = str(row.get("dst_port", "")).strip()

    if source_port != "22" and destination_port != "22":
        return "NON_SSH"

    source = str(row.get("src_ip", "")).strip()
    destination = str(row.get("dst_ip", "")).strip()

    if (
        (source == laptop_ip and destination == pi_ip)
        or (source == pi_ip and destination == laptop_ip)
    ):
        return "AUTHORIZED_SSH_ENDPOINT_CANDIDATE"

    return "SSH_REQUIRES_REVIEW"


def build_event(row):
    prediction = str(row.get("prediction", "")).strip().upper()
    error = str(row.get("error_reason", "")).strip()

    if error or prediction in ("INVALID", "ERROR"):
        event_type = "INVALID_RECORD"
    elif prediction == "ANOMALY":
        event_type = "ANOMALY_DETECTED"
    elif prediction == "NORMAL":
        event_type = "NORMAL_TRAFFIC"
    elif prediction == "EXCLUDED":
        event_type = "EXCLUDED_NOT_SCORED"
    else:
        event_type = "UNKNOWN_PREDICTION_STATUS"

    return {
        "capture_index": int(row["capture_index"]),
        "event_created_at": utc_now(),
        "flow_timestamp": row.get("timestamp", ""),
        "src_ip": row.get("src_ip", ""),
        "src_port": row.get("src_port", ""),
        "dst_ip": row.get("dst_ip", ""),
        "dst_port": row.get("dst_port", ""),
        "protocol": row.get("protocol", ""),
        "traffic_category": row.get("traffic_category", ""),
        "original_prediction": prediction,
        "event_type": event_type,
        "ssh_classification": classify_ssh(row),
        "anomaly_score": row.get("anomaly_score", ""),
        "threshold": row.get("threshold", ""),
        "inference_ms": row.get("inference_ms", ""),
        "error_reason": error,
    }


def read_checkpoint(path):
    if not path.exists():
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    value = int(data["last_capture_index"])

    if value < 0:
        raise ValueError("Checkpoint index cannot be negative.")

    return value


def write_checkpoint(path, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps({
            "last_capture_index": index,
            "updated_at": utc_now(),
        }, indent=2),
        encoding="utf-8",
    )

    os.replace(temporary, path)


def last_event_index(path):
    if not path.exists():
        return 0

    maximum = 0

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                index = int(event["capture_index"])
                maximum = max(maximum, index)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"Invalid event log record at line {line_number}"
                ) from exc

    return maximum


def initialize_position(results, events, state, from_start=False):
    checkpoint = read_checkpoint(state)
    logged_index = last_event_index(events)

    if checkpoint is not None:
        return max(checkpoint, logged_index)

    if logged_index:
        write_checkpoint(state, logged_index)
        return logged_index

    if from_start:
        write_checkpoint(state, 0)
        return 0

    # First run: establish a baseline at the current end of results.csv.
    maximum = 0

    with results.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EXPECTED_FIELDS:
            raise ValueError("Prediction CSV header does not match expected schema.")

        for row in reader:
            if not row.get("capture_index"):
                continue
            maximum = max(maximum, int(row["capture_index"]))

    write_checkpoint(state, maximum)
    return maximum


def append_event(event, events_path):
    events_path.parent.mkdir(parents=True, exist_ok=True)

    with events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def process_new_rows(results, events, state, last_index):
    processed = 0
    malformed = 0

    with results.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames != EXPECTED_FIELDS:
            raise ValueError("Prediction CSV header does not match expected schema.")

        for row in reader:
            raw_index = row.get("capture_index", "")

            if not raw_index:
                malformed += 1
                continue

            index = int(raw_index)

            if index <= last_index:
                continue

            if index != last_index + 1:
                raise ValueError(
                    f"Capture index gap: expected {last_index + 1}, got {index}"
                )

            event = build_event(row)

            # Write event first. The event log is authoritative on recovery.
            append_event(event, events)
            last_index = index
            write_checkpoint(state, last_index)
            processed += 1

    return last_index, processed, malformed


def run_processor(results, events, state, poll_interval, from_start=False):
    if not results.is_file():
        raise FileNotFoundError(f"Results CSV not found: {results}")

    last_index = initialize_position(
        results, events, state, from_start=from_start
    )

    print("LIVE SECURITY EVENT PROCESSOR")
    print("Results:", results)
    print("Events:", events)
    print("Checkpoint:", state)
    print("Starting after capture index:", last_index)
    print("Waiting for new prediction records...", flush=True)

    try:
        while True:
            last_index, count, malformed = process_new_rows(
                results, events, state, last_index
            )

            if count:
                print(
                    f"Processed {count} new records. "
                    f"Last capture index: {last_index}",
                    flush=True,
                )

            if malformed:
                print(
                    f"Skipped {malformed} rows without capture_index.",
                    flush=True,
                )

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print("\nEvent processor stopped safely.")
        print("Last processed capture index:", last_index)


def main():
    parser = argparse.ArgumentParser(
        description="Independent live security event processor."
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="Process all existing prediction records on first run.",
    )
    args = parser.parse_args()

    if args.poll_interval <= 0:
        parser.error("--poll-interval must be positive.")

    run_processor(
        args.results,
        args.events,
        args.state,
        args.poll_interval,
        args.from_start,
    )


if __name__ == "__main__":
    main()
