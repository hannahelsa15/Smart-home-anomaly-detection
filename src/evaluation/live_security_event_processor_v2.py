import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RESULTS = Path("live_sessions/session_20261120_01/results.csv")
DEFAULT_EVENTS = Path("live_sessions/session_20261120_01/security_events.jsonl")
DEFAULT_STATE = Path("live_sessions/session_20261120_01/security_event_processor_v2_state.json")

EXPECTED_FIELDS = [
    "capture_index", "timestamp", "src_ip", "src_port",
    "dst_ip", "dst_port", "protocol", "traffic_category",
    "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts",
    "prediction", "anomaly_score", "threshold", "inference_ms",
    "processed_at", "error_reason"
]

AUTHORIZED_LAPTOP_IPS = {
    "2405:201:1004:385d:9035:7bd8:2fd9:1dc6",
    "2405:201:1004:385d:6494:8da5:2fe2:bda8",
}
PI_IP = "2405:201:1004:385d:ba27:ebff:fea8:d5b9"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def classify_ssh(row):
    if str(row.get("protocol", "")).strip().upper() != "TCP":
        return "NON_SSH"

    if str(row.get("src_port", "")).strip() != "22" and \
       str(row.get("dst_port", "")).strip() != "22":
        return "NON_SSH"

    source = str(row.get("src_ip", "")).strip()
    destination = str(row.get("dst_ip", "")).strip()

    if (source in AUTHORIZED_LAPTOP_IPS and destination == PI_IP) or \
       (source == PI_IP and destination in AUTHORIZED_LAPTOP_IPS):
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


def read_header_and_offset(results):
    with results.open("rb") as f:
        header = f.readline()
        if not header.endswith(b"\n"):
            raise ValueError("CSV header is incomplete.")

        fields = next(csv.reader([header.decode("utf-8").rstrip("\r\n")]))
        if fields != EXPECTED_FIELDS:
            raise ValueError("Prediction CSV header does not match expected schema.")

        return f.tell()


def scan_to_index(results, target_index):
    """One-time migration/recovery scan; only complete lines are considered."""
    header_offset = read_header_and_offset(results)
    last_index = 0
    last_offset = header_offset

    with results.open("rb") as f:
        f.seek(header_offset)

        while True:
            start = f.tell()
            line = f.readline()

            if not line or not line.endswith(b"\n"):
                break

            if not line.strip():
                last_offset = f.tell()
                continue

            try:
                values = next(csv.reader([line.decode("utf-8").rstrip("\r\n")]))
                if len(values) != len(EXPECTED_FIELDS):
                    raise ValueError("Wrong number of CSV columns.")
                row = dict(zip(EXPECTED_FIELDS, values))
                index = int(row["capture_index"])
            except Exception as exc:
                raise ValueError(f"Malformed complete CSV row at byte {start}") from exc

            if index <= last_index:
                raise ValueError(f"Non-increasing capture index: {index}")

            last_index = index
            last_offset = f.tell()

            if index == target_index:
                return index, last_offset

            if index > target_index:
                raise ValueError(f"Target index {target_index} not found.")

    if target_index == 0:
        return 0, header_offset

    if last_index == target_index:
        return last_index, last_offset

    raise ValueError(f"Could not locate complete capture index {target_index}.")


def last_event(path):
    if not path.exists():
        return None

    latest = None
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                int(event["capture_index"])
            except Exception as exc:
                raise ValueError(f"Invalid event log record at line {line_number}") from exc
            latest = event

    return latest


def write_checkpoint(path, index, offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(json.dumps({
        "last_capture_index": index,
        "results_offset": offset,
        "updated_at": utc_now(),
    }, indent=2), encoding="utf-8")

    os.replace(temporary, path)


def initialize_position(results, events, state, from_start=False):
    header_offset = read_header_and_offset(results)
    checkpoint = None

    if state.exists():
        checkpoint = json.loads(state.read_text(encoding="utf-8"))

    event = last_event(events)
    event_index = int(event["capture_index"]) if event else 0
    checkpoint_index = int(checkpoint["last_capture_index"]) if checkpoint else 0

    if checkpoint and "results_offset" in checkpoint:
        index = max(checkpoint_index, event_index)

        if event_index > checkpoint_index and event and \
           "source_end_offset" in event:
            offset = int(event["source_end_offset"])
        elif index == checkpoint_index:
            offset = int(checkpoint["results_offset"])
        else:
            _, offset = scan_to_index(results, index)

        if offset < header_offset or results.stat().st_size < offset:
            raise ValueError("Checkpoint offset is invalid or results file was truncated.")

        write_checkpoint(state, index, offset)
        return index, offset

    # Migrate an older checkpoint or event log without a byte offset.
    if checkpoint or event:
        index = max(checkpoint_index, event_index)
        if index:
            _, offset = scan_to_index(results, index)
        else:
            offset = header_offset
        write_checkpoint(state, index, offset)
        return index, offset

    if from_start:
        write_checkpoint(state, 0, header_offset)
        return 0, header_offset

    # First run: baseline only through the last complete CSV line.
    index, offset = scan_to_index(results, 0) if results.stat().st_size == header_offset else scan_latest_complete(results)
    write_checkpoint(state, index, offset)
    return index, offset


def scan_latest_complete(results):
    header_offset = read_header_and_offset(results)
    last_index = 0
    last_offset = header_offset

    with results.open("rb") as f:
        f.seek(header_offset)

        while True:
            start = f.tell()
            line = f.readline()

            if not line or not line.endswith(b"\n"):
                break
            if not line.strip():
                last_offset = f.tell()
                continue

            try:
                values = next(csv.reader([line.decode("utf-8").rstrip("\r\n")]))
                if len(values) != len(EXPECTED_FIELDS):
                    raise ValueError("Wrong column count.")
                row = dict(zip(EXPECTED_FIELDS, values))
                index = int(row["capture_index"])
            except Exception as exc:
                raise ValueError(f"Malformed complete CSV row at byte {start}") from exc

            if index <= last_index:
                raise ValueError(f"Non-increasing capture index: {index}")

            last_index = index
            last_offset = f.tell()

    return last_index, last_offset


def append_event(event, events_path):
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def process_new_rows(results, events, state, last_index, offset):
    processed = 0
    malformed = 0

    if results.stat().st_size < offset:
        raise ValueError("Results CSV was truncated; refusing to reset the offset.")

    with results.open("rb") as f:
        current_header_offset = read_header_and_offset(results)
        if offset < current_header_offset:
            raise ValueError("Saved offset points inside the CSV header.")

        f.seek(offset)

        while True:
            start = f.tell()
            line = f.readline()

            if not line:
                break

            # Do not consume an incomplete trailing line.
            if not line.endswith(b"\n"):
                break

            end_offset = f.tell()

            if not line.strip():
                offset = end_offset
                write_checkpoint(state, last_index, offset)
                continue

            try:
                values = next(csv.reader([line.decode("utf-8").rstrip("\r\n")]))
                if len(values) != len(EXPECTED_FIELDS):
                    raise ValueError("Wrong number of columns.")
                row = dict(zip(EXPECTED_FIELDS, values))
                index = int(row["capture_index"])
            except Exception as exc:
                raise ValueError(f"Malformed complete CSV row at byte {start}") from exc

            if index != last_index + 1:
                raise ValueError(
                    f"Capture index gap: expected {last_index + 1}, got {index}"
                )

            event = build_event(row)
            event["source_end_offset"] = end_offset

            # Event first, checkpoint second: supports crash recovery.
            append_event(event, events)
            last_index = index
            offset = end_offset
            write_checkpoint(state, last_index, offset)
            processed += 1

    return last_index, offset, processed, malformed


def run_processor(results, events, state, poll_interval, from_start=False):
    if not results.is_file():
        raise FileNotFoundError(f"Results CSV not found: {results}")

    last_index, offset = initialize_position(
        results, events, state, from_start=from_start
    )

    print("LIVE SECURITY EVENT PROCESSOR V2")
    print("Results:", results)
    print("Events:", events)
    print("Checkpoint:", state)
    print("Starting after capture index:", last_index)
    print("Starting byte offset:", offset)
    print("Waiting for new complete prediction records...", flush=True)

    try:
        while True:
            last_index, offset, count, malformed = process_new_rows(
                results, events, state, last_index, offset
            )

            if count:
                print(
                    f"Processed {count} new records. "
                    f"Last capture index: {last_index}",
                    flush=True,
                )

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print("\nEvent processor V2 stopped safely.")
        print("Last processed capture index:", last_index)


def main():
    parser = argparse.ArgumentParser(
        description="Incremental live security event processor V2."
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--from-start", action="store_true")
    args = parser.parse_args()

    if args.poll_interval <= 0:
        parser.error("--poll-interval must be positive.")

    run_processor(
        args.results, args.events, args.state,
        args.poll_interval, args.from_start
    )


if __name__ == "__main__":
    main()
