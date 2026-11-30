
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path("live_sessions/session_20261120_01")
INPUT = BASE / "unified_security_analysis_v1"
OUTPUT = BASE / "anomaly_investigation_report_v1"

CORRELATION_FILE = INPUT / "flow_correlation.csv"
ANOMALY_FILE = INPUT / "correlated_anomaly_events.csv"

REQUIRED = {
    "capture_index", "timestamp", "src_ip", "src_port",
    "dst_ip", "dst_port", "protocol", "prediction",
    "anomaly_score", "threshold", "window_start_utc",
    "busy_window", "high_activity_source",
    "significant_port_change", "context_flags",
    "correlation_label"
}

# Previously observed controlled, benign HTTP transfer.
KNOWN_BENIGN = {
    "capture_index": "376",
    "src_ip": "192.168.29.63",
    "dst_ip": "192.168.29.158",
    "dst_port": "8090",
    "protocol": "tcp",
}

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        missing = REQUIRED - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"{path.name} is missing columns: {sorted(missing)}"
            )
        return list(reader)

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

def flags(row):
    value = row.get("context_flags", "")
    return [
        item.strip() for item in value.split(";")
        if item.strip()
    ]

def is_known_benign(row):
    return all(
        row.get(key) == value
        for key, value in KNOWN_BENIGN.items()
    )

def event_assessment(row):
    if is_known_benign(row):
        return "KNOWN_BENIGN_CONTROLLED_HTTP_TEST"
    return "REVIEW_REQUIRED_NOT_PROVEN_MALICIOUS"

def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)

    all_flows = read_csv(CORRELATION_FILE)
    anomalies = read_csv(ANOMALY_FILE)

    if len(all_flows) != 3260 or len(anomalies) != 50:
        raise ValueError(
            "Input counts differ from the validated snapshot: "
            f"{len(all_flows)} flows, {len(anomalies)} anomalies"
        )

    if any(row["prediction"] != "ANOMALY" for row in anomalies):
        raise ValueError("Anomaly file contains a non-ANOMALY record")

    scores = []
    margins = []
    context_counts = Counter()
    source_groups = defaultdict(list)
    service_groups = defaultdict(list)
    timeline = []

    for row in anomalies:
        score = float(row["anomaly_score"])
        threshold = float(row["threshold"])
        margin = score - threshold
        scores.append(score)
        margins.append(margin)

        row = dict(row)
        row["threshold_margin"] = f"{margin:.8f}"
        row["assessment"] = event_assessment(row)
        row["context_flags"] = ";".join(flags(row))

        for flag in flags(row):
            context_counts[flag] += 1

        source_groups[row["src_ip"]].append(row)

        service_key = (
            row["src_ip"], row["dst_ip"],
            row["dst_port"], row["protocol"]
        )
        service_groups[service_key].append(row)
        timeline.append(row)

    timeline.sort(
        key=lambda row: (
            datetime.fromisoformat(row["timestamp"]),
            int(row["capture_index"])
        )
    )

    source_rows = []
    for source, events in source_groups.items():
        event_scores = [float(r["anomaly_score"]) for r in events]
        event_margins = [
            float(r["threshold_margin"]) for r in events
        ]
        source_rows.append({
            "src_ip": source,
            "anomaly_count": len(events),
            "first_seen": min(r["timestamp"] for r in events),
            "last_seen": max(r["timestamp"] for r in events),
            "unique_destinations": len({
                r["dst_ip"] for r in events
            }),
            "unique_destination_ports": len({
                r["dst_port"] for r in events
            }),
            "average_anomaly_score": f"{statistics.mean(event_scores):.8f}",
            "maximum_anomaly_score": f"{max(event_scores):.8f}",
            "average_threshold_margin": f"{statistics.mean(event_margins):.8f}",
            "high_activity_source_events": sum(
                r["high_activity_source"].lower() == "true"
                for r in events
            ),
            "busy_window_events": sum(
                r["busy_window"].lower() == "true"
                for r in events
            ),
            "significant_port_change_events": sum(
                r["significant_port_change"].lower() == "true"
                for r in events
            ),
            "assessment": (
                "CONTAINS_KNOWN_BENIGN_TEST"
                if any(is_known_benign(r) for r in events)
                else "REVIEW_REQUIRED_NOT_PROVEN_MALICIOUS"
            )
        })

    source_rows.sort(
        key=lambda row: (
            -row["anomaly_count"],
            -float(row["maximum_anomaly_score"]),
            row["src_ip"]
        )
    )

    service_rows = []
    for key, events in service_groups.items():
        src, dst, port, protocol = key
        service_rows.append({
            "src_ip": src,
            "dst_ip": dst,
            "dst_port": port,
            "protocol": protocol,
            "anomaly_count": len(events),
            "first_seen": min(r["timestamp"] for r in events),
            "last_seen": max(r["timestamp"] for r in events),
            "average_anomaly_score": f"{statistics.mean(float(r['anomaly_score']) for r in events):.8f}",
            "maximum_anomaly_score": f"{max(float(r['anomaly_score']) for r in events):.8f}",
            "assessment": (
                "CONTAINS_KNOWN_BENIGN_TEST"
                if any(is_known_benign(r) for r in events)
                else "REVIEW_REQUIRED_NOT_PROVEN_MALICIOUS"
            )
        })

    service_rows.sort(
        key=lambda row: (
            -row["anomaly_count"],
            -float(row["maximum_anomaly_score"])
        )
    )

    timeline_fields = list(timeline[0].keys())
    source_fields = list(source_rows[0].keys())
    service_fields = list(service_rows[0].keys())

    write_csv(
        OUTPUT / "anomaly_timeline.csv",
        timeline, timeline_fields
    )
    write_csv(
        OUTPUT / "source_summary.csv",
        source_rows, source_fields
    )
    write_csv(
        OUTPUT / "destination_service_summary.csv",
        service_rows, service_fields
    )

    benign_events = [
        row for row in timeline if is_known_benign(row)
    ]

    summary = {
        "input_flow_count": len(all_flows),
        "input_anomaly_count": len(anomalies),
        "unique_anomaly_sources": len(source_groups),
        "unique_source_destination_services": len(service_groups),
        "known_benign_controlled_test_events": len(benign_events),
        "events_requiring_review": len(anomalies) - len(benign_events),
        "anomaly_score": {
            "minimum": min(scores),
            "maximum": max(scores),
            "average": statistics.mean(scores),
            "average_threshold_margin": statistics.mean(margins)
        },
        "context_indicator_event_counts": dict(context_counts),
        "interpretation": (
            "Isolation Forest anomaly events are model detections, "
            "not proof of malicious activity. Context indicators "
            "provide investigation context only."
        ),
        "high_activity_source_definition": (
            "Source belongs to the top 10 sources by total flow count "
            "across the complete analyzed snapshot."
        ),
        "known_benign_event_capture_indices": [
            row["capture_index"] for row in benign_events
        ]
    }

    (OUTPUT / "investigation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("========== ANOMALY INVESTIGATION REPORT ==========")
    print("Input flows:", len(all_flows))
    print("Anomaly events:", len(anomalies))
    print("Unique anomaly sources:", len(source_groups))
    print("Unique destination services:", len(service_groups))
    print("Known benign controlled test events:", len(benign_events))
    print("Events requiring review:", len(anomalies) - len(benign_events))
    print("Context indicators:", dict(context_counts))
    print("\nOutput directory:", OUTPUT)
    print("Created:")
    for filename in (
        "anomaly_timeline.csv",
        "source_summary.csv",
        "destination_service_summary.csv",
        "investigation_summary.json"
    ):
        print(" -", filename)

if __name__ == "__main__":
    main()
