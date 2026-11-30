import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


MATCH_KEYS = (
    "timestamp", "src_ip", "src_port",
    "dst_ip", "dst_port", "protocol"
)

OUTPUT_FIELDS = [
    "capture_index",
    "timestamp",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "protocol",
    "prediction",
    "anomaly_score",
    "threshold",
    "window_start_utc",
    "window_flow_count",
    "window_unique_sources",
    "window_unique_destination_ports",
    "busy_window",
    "source_activity_rank",
    "high_activity_source",
    "port_diversity_change",
    "port_diversity_direction",
    "significant_port_change",
    "context_flags",
    "correlation_label"
]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with Path(path).open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_timestamp(value):
    timestamp = datetime.fromisoformat(value)

    if timestamp.tzinfo is None:
        local_timezone = datetime.now().astimezone().tzinfo
        timestamp = timestamp.replace(tzinfo=local_timezone)

    return timestamp.astimezone(timezone.utc)


def get_window_start(timestamp):
    epoch = timestamp.timestamp()
    window_id = int(epoch // 5)

    return datetime.fromtimestamp(
        window_id * 5, tz=timezone.utc
    ).isoformat()


def make_key(row):
    return tuple(str(row.get(key, "")) for key in MATCH_KEYS)


def correlate(
    flows,
    predictions,
    window_rows,
    source_rows,
    significant_changes,
    behavior_summary
):
    flow_keys = [make_key(row) for row in flows]

    if len(flow_keys) != len(set(flow_keys)):
        raise ValueError("Duplicate flow keys found in snapshot.")

    prediction_map = {}

    flow_key_set = set(flow_keys)

    for row in predictions:
        key = make_key(row)

        if key not in flow_key_set:
            continue

        if key in prediction_map:
            raise ValueError(
                f"Duplicate prediction for flow: {key}"
            )

        prediction_map[key] = row

    missing = flow_key_set - set(prediction_map)

    if missing:
        raise ValueError(
            f"{len(missing)} snapshot flows have no prediction."
        )

    # Index traffic-window statistics by UTC window start.
    window_map = {}

    for row in window_rows:
        window_map[row["window_start_utc"]] = row

    # Rank source IPs using the behavior analyzer's ranking.
    source_rank = {
        row["src_ip"]: index
        for index, row in enumerate(source_rows, start=1)
    }

    top_sources = set(
        row["src_ip"] for row in source_rows[:10]
    )

    # Index significant port changes by the current window.
    port_change_map = {}

    for row in significant_changes:
        port_change_map[row["current_window_utc"]] = row

    busy_threshold = int(
        behavior_summary["busy_window_reference_threshold"]
    )

    correlated_rows = []

    for flow in flows:
        prediction = prediction_map[make_key(flow)]
        timestamp = parse_timestamp(flow["timestamp"])
        window_start = get_window_start(timestamp)

        window = window_map.get(window_start)

        if window is None:
            raise ValueError(
                f"No traffic-window statistics for {window_start}"
            )

        flow_count = int(window["flow_count"])
        busy = flow_count >= busy_threshold

        ip = flow["src_ip"]
        rank = source_rank.get(ip)
        high_activity = ip in top_sources

        port_change = port_change_map.get(window_start)

        if port_change:
            port_delta = port_change["change_in_unique_ports"]
            port_direction = port_change["change_direction"]
            significant = True
        else:
            port_delta = ""
            port_direction = "none"
            significant = False

        status = prediction["prediction"]

        context_flags = []

        if busy:
            context_flags.append("BUSY_WINDOW")

        if high_activity:
            context_flags.append("HIGH_ACTIVITY_SOURCE")

        if significant:
            context_flags.append("SIGNIFICANT_PORT_CHANGE")

        if status == "ANOMALY":
            label = (
                "ANOMALY_WITH_CONTEXT"
                if context_flags else "ANOMALY_ONLY"
            )
        elif status == "NORMAL":
            label = "NORMAL"
        elif status == "EXCLUDED":
            label = "EXCLUDED_NOT_SCORED"
            context_flags = []
        elif status == "INVALID":
            label = "INVALID"
            context_flags = []
        else:
            label = "UNKNOWN_STATUS"
            context_flags = []

        correlated_rows.append({
            "capture_index": prediction["capture_index"],
            "timestamp": flow["timestamp"],
            "src_ip": flow["src_ip"],
            "src_port": flow["src_port"],
            "dst_ip": flow["dst_ip"],
            "dst_port": flow["dst_port"],
            "protocol": flow["protocol"],
            "prediction": status,
            "anomaly_score": prediction["anomaly_score"],
            "threshold": prediction["threshold"],
            "window_start_utc": window_start,
            "window_flow_count": flow_count,
            "window_unique_sources": window["unique_source_count"],
            "window_unique_destination_ports": (
                window["unique_destination_port_count"]
            ),
            "busy_window": busy,
            "source_activity_rank": rank or "",
            "high_activity_source": high_activity,
            "port_diversity_change": port_delta,
            "port_diversity_direction": port_direction,
            "significant_port_change": significant,
            "context_flags": ";".join(context_flags),
            "correlation_label": label
        })

    return correlated_rows


def run_analysis(
    flow_path,
    prediction_path,
    window_path,
    source_path,
    port_change_path,
    behavior_summary_path,
    output_dir
):
    flows = read_csv(flow_path)
    predictions = read_csv(prediction_path)
    windows = read_csv(window_path)
    sources = read_csv(source_path)
    significant_changes = read_csv(port_change_path)

    behavior_summary = json.loads(
        Path(behavior_summary_path).read_text(encoding="utf-8")
    )

    rows = correlate(
        flows,
        predictions,
        windows,
        sources,
        significant_changes,
        behavior_summary
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    anomalies = [
        row for row in rows
        if row["prediction"] == "ANOMALY"
    ]

    write_csv(
        output_dir / "flow_correlation.csv",
        rows,
        OUTPUT_FIELDS
    )

    write_csv(
        output_dir / "correlated_anomaly_events.csv",
        anomalies,
        OUTPUT_FIELDS
    )

    status_counts = Counter(row["prediction"] for row in rows)
    label_counts = Counter(row["correlation_label"] for row in rows)

    anomalies_with_context = [
        row for row in anomalies
        if row["correlation_label"] == "ANOMALY_WITH_CONTEXT"
    ]

    summary = {
        "analysis_type": "Unified offline security event correlation",
        "total_flows": len(rows),
        "prediction_status_counts": dict(status_counts),
        "correlation_label_counts": dict(label_counts),
        "total_anomalies": len(anomalies),
        "anomalies_with_context": len(anomalies_with_context),
        "anomalies_without_context": (
            len(anomalies) - len(anomalies_with_context)
        ),
        "busy_window_reference_threshold": (
            behavior_summary["busy_window_reference_threshold"]
        ),
        "high_activity_source_count": len(sources[:10]),
        "significant_port_change_count": len(significant_changes),
        "context_indicators": [
            "BUSY_WINDOW",
            "HIGH_ACTIVITY_SOURCE",
            "SIGNIFICANT_PORT_CHANGE"
        ],
        "interpretation": (
            "Context indicators provide supporting traffic information. "
            "They do not prove malicious activity or change the original "
            "Isolation Forest prediction. EXCLUDED records were not scored."
        )
    }

    (output_dir / "correlation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Unified offline security event correlator."
    )

    parser.add_argument("--flows", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--windows", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--port-changes", required=True)
    parser.add_argument("--behavior-summary", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    summary = run_analysis(
        args.flows,
        args.predictions,
        args.windows,
        args.sources,
        args.port_changes,
        args.behavior_summary,
        args.output_dir
    )

    print("UNIFIED SECURITY CORRELATION COMPLETED")
    print("Total flows:", summary["total_flows"])
    print("Prediction statuses:", summary["prediction_status_counts"])
    print("Total anomalies:", summary["total_anomalies"])
    print("Anomalies with context:", summary["anomalies_with_context"])
    print("Anomalies without context:", summary["anomalies_without_context"])
    print("Output directory:", args.output_dir)


if __name__ == "__main__":
    main()
