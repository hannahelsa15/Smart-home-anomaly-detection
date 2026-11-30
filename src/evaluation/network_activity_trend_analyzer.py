
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

BASE = Path("live_sessions/session_20261120_01")
SNAPSHOT = BASE / "time_window_validation_v1/flows_snapshot.csv"
CORRELATION = BASE / "unified_security_analysis_v1/flow_correlation.csv"
OUTPUT = BASE / "network_activity_trend_analysis_v1"

WINDOW_SECONDS = 5

KEYS = (
    "timestamp", "src_ip", "src_port",
    "dst_ip", "dst_port", "protocol"
)

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        return list(reader)

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

def parse_timestamp(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        local_timezone = datetime.now().astimezone().tzinfo
        timestamp = timestamp.replace(tzinfo=local_timezone)
    return timestamp.astimezone(timezone.utc)

def get_window(timestamp):
    seconds = int(timestamp.timestamp() // WINDOW_SECONDS)
    return datetime.fromtimestamp(
        seconds * WINDOW_SECONDS, tz=timezone.utc
    ).isoformat()

def safe_int(value, field):
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        raise ValueError(f"Invalid integer in {field}: {value!r}")
    if number < 0:
        raise ValueError(f"Negative value in {field}: {value!r}")
    return number

def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)

    flows = read_csv(SNAPSHOT)
    correlated = read_csv(CORRELATION)

    if len(flows) != 3260 or len(correlated) != 3260:
        raise ValueError(
            f"Unexpected input counts: flows={len(flows)}, "
            f"correlated={len(correlated)}"
        )

    flow_map = {}
    for row in flows:
        key = tuple(row[k] for k in KEYS)
        if key in flow_map:
            raise ValueError(f"Duplicate flow key: {key}")
        flow_map[key] = row

    correlation_map = {}
    for row in correlated:
        key = tuple(row[k] for k in KEYS)
        if key in correlation_map:
            raise ValueError(f"Duplicate correlation key: {key}")
        correlation_map[key] = row

    if flow_map.keys() != correlation_map.keys():
        raise ValueError("Snapshot and correlation keys do not match")

    windows = defaultdict(lambda: {
        "flow_count": 0,
        "normal_count": 0,
        "anomaly_count": 0,
        "excluded_count": 0,
        "invalid_count": 0,
        "other_status_count": 0,
        "source_ips": set(),
        "destination_ips": set(),
        "destination_ports": set(),
        "total_src_bytes": 0,
        "total_dst_bytes": 0,
    })

    source_stats = defaultdict(lambda: {
        "flow_count": 0,
        "normal_count": 0,
        "anomaly_count": 0,
        "excluded_count": 0,
        "bytes_sent": 0,
        "bytes_received": 0,
        "destinations": set(),
        "destination_ports": set(),
    })

    destination_stats = defaultdict(lambda: {
        "flow_count": 0,
        "normal_count": 0,
        "anomaly_count": 0,
        "excluded_count": 0,
        "bytes_received": 0,
        "sources": set(),
        "destination_ports": set(),
    })

    port_stats = defaultdict(lambda: {
        "flow_count": 0,
        "normal_count": 0,
        "anomaly_count": 0,
        "excluded_count": 0,
        "source_ips": set(),
        "destination_ips": set(),
        "protocols": set(),
    })

    status_counts = Counter()
    protocol_counts = Counter()
    total_src_bytes = 0
    total_dst_bytes = 0

    for key, flow in flow_map.items():
        prediction = correlation_map[key]
        status = prediction["prediction"]
        src = flow["src_ip"]
        dst = flow["dst_ip"]
        port = flow["dst_port"]
        protocol = flow["protocol"].lower()

        timestamp = parse_timestamp(flow["timestamp"])
        window_id = get_window(timestamp)

        src_bytes = safe_int(flow["src_bytes"], "src_bytes")
        dst_bytes = safe_int(flow["dst_bytes"], "dst_bytes")
        total_bytes = src_bytes + dst_bytes

        status_counts[status] += 1
        protocol_counts[protocol] += 1
        total_src_bytes += src_bytes
        total_dst_bytes += dst_bytes

        window = windows[window_id]
        window["flow_count"] += 1
        window["source_ips"].add(src)
        window["destination_ips"].add(dst)
        window["destination_ports"].add(port)
        window["total_src_bytes"] += src_bytes
        window["total_dst_bytes"] += dst_bytes

        if status == "NORMAL":
            window["normal_count"] += 1
        elif status == "ANOMALY":
            window["anomaly_count"] += 1
        elif status == "EXCLUDED":
            window["excluded_count"] += 1
        elif status == "INVALID":
            window["invalid_count"] += 1
        else:
            window["other_status_count"] += 1

        source = source_stats[src]
        source["flow_count"] += 1
        source["bytes_sent"] += src_bytes
        source["bytes_received"] += dst_bytes
        source["destinations"].add(dst)
        source["destination_ports"].add(port)

        destination = destination_stats[dst]
        destination["flow_count"] += 1
        destination["bytes_received"] += dst_bytes
        destination["sources"].add(src)
        destination["destination_ports"].add(port)

        port_record = port_stats[port]
        port_record["flow_count"] += 1
        port_record["source_ips"].add(src)
        port_record["destination_ips"].add(dst)
        port_record["protocols"].add(protocol)

        if status == "NORMAL":
            source["normal_count"] += 1
            destination["normal_count"] += 1
            port_record["normal_count"] += 1
        elif status == "ANOMALY":
            source["anomaly_count"] += 1
            destination["anomaly_count"] += 1
            port_record["anomaly_count"] += 1
        elif status == "EXCLUDED":
            source["excluded_count"] += 1
            destination["excluded_count"] += 1
            port_record["excluded_count"] += 1

    # Five-second window table.
    window_rows = []
    for window_id in sorted(windows):
        item = windows[window_id]
        scored = item["normal_count"] + item["anomaly_count"]
        anomaly_rate = (
            item["anomaly_count"] / scored * 100 if scored else 0.0
        )

        window_rows.append({
            "window_start_utc": window_id,
            "flow_count": item["flow_count"],
            "normal_count": item["normal_count"],
            "anomaly_count": item["anomaly_count"],
            "excluded_count": item["excluded_count"],
            "invalid_count": item["invalid_count"],
            "other_status_count": item["other_status_count"],
            "scored_flow_count": scored,
            "anomaly_rate_percent": f"{anomaly_rate:.4f}",
            "unique_source_ips": len(item["source_ips"]),
            "unique_destination_ips": len(item["destination_ips"]),
            "unique_destination_ports": len(item["destination_ports"]),
            "total_src_bytes": item["total_src_bytes"],
            "total_dst_bytes": item["total_dst_bytes"],
            "total_bytes": item["total_src_bytes"] + item["total_dst_bytes"],
        })

    window_fields = list(window_rows[0].keys()) if window_rows else []
    write_csv(
        OUTPUT / "network_window_trends.csv",
        window_rows, window_fields
    )

    # Source IP activity ranking.
    source_rows = []
    for ip, item in source_stats.items():
        source_rows.append({
            "src_ip": ip,
            "flow_count": item["flow_count"],
            "normal_count": item["normal_count"],
            "anomaly_count": item["anomaly_count"],
            "excluded_count": item["excluded_count"],
            "bytes_sent": item["bytes_sent"],
            "bytes_received": item["bytes_received"],
            "total_bytes": item["bytes_sent"] + item["bytes_received"],
            "unique_destinations": len(item["destinations"]),
            "unique_destination_ports": len(item["destination_ports"]),
        })

    source_rows.sort(
        key=lambda row: (-row["flow_count"], row["src_ip"])
    )
    write_csv(
        OUTPUT / "source_ip_activity.csv",
        source_rows, list(source_rows[0].keys())
    )

    # Destination IP activity ranking.
    destination_rows = []
    for ip, item in destination_stats.items():
        destination_rows.append({
            "dst_ip": ip,
            "flow_count": item["flow_count"],
            "normal_count": item["normal_count"],
            "anomaly_count": item["anomaly_count"],
            "excluded_count": item["excluded_count"],
            "bytes_received": item["bytes_received"],
            "unique_sources": len(item["sources"]),
            "unique_destination_ports": len(item["destination_ports"]),
        })

    destination_rows.sort(
        key=lambda row: (-row["flow_count"], row["dst_ip"])
    )
    write_csv(
        OUTPUT / "destination_ip_activity.csv",
        destination_rows, list(destination_rows[0].keys())
    )

    # Destination port activity ranking.
    port_rows = []
    for port, item in port_stats.items():
        port_rows.append({
            "dst_port": port,
            "flow_count": item["flow_count"],
            "normal_count": item["normal_count"],
            "anomaly_count": item["anomaly_count"],
            "excluded_count": item["excluded_count"],
            "unique_source_ips": len(item["source_ips"]),
            "unique_destination_ips": len(item["destination_ips"]),
            "protocols": ";".join(sorted(item["protocols"])),
        })

    port_rows.sort(
        key=lambda row: (-row["flow_count"], row["dst_port"])
    )
    write_csv(
        OUTPUT / "destination_port_activity.csv",
        port_rows, list(port_rows[0].keys())
    )

    # Windows containing anomalies only.
    anomaly_rows = [
        row for row in window_rows
        if int(row["anomaly_count"]) > 0
    ]
    write_csv(
        OUTPUT / "anomaly_concentration.csv",
        anomaly_rows,
        list(window_rows[0].keys())
    )

    counts = [row["flow_count"] for row in window_rows]
    anomaly_windows = [
        row for row in window_rows
        if int(row["anomaly_count"]) > 0
    ]

    summary = {
        "input_flow_count": len(flows),
        "matched_correlation_count": len(correlation_map),
        "prediction_status_counts": dict(status_counts),
        "protocol_counts": dict(protocol_counts),
        "window_size_seconds": WINDOW_SECONDS,
        "observed_window_count": len(window_rows),
        "average_flows_per_observed_window": (
            mean(counts) if counts else 0
        ),
        "maximum_flows_in_observed_window": max(counts, default=0),
        "windows_with_anomalies": len(anomaly_windows),
        "total_anomaly_flows": sum(
            int(row["anomaly_count"]) for row in window_rows
        ),
        "total_excluded_flows": sum(
            int(row["excluded_count"]) for row in window_rows
        ),
        "unique_source_ips": len(source_stats),
        "unique_destination_ips": len(destination_stats),
        "unique_destination_ports": len(port_stats),
        "total_src_bytes": total_src_bytes,
        "total_dst_bytes": total_dst_bytes,
        "total_bytes": total_src_bytes + total_dst_bytes,
        "interpretation": (
            "Anomaly rates use only NORMAL and ANOMALY flows as the "
            "denominator. EXCLUDED flows are not model-scored. "
            "Observed windows are not padded with empty windows."
        )
    }

    (OUTPUT / "trend_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("========== NETWORK ACTIVITY TREND ANALYSIS ==========")
    print("Input flows:", len(flows))
    print("Matched correlation records:", len(correlation_map))
    print("Prediction statuses:", dict(status_counts))
    print("Observed five-second windows:", len(window_rows))
    print("Windows containing anomalies:", len(anomaly_windows))
    print("Unique source IPs:", len(source_stats))
    print("Unique destination IPs:", len(destination_stats))
    print("Unique destination ports:", len(port_stats))
    print("Average flows per observed window:", round(mean(counts), 3))
    print("Maximum flows in an observed window:", max(counts))
    print("\nOutput directory:", OUTPUT)
    print("Created:")
    for filename in (
        "network_window_trends.csv",
        "source_ip_activity.csv",
        "destination_ip_activity.csv",
        "destination_port_activity.csv",
        "anomaly_concentration.csv",
        "trend_summary.json"
    ):
        print(" -", filename)

if __name__ == "__main__":
    main()
