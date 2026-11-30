import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_COLUMNS = {
    "timestamp", "src_ip", "dst_port", "protocol"
}


def parse_timestamp(value):
    """Parse an ISO timestamp and normalize it to UTC."""
    timestamp = datetime.fromisoformat(value)

    if timestamp.tzinfo is None:
        # Capture timestamps without offsets represent Raspberry Pi local time.
        local_timezone = datetime.now().astimezone().tzinfo
        timestamp = timestamp.replace(tzinfo=local_timezone)

    return timestamp.astimezone(timezone.utc)


def analyze_rows(rows, window_seconds=5):
    """Calculate time-window and per-source traffic statistics."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be greater than zero")

    window_data = defaultdict(list)
    source_data = defaultdict(list)

    for row_number, row in enumerate(rows, start=1):
        missing = REQUIRED_COLUMNS - row.keys()
        if missing:
            raise ValueError(
                f"Row {row_number} is missing columns: {sorted(missing)}"
            )

        timestamp = parse_timestamp(row["timestamp"])
        epoch = timestamp.timestamp()
        window_id = int(epoch // window_seconds)
        source_ip = row["src_ip"]
        destination_port = row["dst_port"]

        window_data[window_id].append({
            "timestamp": timestamp,
            "src_ip": source_ip,
            "dst_port": destination_port,
            "protocol": row["protocol"]
        })

        source_data[(window_id, source_ip)].append(destination_port)

    window_rows = []

    for window_id, records in sorted(window_data.items()):
        start = datetime.fromtimestamp(
            window_id * window_seconds, tz=timezone.utc
        )

        window_rows.append({
            "window_start_utc": start.isoformat(),
            "flow_count": len(records),
            "unique_source_count": len({
                r["src_ip"] for r in records
            }),
            "unique_destination_port_count": len({
                r["dst_port"] for r in records
            })
        })

    source_rows = []

    for (window_id, source_ip), ports in sorted(source_data.items()):
        start = datetime.fromtimestamp(
            window_id * window_seconds, tz=timezone.utc
        )

        source_rows.append({
            "window_start_utc": start.isoformat(),
            "src_ip": source_ip,
            "flow_count": len(ports),
            "unique_destination_port_count": len(set(ports))
        })

    counts = [r["flow_count"] for r in window_rows]

    summary = {
        "window_seconds": window_seconds,
        "total_flows": sum(counts),
        "number_of_windows": len(window_rows),
        "average_flows_per_window": (
            statistics.mean(counts) if counts else 0
        ),
        "minimum_flows_per_window": min(counts) if counts else 0,
        "maximum_flows_per_window": max(counts) if counts else 0,
        "top_10_busiest_windows": sorted(
            window_rows,
            key=lambda r: r["flow_count"],
            reverse=True
        )[:10]
    }

    return window_rows, source_rows, summary


def analyze_file(input_path, output_dir, window_seconds=5):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Input CSV is missing columns: {sorted(missing)}"
            )

        rows = list(reader)

    windows, sources, summary = analyze_rows(
        rows, window_seconds=window_seconds
    )

    def write_csv(filename, records):
        if not records:
            return

        with (output_dir / filename).open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(records[0].keys())
            )
            writer.writeheader()
            writer.writerows(records)

    write_csv("window_statistics.csv", windows)
    write_csv("source_window_statistics.csv", sources)

    summary["input_file"] = str(input_path)
    summary["source_window_records"] = len(sources)

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Analyze network flows in fixed time windows."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window-seconds", type=int, default=5)

    args = parser.parse_args()

    summary = analyze_file(
        args.input,
        args.output_dir,
        args.window_seconds
    )

    print("TIME-WINDOW ANALYSIS COMPLETED")
    print("Total flows:", summary["total_flows"])
    print("Windows:", summary["number_of_windows"])
    print(
        "Average flows/window:",
        round(summary["average_flows_per_window"], 3)
    )
    print("Maximum flows/window:", summary["maximum_flows_per_window"])
    print("Output directory:", args.output_dir)


if __name__ == "__main__":
    main()
