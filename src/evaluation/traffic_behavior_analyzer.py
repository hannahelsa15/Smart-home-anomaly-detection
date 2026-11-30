import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


WINDOW_COLUMNS = {
    "window_start_utc",
    "flow_count",
    "unique_source_count",
    "unique_destination_port_count"
}

SOURCE_COLUMNS = {
    "window_start_utc",
    "src_ip",
    "flow_count",
    "unique_destination_port_count"
}


def read_csv(path, required_columns):
    path = Path(path)

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing columns: {sorted(missing)}"
            )

        rows = list(reader)

    return rows


def percentile(values, percentile_value):
    """Calculate a nearest-rank percentile."""
    if not values:
        return 0

    if not 0 < percentile_value <= 100:
        raise ValueError("Percentile must be greater than 0 and <= 100")

    ordered = sorted(values)
    rank = math.ceil((percentile_value / 100) * len(ordered))
    return ordered[max(0, rank - 1)]


def write_csv(path, rows, fieldnames):
    path = Path(path)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_behavior(
    window_rows,
    source_rows,
    percentile_value=95
):
    if not 0 < percentile_value <= 100:
        raise ValueError("Percentile must be greater than 0 and <= 100")

    windows = []

    for row in window_rows:
        windows.append({
            "window_start_utc": row["window_start_utc"],
            "flow_count": int(row["flow_count"]),
            "unique_source_count": int(row["unique_source_count"]),
            "unique_destination_port_count": int(
                row["unique_destination_port_count"]
            )
        })

    windows.sort(
        key=lambda row: datetime.fromisoformat(
            row["window_start_utc"]
        )
    )

    sources = []

    for row in source_rows:
        sources.append({
            "window_start_utc": row["window_start_utc"],
            "src_ip": row["src_ip"],
            "flow_count": int(row["flow_count"]),
            "unique_destination_port_count": int(
                row["unique_destination_port_count"]
            )
        })

    # 1. Busy-window analysis
    flow_counts = [row["flow_count"] for row in windows]
    busy_threshold = percentile(flow_counts, percentile_value)

    busy_windows = []

    for row in windows:
        if row["flow_count"] >= busy_threshold:
            result = dict(row)
            result["busy_reference_threshold"] = busy_threshold
            result["reference_percentile"] = percentile_value
            busy_windows.append(result)

    # 2. Source activity analysis
    source_totals = defaultdict(int)
    source_peak = defaultdict(int)
    source_active_windows = defaultdict(int)

    for row in sources:
        ip = row["src_ip"]
        source_totals[ip] += row["flow_count"]
        source_peak[ip] = max(
            source_peak[ip], row["flow_count"]
        )
        source_active_windows[ip] += 1

    high_activity_sources = []

    for ip, total in source_totals.items():
        high_activity_sources.append({
            "src_ip": ip,
            "total_flows": total,
            "active_windows": source_active_windows[ip],
            "peak_flows_in_one_window": source_peak[ip]
        })

    high_activity_sources.sort(
        key=lambda row: (
            row["total_flows"],
            row["peak_flows_in_one_window"]
        ),
        reverse=True
    )

    # 3. Destination-port diversity changes
    diversity_changes = []

    for previous, current in zip(windows, windows[1:]):
        previous_count = previous["unique_destination_port_count"]
        current_count = current["unique_destination_port_count"]
        change = current_count - previous_count

        diversity_changes.append({
            "previous_window_utc": previous["window_start_utc"],
            "current_window_utc": current["window_start_utc"],
            "previous_unique_ports": previous_count,
            "current_unique_ports": current_count,
            "change_in_unique_ports": change,
            "absolute_change": abs(change),
            "change_direction": (
                "increase" if change > 0
                else "decrease" if change < 0
                else "no_change"
            )
        })

    absolute_changes = [
        row["absolute_change"] for row in diversity_changes
    ]

    diversity_threshold = percentile(
        absolute_changes, percentile_value
    )

    for row in diversity_changes:
        row["significant_change"] = (
            row["absolute_change"] > 0
            and row["absolute_change"] >= diversity_threshold
        )

    significant_changes = [
        row for row in diversity_changes
        if row["significant_change"]
    ]

    significant_changes.sort(
        key=lambda row: row["absolute_change"],
        reverse=True
    )

    # 4. Summary
    summary = {
        "analysis_type": "Offline traffic behavior and trend analysis",
        "reference_percentile": percentile_value,
        "total_windows_analyzed": len(windows),
        "total_source_window_records": len(sources),
        "busy_window_reference_threshold": busy_threshold,
        "busy_windows_count": len(busy_windows),
        "unique_source_ips": len(source_totals),
        "top_10_sources": high_activity_sources[:10],
        "destination_port_diversity": {
            "windows_compared": len(diversity_changes),
            "reference_change_threshold": diversity_threshold,
            "significant_changes_count": len(significant_changes),
            "largest_absolute_change": max(
                absolute_changes, default=0
            )
        },
        "interpretation": (
            "These are statistical traffic indicators, not proof "
            "of malicious activity. Consecutive observed windows "
            "are compared; gaps in capture time are not filled."
        )
    }

    return (
        busy_windows,
        high_activity_sources,
        diversity_changes,
        significant_changes,
        summary
    )


def analyze_files(window_path, source_path, output_dir, percentile_value=95):
    window_rows = read_csv(window_path, WINDOW_COLUMNS)
    source_rows = read_csv(source_path, SOURCE_COLUMNS)

    (
        busy_windows,
        high_activity_sources,
        diversity_changes,
        significant_changes,
        summary
    ) = analyze_behavior(
        window_rows,
        source_rows,
        percentile_value
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        output_dir / "busy_windows.csv",
        busy_windows,
        [
            "window_start_utc",
            "flow_count",
            "unique_source_count",
            "unique_destination_port_count",
            "busy_reference_threshold",
            "reference_percentile"
        ]
    )

    write_csv(
        output_dir / "high_activity_sources.csv",
        high_activity_sources,
        [
            "src_ip",
            "total_flows",
            "active_windows",
            "peak_flows_in_one_window"
        ]
    )

    write_csv(
        output_dir / "port_diversity_changes.csv",
        diversity_changes,
        [
            "previous_window_utc",
            "current_window_utc",
            "previous_unique_ports",
            "current_unique_ports",
            "change_in_unique_ports",
            "absolute_change",
            "change_direction",
            "significant_change"
        ]
    )

    write_csv(
        output_dir / "significant_port_changes.csv",
        significant_changes,
        [
            "previous_window_utc",
            "current_window_utc",
            "previous_unique_ports",
            "current_unique_ports",
            "change_in_unique_ports",
            "absolute_change",
            "change_direction",
            "significant_change"
        ]
    )

    summary["window_statistics_file"] = str(window_path)
    summary["source_statistics_file"] = str(source_path)

    (output_dir / "behavior_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Offline network traffic behavior and trend analyzer."
    )

    parser.add_argument("--windows", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--percentile", type=float, default=95)

    args = parser.parse_args()

    summary = analyze_files(
        args.windows,
        args.sources,
        args.output_dir,
        args.percentile
    )

    print("TRAFFIC BEHAVIOR ANALYSIS COMPLETED")
    print("Windows analyzed:", summary["total_windows_analyzed"])
    print("Source-window records:", summary["total_source_window_records"])
    print("Busy-window reference threshold:",
          summary["busy_window_reference_threshold"])
    print("Busy windows:", summary["busy_windows_count"])
    print("Unique source IPs:", summary["unique_source_ips"])
    print("Significant port-diversity changes:",
          summary["destination_port_diversity"]["significant_changes_count"])
    print("Output directory:", args.output_dir)


if __name__ == "__main__":
    main()
