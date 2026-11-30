
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("live_sessions/session_20261120_01")

CORRELATION_DIR = BASE / "unified_security_analysis_v1"
INVESTIGATION_DIR = BASE / "anomaly_investigation_report_v1"
TREND_DIR = BASE / "network_activity_trend_analysis_v1"
BEHAVIOR_DIR = BASE / "traffic_behavior_analysis_v1"
TIME_DIR = BASE / "time_window_validation_v1/analysis"

OUTPUT = BASE / "consolidated_security_summary_v1"

def read_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)

    correlation = read_csv(
        CORRELATION_DIR / "flow_correlation.csv"
    )
    anomaly_events = read_csv(
        CORRELATION_DIR / "correlated_anomaly_events.csv"
    )
    investigation = read_json(
        INVESTIGATION_DIR / "investigation_summary.json"
    )
    investigation_sources = read_csv(
        INVESTIGATION_DIR / "source_summary.csv"
    )
    trend = read_json(TREND_DIR / "trend_summary.json")
    source_activity = read_csv(
        TREND_DIR / "source_ip_activity.csv"
    )
    destination_activity = read_csv(
        TREND_DIR / "destination_ip_activity.csv"
    )
    port_activity = read_csv(
        TREND_DIR / "destination_port_activity.csv"
    )
    window_trends = read_csv(
        TREND_DIR / "network_window_trends.csv"
    )
    behavior = read_json(
        BEHAVIOR_DIR / "behavior_summary.json"
    )
    time_windows = read_csv(
        TIME_DIR / "window_statistics.csv"
    )

    # Recalculate core counts directly from the correlated records.
    status_counts = Counter(
        row["prediction"] for row in correlation
    )
    label_counts = Counter(
        row["correlation_label"] for row in correlation
    )

    total_flows = len(correlation)
    normal = status_counts["NORMAL"]
    anomalies = status_counts["ANOMALY"]
    excluded = status_counts["EXCLUDED"]
    invalid = status_counts["INVALID"]
    scored = normal + anomalies

    anomaly_rate = (
        anomalies / scored * 100 if scored else 0.0
    )

    # Confirm the upstream outputs agree before producing the report.
    if total_flows != 3260:
        raise ValueError(f"Unexpected flow count: {total_flows}")

    if status_counts != Counter({
        "NORMAL": 2942,
        "ANOMALY": 50,
        "EXCLUDED": 268
    }):
        raise ValueError(
            f"Unexpected prediction status counts: {dict(status_counts)}"
        )

    if len(anomaly_events) != anomalies:
        raise ValueError("Anomaly event count mismatch")

    if investigation["input_flow_count"] != total_flows:
        raise ValueError("Investigation input flow count mismatch")

    if investigation["input_anomaly_count"] != anomalies:
        raise ValueError("Investigation anomaly count mismatch")

    if trend["input_flow_count"] != total_flows:
        raise ValueError("Trend analyzer flow count mismatch")

    if trend["prediction_status_counts"] != dict(status_counts):
        raise ValueError("Trend status counts mismatch")

    if len(window_trends) != trend["observed_window_count"]:
        raise ValueError("Trend window count mismatch")

    if len(time_windows) != trend["observed_window_count"]:
        raise ValueError(
            "Time-window analyzer and trend analyzer window counts differ"
        )

    # Top activity tables are derived from the validated trend outputs.
    top_sources = []
    for rank, row in enumerate(source_activity[:10], start=1):
        top_sources.append({
            "rank": rank,
            "src_ip": row["src_ip"],
            "flow_count": int(row["flow_count"]),
            "anomaly_count": int(row["anomaly_count"]),
            "excluded_count": int(row["excluded_count"]),
            "total_bytes": int(row["total_bytes"]),
            "unique_destinations": int(row["unique_destinations"]),
            "unique_destination_ports": int(
                row["unique_destination_ports"]
            )
        })

    top_ports = []
    for rank, row in enumerate(port_activity[:10], start=1):
        top_ports.append({
            "rank": rank,
            "dst_port": row["dst_port"],
            "flow_count": int(row["flow_count"]),
            "anomaly_count": int(row["anomaly_count"]),
            "excluded_count": int(row["excluded_count"]),
            "unique_source_ips": int(row["unique_source_ips"]),
            "unique_destination_ips": int(
                row["unique_destination_ips"]
            ),
            "protocols": row["protocols"]
        })

    anomaly_sources = []
    for row in investigation_sources:
        anomaly_sources.append({
            "src_ip": row["src_ip"],
            "anomaly_count": int(row["anomaly_count"]),
            "first_seen": row["first_seen"],
            "last_seen": row["last_seen"],
            "unique_destinations": int(row["unique_destinations"]),
            "unique_destination_ports": int(
                row["unique_destination_ports"]
            ),
            "maximum_anomaly_score": float(
                row["maximum_anomaly_score"]
            ),
            "assessment": row["assessment"]
        })

    # Identify peak observed window, not an inferred continuous interval.
    peak_window = max(
        window_trends,
        key=lambda row: int(row["flow_count"])
    )

    # Count windows with anomalies and busy windows from the validated
    # window-level output.
    windows_with_anomalies = sum(
        int(row["anomaly_count"]) > 0 for row in window_trends
    )
    busy_windows = sum(
        int(row["flow_count"]) >= int(
            behavior["busy_window_reference_threshold"]
        )
        for row in window_trends
    )

    summary = {
        "report_name": "Consolidated Security Monitoring Summary",
        "data_scope": "Offline analysis of the fixed 3260-flow snapshot",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_traffic": {
            "total_flows": total_flows,
            "unique_source_ips": trend["unique_source_ips"],
            "unique_destination_ips": trend["unique_destination_ips"],
            "unique_destination_ports": trend["unique_destination_ports"],
            "observed_five_second_windows": trend["observed_window_count"],
            "average_flows_per_observed_window":
                trend["average_flows_per_observed_window"],
            "maximum_flows_in_observed_window":
                trend["maximum_flows_in_observed_window"],
            "peak_window_start_utc": peak_window["window_start_utc"],
            "peak_window_flow_count": int(peak_window["flow_count"])
        },
        "prediction_results": {
            "status_counts": dict(status_counts),
            "correlation_label_counts": dict(label_counts),
            "model_scored_flows": scored,
            "excluded_not_scored_flows": excluded,
            "invalid_flows": invalid,
            "anomaly_rate_among_scored_flows_percent":
                round(anomaly_rate, 4)
        },
        "anomaly_investigation": {
            "anomaly_events": anomalies,
            "unique_anomaly_sources":
                investigation["unique_anomaly_sources"],
            "unique_source_destination_services":
                investigation["unique_source_destination_services"],
            "known_benign_controlled_test_events":
                investigation["known_benign_controlled_test_events"],
            "events_requiring_review":
                investigation["events_requiring_review"],
            "anomaly_score_statistics":
                investigation["anomaly_score"],
            "context_indicator_event_counts":
                investigation["context_indicator_event_counts"]
        },
        "traffic_behavior": {
            "busy_window_reference_threshold_flows":
                behavior["busy_window_reference_threshold"],
            "busy_windows": busy_windows,
            "significant_port_diversity_changes":
                behavior["destination_port_diversity"]["significant_changes_count"],
            "source_activity_ranking_definition":
                "Top sources ranked by total flow count in the analyzed snapshot"
        },
        "trend_analysis": {
            "windows_containing_anomalies": windows_with_anomalies,
            "total_source_bytes": trend["total_src_bytes"],
            "total_destination_bytes": trend["total_dst_bytes"],
            "total_bytes": trend["total_bytes"],
            "protocol_counts": trend["protocol_counts"]
        },
        "top_activity_sources": top_sources,
        "top_destination_ports": top_ports,
        "anomaly_source_summary": anomaly_sources,
        "interpretation_and_limitations": [
            "ANOMALY means flagged by the Isolation Forest threshold; it does not prove malicious intent.",
            "EXCLUDED flows were intentionally not scored and must not be counted as NORMAL.",
            "The known benign controlled HTTP test is identified separately.",
            "HIGH_ACTIVITY_SOURCE refers to a source ranked in the top 10 over the full analyzed snapshot, not necessarily a local burst.",
            "BUSY_WINDOW and SIGNIFICANT_PORT_CHANGE are contextual indicators, not proof of an attack.",
            "This report summarizes a fixed historical capture and is not a live monitoring feed."
        ]
    }

    (OUTPUT / "consolidated_security_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    write_csv(
        OUTPUT / "top_activity_sources.csv",
        top_sources,
        list(top_sources[0].keys()) if top_sources else []
    )
    write_csv(
        OUTPUT / "top_destination_ports.csv",
        top_ports,
        list(top_ports[0].keys()) if top_ports else []
    )
    write_csv(
        OUTPUT / "anomaly_source_summary.csv",
        anomaly_sources,
        list(anomaly_sources[0].keys()) if anomaly_sources else []
    )

    lines = [
        "CONSOLIDATED SECURITY MONITORING SUMMARY",
        "=" * 48,
        "",
        "DATA SCOPE",
        "Offline analysis of the fixed 3260-flow snapshot.",
        "",
        "OVERALL TRAFFIC",
        f"Total flows: {total_flows}",
        f"Unique source IPs: {trend['unique_source_ips']}",
        f"Unique destination IPs: {trend['unique_destination_ips']}",
        f"Unique destination ports: {trend['unique_destination_ports']}",
        f"Observed five-second windows: {trend['observed_window_count']}",
        f"Average flows per observed window: {trend['average_flows_per_observed_window']:.3f}",
        f"Maximum flows in one observed window: {trend['maximum_flows_in_observed_window']}",
        "",
        "PREDICTION RESULTS",
        f"NORMAL: {normal}",
        f"ANOMALY: {anomalies}",
        f"EXCLUDED (not scored): {excluded}",
        f"INVALID: {invalid}",
        f"Model-scored flows: {scored}",
        f"Anomaly rate among scored flows: {anomaly_rate:.4f}%",
        "",
        "ANOMALY INVESTIGATION",
        f"Unique anomaly sources: {investigation['unique_anomaly_sources']}",
        f"Known benign controlled test events: {investigation['known_benign_controlled_test_events']}",
        f"Events requiring review: {investigation['events_requiring_review']}",
        "",
        "TRAFFIC BEHAVIOR",
        f"Busy-window threshold: {behavior['busy_window_reference_threshold']} flows",
        f"Busy windows: {busy_windows}",
        f"Significant port-diversity changes: {behavior['destination_port_diversity']['significant_changes_count']}",
        "",
        "IMPORTANT INTERPRETATION",
        "An Isolation Forest anomaly is not proof of malicious activity.",
        "Excluded dashboard flows were not scored and are not NORMAL predictions.",
        "Context indicators support investigation but do not establish an attack.",
        "This report describes a fixed capture, not live monitoring.",
        "",
        f"Output folder: {OUTPUT}"
    ]

    (OUTPUT / "consolidated_security_summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("========== CONSOLIDATED SECURITY SUMMARY ==========")
    print("Total flows:", total_flows)
    print("Prediction counts:", dict(status_counts))
    print("Model-scored flows:", scored)
    print("Anomaly rate among scored flows:", f"{anomaly_rate:.4f}%")
    print("Unique source IPs:", trend["unique_source_ips"])
    print("Unique destination IPs:", trend["unique_destination_ips"])
    print("Unique destination ports:", trend["unique_destination_ports"])
    print("Observed windows:", trend["observed_window_count"])
    print("Windows containing anomalies:", windows_with_anomalies)
    print("Busy windows:", busy_windows)
    print("Significant port changes:",
          behavior["destination_port_diversity"]["significant_changes_count"])
    print("\nOutput directory:", OUTPUT)
    print("Created:")
    for name in (
        "consolidated_security_summary.json",
        "consolidated_security_summary.txt",
        "top_activity_sources.csv",
        "top_destination_ports.csv",
        "anomaly_source_summary.csv"
    ):
        print(" -", name)

if __name__ == "__main__":
    main()
