import csv
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("live_sessions/session_20261120_01")

REQUIRED_FILES = [
    BASE / "time_window_validation_v1/flows_snapshot.csv",
    BASE / "time_window_validation_v1/analysis/window_statistics.csv",
    BASE / "time_window_validation_v1/analysis/source_window_statistics.csv",
    BASE / "traffic_behavior_analysis_v1/behavior_summary.json",
    BASE / "traffic_behavior_analysis_v1/high_activity_sources.csv",
    BASE / "traffic_behavior_analysis_v1/significant_port_changes.csv",
    BASE / "unified_security_analysis_v1/flow_correlation.csv",
    BASE / "unified_security_analysis_v1/correlated_anomaly_events.csv",
    BASE / "unified_security_analysis_v1/correlation_summary.json",
    BASE / "anomaly_investigation_report_v1/investigation_summary.json",
    BASE / "anomaly_investigation_report_v1/anomaly_timeline.csv",
    BASE / "network_activity_trend_analysis_v1/trend_summary.json",
    BASE / "network_activity_trend_analysis_v1/network_window_trends.csv",
    BASE / "consolidated_security_summary_v1/consolidated_security_summary.json",
    BASE / "consolidated_security_summary_v1/consolidated_security_summary.txt",
    BASE / "consolidated_security_summary_v1/top_activity_sources.csv",
    BASE / "consolidated_security_summary_v1/top_destination_ports.csv",
    BASE / "consolidated_security_summary_v1/anomaly_source_summary.csv",
]

SSH_SUMMARY = BASE / "ssh_aware_analysis_v1/ssh_aware_summary.json"
SSH_FLOWS = BASE / "ssh_aware_analysis_v1/ssh_aware_flow_analysis.csv"

VALIDATOR = Path(
    "src/evaluation/validate_consolidated_security_summary.py"
)


def validate_ssh_aware_outputs():
    """Read-only consistency checks for the SSH-aware analysis outputs."""
    errors = []

    try:
        with SSH_SUMMARY.open(encoding="utf-8") as f:
            summary = json.load(f)

        with SSH_FLOWS.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        required_summary_fields = [
            "total_flows",
            "classification_counts",
            "ssh_flow_count",
            "ssh_anomaly_count",
            "trusted_peer_flow_count",
            "trusted_peer_anomaly_count",
            "missing_predictions",
            "duplicate_flow_keys",
            "duplicate_prediction_keys",
        ]

        for field in required_summary_fields:
            if field not in summary:
                errors.append(f"SSH summary missing field: {field}")

        if errors:
            return errors

        if len(rows) != summary["total_flows"]:
            errors.append("SSH CSV row count does not match summary total.")

        actual_classifications = Counter(
            row.get("ssh_classification", "") for row in rows
        )
        expected_classifications = summary["classification_counts"]

        if dict(actual_classifications) != expected_classifications:
            errors.append("SSH classification counts do not match CSV.")

        ssh_rows = [
            row for row in rows
            if row.get("ssh_classification") != "NON_SSH"
        ]

        anomaly_rows = [
            row for row in ssh_rows
            if row.get("original_prediction") == "ANOMALY"
        ]

        trusted_rows = [
            row for row in rows
            if row.get("ssh_classification") == "AUTHORIZED_SSH_CANDIDATE"
        ]

        trusted_anomalies = [
            row for row in trusted_rows
            if row.get("original_prediction") == "ANOMALY"
        ]

        checks = {
            "SSH flow count": (
                len(ssh_rows), summary["ssh_flow_count"]
            ),
            "SSH anomaly count": (
                len(anomaly_rows), summary["ssh_anomaly_count"]
            ),
            "Trusted peer flow count": (
                len(trusted_rows), summary["trusted_peer_flow_count"]
            ),
            "Trusted peer anomaly count": (
                len(trusted_anomalies),
                summary["trusted_peer_anomaly_count"],
            ),
        }

        for label, (actual, expected) in checks.items():
            if actual != expected:
                errors.append(
                    f"{label} mismatch: CSV={actual}, summary={expected}"
                )

        if summary["missing_predictions"] != 0:
            errors.append("SSH analysis reports missing predictions.")

        if summary["duplicate_flow_keys"] != 0:
            errors.append("SSH analysis reports duplicate flow keys.")

        if summary["duplicate_prediction_keys"] != 0:
            errors.append("SSH analysis reports duplicate prediction keys.")

        if any(not row.get("original_prediction") for row in rows):
            errors.append("SSH CSV contains an empty original prediction.")

    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        errors.append(f"SSH analysis validation error: {exc}")

    return errors


def main():
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    log_dir = Path("evaluation_pipeline_runs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{timestamp}.txt"

    lines = [
        "EVALUATION PIPELINE VALIDATION",
        f"Started UTC: {datetime.now(timezone.utc).isoformat()}",
        "Mode: READ-ONLY INPUT VALIDATION",
        "",
    ]

    failures = []

    for path in REQUIRED_FILES:
        exists = path.is_file()
        lines.append(f"{'PASS' if exists else 'FAIL'}: {path}")
        if not exists:
            failures.append(str(path))

    for path in (SSH_SUMMARY, SSH_FLOWS, VALIDATOR):
        exists = path.is_file()
        lines.append(f"{'PASS' if exists else 'FAIL'}: {path}")
        if not exists:
            failures.append(str(path))

    success = False

    if failures:
        lines.extend([
            "",
            "PIPELINE STOPPED: Required files are missing.",
            *failures,
        ])
    else:
        lines.extend([
            "",
            "Running SSH-aware analysis validation...",
        ])

        ssh_errors = validate_ssh_aware_outputs()

        if ssh_errors:
            lines.append("SSH-AWARE VALIDATION: FAIL")
            lines.extend(f"FAIL: {error}" for error in ssh_errors)
            lines.append("PIPELINE STOPPED before consolidated validation.")
        else:
            lines.append("SSH-AWARE VALIDATION: PASS")
            lines.extend([
                "SSH CSV and JSON summary are consistent.",
                "",
                "Running consolidated summary validator...",
                "",
            ])

            result = subprocess.run(
                [sys.executable, str(VALIDATOR)],
                capture_output=True,
                text=True,
                check=False,
            )

            lines.append(result.stdout)
            if result.stderr:
                lines.extend(["STDERR:", result.stderr])

            success = result.returncode == 0
            lines.append(
                "CONSOLIDATED VALIDATION: "
                + ("PASS" if success else "FAIL")
            )

    lines.extend([
        "",
        "Existing v1 analysis outputs were not regenerated.",
        "SSH-aware outputs were read only; original predictions were not changed.",
        "No live capture, model training, or prediction process was changed.",
        f"Finished UTC: {datetime.now(timezone.utc).isoformat()}",
        "FINAL RESULT: " + ("PASS" if success else "FAIL"),
    ])

    log_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))
    print("\nExecution log:", log_path)

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
