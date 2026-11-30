import argparse
import csv
import json
from collections import Counter
from pathlib import Path

KEY_FIELDS = (
    "timestamp", "src_ip", "src_port",
    "dst_ip", "dst_port", "protocol"
)

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def flow_key(row):
    return tuple(str(row.get(field, "")).strip() for field in KEY_FIELDS)

def is_tcp_ssh(row):
    return (
        row.get("protocol", "").upper() == "TCP"
        and (
            str(row.get("src_port", "")).strip() == "22"
            or str(row.get("dst_port", "")).strip() == "22"
        )
    )

def is_trusted_peer(row, laptop_ip, pi_ip):
    source = row.get("src_ip", "").strip()
    destination = row.get("dst_ip", "").strip()
    return (
        (source == laptop_ip and destination == pi_ip)
        or (source == pi_ip and destination == laptop_ip)
    )

def main():
    parser = argparse.ArgumentParser(
        description="Read-only SSH-aware anomaly evaluation"
    )
    parser.add_argument("--flows", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--laptop-ip", required=True)
    parser.add_argument("--pi-ip", required=True)
    args = parser.parse_args()

    flows_path = Path(args.flows)
    predictions_path = Path(args.predictions)
    output_dir = Path(args.output)

    if not flows_path.is_file() or not predictions_path.is_file():
        raise SystemExit("ERROR: Input CSV file not found.")

    flows = read_csv(flows_path)
    predictions = read_csv(predictions_path)

    if not flows or not predictions:
        raise SystemExit("ERROR: An input CSV is empty.")

    for name, rows in (("flows", flows), ("predictions", predictions)):
        missing = [field for field in KEY_FIELDS if field not in rows[0]]
        if missing:
            raise SystemExit(f"ERROR: {name} CSV missing columns: {missing}")

    prediction_map = {}
    duplicate_prediction_keys = 0

    for row in predictions:
        key = flow_key(row)
        if key in prediction_map:
            duplicate_prediction_keys += 1
        else:
            prediction_map[key] = row

    output_rows = []
    classifications = Counter()
    statuses = Counter()
    ssh_statuses = Counter()
    missing_predictions = 0
    duplicate_flow_keys = 0
    seen_flow_keys = set()

    for flow in flows:
        key = flow_key(flow)

        if key in seen_flow_keys:
            duplicate_flow_keys += 1
        seen_flow_keys.add(key)

        prediction = prediction_map.get(key)

        if prediction is None:
            missing_predictions += 1
            original_status = "MISSING_PREDICTION"
            score = ""
            threshold = ""
        else:
            original_status = prediction.get("prediction", "UNKNOWN")
            score = prediction.get("anomaly_score", "")
            threshold = prediction.get("threshold", "")

        if is_tcp_ssh(flow):
            if is_trusted_peer(flow, args.laptop_ip, args.pi_ip):
                classification = "AUTHORIZED_SSH_CANDIDATE"
            else:
                classification = "SSH_REQUIRES_REVIEW"
            ssh_statuses[(classification, original_status)] += 1
        else:
            classification = "NON_SSH"

        classifications[classification] += 1
        statuses[original_status] += 1

        output_rows.append({
            **flow,
            "ssh_classification": classification,
            "original_prediction": original_status,
            "anomaly_score": score,
            "threshold": threshold,
        })

    output_dir.mkdir(parents=True, exist_ok=False)

    output_csv = output_dir / "ssh_aware_flow_analysis.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(output_rows[0].keys()) if output_rows else
            list(flows[0].keys()) + [
                "ssh_classification", "original_prediction",
                "anomaly_score", "threshold"
            ]
        )
        writer.writeheader()
        writer.writerows(output_rows)

    ssh_rows = [
        row for row in output_rows
        if row["ssh_classification"] != "NON_SSH"
    ]
    ssh_anomalies = [
        row for row in ssh_rows
        if row["original_prediction"] == "ANOMALY"
    ]
    trusted_rows = [
        row for row in output_rows
        if row["ssh_classification"] == "AUTHORIZED_SSH_CANDIDATE"
    ]
    trusted_anomalies = [
        row for row in trusted_rows
        if row["original_prediction"] == "ANOMALY"
    ]

    summary = {
        "input_flows": str(flows_path),
        "input_predictions": str(predictions_path),
        "trusted_laptop_ipv6": args.laptop_ip,
        "raspberry_pi_ipv6": args.pi_ip,
        "total_flows": len(flows),
        "classification_counts": dict(classifications),
        "original_prediction_status_counts": dict(statuses),
        "ssh_flow_count": len(ssh_rows),
        "ssh_prediction_status_counts": dict(
            Counter(row["original_prediction"] for row in ssh_rows)
        ),
        "ssh_anomaly_count": len(ssh_anomalies),
        "trusted_peer_flow_count": len(trusted_rows),
        "trusted_peer_prediction_status_counts": dict(
            Counter(row["original_prediction"] for row in trusted_rows)
        ),
        "trusted_peer_anomaly_count": len(trusted_anomalies),
        "missing_predictions": missing_predictions,
        "duplicate_flow_keys": duplicate_flow_keys,
        "duplicate_prediction_keys": duplicate_prediction_keys,
        "interpretation": (
            "AUTHORIZED_SSH_CANDIDATE identifies TCP port 22 traffic "
            "between the supplied laptop and Pi IPv6 addresses. It is "
            "a contextual classification, not proof that every packet "
            "or action was authorized. Original model predictions are "
            "preserved and are not changed."
        ),
    }

    summary_path = output_dir / "ssh_aware_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    text_lines = [
        "SSH-AWARE ANOMALY EVALUATION",
        "============================",
        f"Total flows: {len(flows)}",
        f"SSH flows: {len(ssh_rows)}",
        f"SSH anomalies: {len(ssh_anomalies)}",
        f"Confirmed laptop/Pi endpoint candidate flows: {len(trusted_rows)}",
        f"Anomalies in those candidate flows: {len(trusted_anomalies)}",
        "",
        "Classification counts:",
    ]
    text_lines.extend(
        f"  {key}: {value}"
        for key, value in sorted(classifications.items())
    )
    text_lines.append("")
    text_lines.append("SSH prediction status counts:")
    text_lines.extend(
        f"  {key}: {value}"
        for key, value in sorted(
            Counter(row["original_prediction"] for row in ssh_rows).items()
        )
    )
    text_lines.extend([
        "",
        f"Missing predictions: {missing_predictions}",
        f"Duplicate flow keys: {duplicate_flow_keys}",
        f"Duplicate prediction keys: {duplicate_prediction_keys}",
        "",
        "NOTE: This analysis does not change or override any model prediction.",
        "The trusted endpoint label is contextual, not proof of benign activity.",
    ])

    (output_dir / "ssh_aware_summary.txt").write_text(
        "\n".join(text_lines) + "\n",
        encoding="utf-8"
    )

    print("\nSSH-AWARE ANALYSIS COMPLETE")
    print("============================")
    print(f"Total flows: {len(flows)}")
    print(f"Classification counts: {dict(classifications)}")
    print(f"SSH flows: {len(ssh_rows)}")
    print(f"SSH anomalies: {len(ssh_anomalies)}")
    print(f"Trusted endpoint candidate flows: {len(trusted_rows)}")
    print(f"Anomalies in candidate flows: {len(trusted_anomalies)}")
    print(f"Missing predictions: {missing_predictions}")
    print(f"Duplicate flow keys: {duplicate_flow_keys}")
    print(f"Duplicate prediction keys: {duplicate_prediction_keys}")
    print(f"\nOutput directory: {output_dir}")

if __name__ == "__main__":
    main()
