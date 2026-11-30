import csv
import json
from pathlib import Path

ROOT = Path(
    "live_sessions/session_20261120_01/"
    "consolidated_security_summary_v1"
)

required_files = [
    "consolidated_security_summary.json",
    "consolidated_security_summary.txt",
    "top_activity_sources.csv",
    "top_destination_ports.csv",
    "anomaly_source_summary.csv",
]

checks = []

def check(name, condition):
    checks.append((name, bool(condition)))

# Required output files
check(
    "All five consolidated output files exist",
    all((ROOT / name).is_file() for name in required_files)
)

if not all((ROOT / name).is_file() for name in required_files):
    for name, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    raise SystemExit("Validation stopped: required files are missing.")

data = json.loads(
    (ROOT / "consolidated_security_summary.json").read_text()
)
report = (ROOT / "consolidated_security_summary.txt").read_text()

prediction = data["prediction_results"]
counts = prediction["status_counts"]

normal = counts["NORMAL"]
anomaly = counts["ANOMALY"]
excluded = counts["EXCLUDED"]
scored = normal + anomaly
expected_rate = anomaly / scored * 100
reported_rate = prediction["anomaly_rate_among_scored_flows_percent"]

check("Total flow count is 3260", data["overall_traffic"]["total_flows"] == 3260)
check(
    "Prediction status counts are correct",
    normal == 2942 and anomaly == 50 and excluded == 268
)
check(
    "Scored-flow denominator excludes EXCLUDED flows",
    prediction["model_scored_flows"] == scored == 2992
)
check(
    "Excluded-flow count is preserved separately",
    prediction["excluded_not_scored_flows"] == excluded
)
check(
    "Anomaly rate matches scored-flow denominator",
    round(reported_rate, 4) == round(expected_rate, 4)
)
check(
    "Text summary contains excluded-flow count",
    "EXCLUDED (not scored): 268" in report
)
check(
    "Text summary contains anomaly rate",
    "1.6711%" in report
)
check(
    "Text summary explains anomaly interpretation",
    "not proof of malicious activity" in report.lower()
)
check(
    "Text summary distinguishes excluded flows",
    "must not be counted as NORMAL" in report
)
check(
    "Text summary explains contextual indicators",
    "not proof of an attack" in report
)

# Check CSV output row counts without modifying the files.
def csv_data_rows(filename):
    with (ROOT / filename).open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        return list(csv.DictReader(handle))

sources = csv_data_rows("top_activity_sources.csv")
ports = csv_data_rows("top_destination_ports.csv")
anomaly_sources = csv_data_rows("anomaly_source_summary.csv")

check("Top activity sources contains 10 rows", len(sources) == 10)
check("Top destination ports contains 10 rows", len(ports) == 10)
check("Anomaly source summary contains 2 rows", len(anomaly_sources) == 2)

print("========== CONSOLIDATED SUMMARY VALIDATOR ==========")
for name, passed in checks:
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

print("\nTotal checks:", len(checks))
print("Passed:", sum(passed for _, passed in checks))
print("Failed:", sum(not passed for _, passed in checks))
print("Scored flows:", scored)
print(f"Anomaly rate: {reported_rate:.4f}%")

if all(passed for _, passed in checks):
    print("\nALL CONSOLIDATED SUMMARY CHECKS PASSED")
else:
    raise SystemExit("\nVALIDATION FAILED")
