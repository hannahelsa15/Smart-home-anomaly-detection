from pathlib import Path
import csv

from flask import Flask, jsonify, render_template
from device_health import get_device_health

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sensor_readings.csv"

app = Flask(__name__)


def load_readings():
    readings = []

    if not DATA_FILE.exists():
        return readings

    with DATA_FILE.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                readings.append({
                    "received_at": row["received_at"],
                    "device_id": row["device_id"],
                    "sequence": int(row["sequence"]),
                    "temperature_c": float(row["temperature_c"]),
                    "humidity_pct": float(row["humidity_pct"])
                })
            except (KeyError, TypeError, ValueError):
                continue

    return readings


@app.route("/")
def dashboard():
    return render_template("index.html")


@app.route("/api/readings")
def api_readings():
    readings = load_readings()
    latest = readings[-1] if readings else None

    return jsonify({
        "device_id": latest["device_id"] if latest else "esp32_01",
        "total_readings": len(readings),
        "latest": latest,
        "history": readings[-300:],
        "device_health": get_device_health()
    })


@app.route("/api/device-health")
def api_device_health():
    return jsonify(get_device_health())



# Network IDS: read-only access to recorded flow predictions.
IDS_RESULTS_FILE = (
    BASE_DIR.parent
    / "live_sessions"
    / "session_20261124_02"
    / "results.csv"
)


@app.route("/api/network-ids")
def api_network_ids():
    from collections import Counter, deque
    from statistics import mean

    if not IDS_RESULTS_FILE.exists():
        return jsonify({
            "status": "unavailable",
            "message": "Network IDS results file not found.",
            "total_flows": 0,
            "predictions": {},
            "anomaly_count": 0,
            "anomaly_percentage": 0,
            "recent_flows": [],
            "recent_anomalies": [],
            "mean_inference_ms": None
        })

    counts = Counter()
    recent = deque(maxlen=50)
    anomalies = deque(maxlen=10)
    latencies = []
    total = 0
    latest_processed_at = None

    try:
        with IDS_RESULTS_FILE.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            reader = csv.DictReader(file)

            for row in reader:
                total += 1
                prediction = row.get("prediction", "UNKNOWN")
                counts[prediction] += 1
                latest_processed_at = row.get("processed_at") or latest_processed_at

                try:
                    latency = float(row.get("inference_ms", ""))
                    if latency >= 0:
                        latencies.append(latency)
                except (TypeError, ValueError):
                    pass

                recent.append(row)

                if prediction == "ANOMALY":
                    anomalies.append(row)

    except (OSError, csv.Error) as exc:
        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 500

    anomaly_count = counts.get("ANOMALY", 0)

    return jsonify({
        "status": "available",
        "data_source": "recorded_capture",
        "total_flows": total,
        "predictions": dict(counts),
        "anomaly_count": anomaly_count,
        "anomaly_percentage": round(
            anomaly_count / total * 100, 2
        ) if total else 0,
        "recent_flows": list(recent),
        "recent_anomalies": list(anomalies),
        "mean_inference_ms": round(mean(latencies), 3)
            if latencies else None,
        "latest_processed_at": latest_processed_at,
        "threshold_status": "PROVISIONAL"
    })


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "smart_home_dashboard"
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
