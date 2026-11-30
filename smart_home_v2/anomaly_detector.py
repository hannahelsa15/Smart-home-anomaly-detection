import csv
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "data" / "sensor_readings.csv"

WINDOW_SIZE = 30
MIN_HISTORY = 20
Z_SCORE_THRESHOLD = 3.0
STALE_AFTER_SECONDS = 10


def load_readings():
    with CSV_FILE.open("r", newline="") as file:
        return list(csv.DictReader(file))


def detect_deviation(value, history):
    if len(history) < MIN_HISTORY:
        return False, 0.0

    average = mean(history)
    deviation = pstdev(history)

    if deviation == 0:
        return value != average, float("inf") if value != average else 0.0

    z_score = abs(value - average) / deviation
    return z_score >= Z_SCORE_THRESHOLD, z_score


def main():
    readings = load_readings()

    print("\n===== SMART HOME ANOMALY DETECTOR =====")

    if not readings:
        print("No sensor data available.")
        return

    latest = readings[-1]

    temperature = float(latest["temperature_c"])
    humidity = float(latest["humidity_pct"])

    history = readings[-(WINDOW_SIZE + 1):-1]

    temp_history = [float(row["temperature_c"]) for row in history]
    humidity_history = [float(row["humidity_pct"]) for row in history]

    print(f"Device             : {latest['device_id']}")
    print(f"Latest temperature : {temperature:.2f} °C")
    print(f"Latest humidity    : {humidity:.2f} %")

    timestamp = datetime.fromisoformat(latest["received_at"])
    age = (datetime.now(timezone.utc) - timestamp).total_seconds()

    print("\n--- Sensor health ---")

    if age > STALE_AFTER_SECONDS:
        print(f"STALE DATA: Last reading was {age:.1f} seconds ago")
    else:
        print(f"Data stream active: Latest reading is {age:.1f} seconds old")

    if len(history) < MIN_HISTORY:
        print(f"Insufficient history: {len(history)} of {MIN_HISTORY} readings required")
        return

    temp_anomaly, temp_z = detect_deviation(temperature, temp_history)
    humidity_anomaly, humidity_z = detect_deviation(humidity, humidity_history)

    print("\n--- Statistical anomaly results ---")

    print(f"Temperature Z-score : {temp_z:.2f}")
    print(f"Humidity Z-score    : {humidity_z:.2f}")

    alerts = []

    if temp_anomaly:
        alerts.append("Unusual temperature deviation")

    if humidity_anomaly:
        alerts.append("Unusual humidity deviation")

    if alerts:
        print("\nANOMALY DETECTED")
        for alert in alerts:
            print(f"- {alert}")
    else:
        print("\nNo statistical anomalies detected.")

    print("\nNote: Statistical alerts are not proof of a dangerous condition.")
    print("Relay control is disabled.")
    print("========================================")


if __name__ == "__main__":
    main()
