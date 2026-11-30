import csv
from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "data" / "sensor_readings.csv"

WINDOW_SIZE = 10


def load_readings():
    with CSV_FILE.open("r", newline="") as file:
        return list(csv.DictReader(file))


def main():
    readings = load_readings()

    if not readings:
        print("No sensor readings available.")
        return

    temperatures = [float(row["temperature_c"]) for row in readings]
    humidities = [float(row["humidity_pct"]) for row in readings]
    sequences = [int(row["sequence"]) for row in readings]

    latest = readings[-1]

    print("\n===== SMART HOME SENSOR REPORT =====")
    print(f"Total readings       : {len(readings)}")
    print(f"Device ID            : {latest['device_id']}")
    print(f"Latest timestamp     : {latest['received_at']}")

    print("\n--- Latest readings ---")
    print(f"Temperature          : {temperatures[-1]:.2f} °C")
    print(f"Humidity             : {humidities[-1]:.2f} %")

    print("\n--- Temperature statistics ---")
    print(f"Average              : {mean(temperatures):.2f} °C")
    print(f"Minimum              : {min(temperatures):.2f} °C")
    print(f"Maximum              : {max(temperatures):.2f} °C")

    print("\n--- Humidity statistics ---")
    print(f"Average              : {mean(humidities):.2f} %")
    print(f"Minimum              : {min(humidities):.2f} %")
    print(f"Maximum              : {max(humidities):.2f} %")

    rolling_temp = temperatures[-WINDOW_SIZE:]
    rolling_humidity = humidities[-WINDOW_SIZE:]

    print(f"\n--- Last {len(rolling_temp)} readings: rolling averages ---")
    print(f"Temperature          : {mean(rolling_temp):.2f} °C")
    print(f"Humidity             : {mean(rolling_humidity):.2f} %")

    duplicates = len(sequences) - len(set(sequences))
    gaps = sum(
        max(0, sequences[i] - sequences[i - 1] - 1)
        for i in range(1, len(sequences))
    )

    print("\n--- Data quality ---")
    print(f"Duplicate sequences  : {duplicates}")
    print(f"Missing sequence IDs : {gaps}")
    print("====================================")


if __name__ == "__main__":
    main()
