import csv
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sensor_readings.csv"
EVENT_FILE = BASE_DIR / "data" / "device_health_events.csv"
STATE_FILE = BASE_DIR / "data" / "device_health_state.csv"

STALE_AFTER_SECONDS = 10

EVENT_FIELDS = [
    "event",
    "event_time",
    "recovery_time",
    "duration_seconds"
]


def read_latest_reading():
    if not DATA_FILE.exists():
        return None

    with DATA_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    return rows[-1] if rows else None


def read_state():
    if not STATE_FILE.exists():
        return {"stale_since": ""}

    with STATE_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    return rows[-1] if rows else {"stale_since": ""}


def save_state(stale_since):
    with STATE_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["stale_since"])
        writer.writeheader()
        writer.writerow({"stale_since": stale_since})


def record_event(event, event_time, recovery_time="", duration=0):
    file_exists = EVENT_FILE.exists()

    with EVENT_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EVENT_FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "event": event,
            "event_time": event_time,
            "recovery_time": recovery_time,
            "duration_seconds": round(duration, 1)
        })


def get_device_health():
    latest = read_latest_reading()
    now = datetime.now(timezone.utc)
    state = read_state()
    stale_since = state.get("stale_since", "")

    if latest is None:
        return {
            "status": "WAITING",
            "last_seen": None,
            "age_seconds": None,
            "interruption_seconds": None
        }

    last_seen = datetime.fromisoformat(latest["received_at"])
    age = max(0.0, (now - last_seen).total_seconds())

    if age > STALE_AFTER_SECONDS:
        if not stale_since:
            stale_since = last_seen.isoformat()
            record_event("STALE_STARTED", stale_since)
            save_state(stale_since)

        interruption = max(
            0.0,
            (now - datetime.fromisoformat(stale_since)).total_seconds()
        )

        status = "STALE"

    else:
        if stale_since:
            start = datetime.fromisoformat(stale_since)
            duration = max(0.0, (now - start).total_seconds())

            record_event(
                "RECOVERED",
                stale_since,
                now.isoformat(),
                duration
            )
            save_state("")

        status = "ONLINE"
        interruption = 0.0

    return {
        "status": status,
        "last_seen": latest["received_at"],
        "age_seconds": round(age, 1),
        "interruption_seconds": round(interruption, 1)
    }


if __name__ == "__main__":
    print("===== DEVICE HEALTH CHECK =====")
    print(get_device_health())
