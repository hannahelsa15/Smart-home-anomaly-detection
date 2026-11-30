import csv
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from getpass import getpass

import paho.mqtt.client as mqtt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

CSV_FILE = DATA_DIR / "sensor_readings.csv"
LOG_FILE = LOG_DIR / "sensor_collector.log"

BROKER_HOST = "192.168.29.158"
BROKER_PORT = 1883
MQTT_USERNAME = "esp32_node"
MQTT_TOPIC = "smarthome/sensors/esp32_01"
CLIENT_ID = "raspberry_pi_sensor_collector"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("sensor_collector")

CSV_FIELDS = [
    "received_at",
    "device_id",
    "sequence",
    "temperature_c",
    "humidity_pct"
]


def initialize_csv():
    if not CSV_FILE.exists() or CSV_FILE.stat().st_size == 0:
        with CSV_FILE.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported schema version")

    if payload.get("device_id") != "esp32_01":
        raise ValueError("Unexpected device ID")

    sequence = payload.get("sequence")
    temperature = payload.get("temperature_c")
    humidity = payload.get("humidity_pct")

    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError("Invalid sequence number")

    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("Invalid temperature")

    if isinstance(humidity, bool) or not isinstance(humidity, (int, float)):
        raise ValueError("Invalid humidity")

    if not -40 <= temperature <= 80:
        raise ValueError("Temperature outside accepted range")

    if not 0 <= humidity <= 100:
        raise ValueError("Humidity outside accepted range")

    return sequence, float(temperature), float(humidity)


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        logger.info("Connected to MQTT broker")
        client.subscribe(MQTT_TOPIC, qos=1)
        logger.info("Subscribed to %s", MQTT_TOPIC)
    else:
        logger.error("MQTT connection failed: %s", reason_code)

def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
    if reason_code == 0:
        logger.info("Disconnected from MQTT broker normally")
    else:
        logger.warning(
            "MQTT connection lost | Reason code: %s",
            reason_code
        )

def on_message(client, userdata, message):
    try:
        payload = json.loads(message.payload.decode("utf-8"))

        sequence, temperature, humidity = validate_payload(payload)

        row = {
            "received_at": datetime.now(timezone.utc).isoformat(),
            "device_id": payload["device_id"],
            "sequence": sequence,
            "temperature_c": temperature,
            "humidity_pct": humidity
        }

        with CSV_FILE.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writerow(row)

        logger.info(
            "Received | Sequence: %d | Temperature: %.2f C | Humidity: %.2f%%",
            sequence, temperature, humidity
        )

    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        logger.warning("Rejected MQTT message: %s", error)
    except Exception:
        logger.exception("Unexpected message processing error")


def main():
    initialize_csv()

    password = os.environ.get("MQTT_PASSWORD")
    if not password:
        password = getpass("Enter MQTT password: ")

    if not password:
        raise SystemExit("MQTT password cannot be empty")

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=CLIENT_ID,
        protocol=mqtt.MQTTv311
    )

    client.username_pw_set(MQTT_USERNAME, password)
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    logger.info("Starting sensor collector")
    logger.info("Broker: %s:%s", BROKER_HOST, BROKER_PORT)
    logger.info("Data file: %s", CSV_FILE)

    try:
        client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
        client.loop_forever()
    except KeyboardInterrupt:
        logger.info("Collector stopped by user")
    except Exception:
        logger.exception("Collector stopped due to an error")
        raise
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
