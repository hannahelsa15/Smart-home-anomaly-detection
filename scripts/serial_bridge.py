import os
import time
import json
import serial
import paho.mqtt.client as mqtt
from pathlib import Path

# Paths & Configuration
_ML_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = _ML_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
SERIAL_LOG_PATH = LOGS_DIR / "serial_monitor.log"

SERIAL_PORT = "/dev/ttyACM0"
BAUD_RATE = 115200
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC = "smarthome/telemetry/ESP32_SmartPlug"

def log_to_serial_monitor(message: str):
    """Appends raw serial traffic to the dashboard serial monitor log file."""
    timestamp = time.strftime("%H:%M:%S")
    formatted_msg = f"[{timestamp}] {message}\n"
    try:
        with open(SERIAL_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(formatted_msg)
    except Exception:
        pass

def main():
    print(f"Connecting to MQTT broker at {MQTT_BROKER}:{MQTT_PORT}...")
    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2 if hasattr(mqtt, "CallbackAPIVersion") else mqtt.MQTTv311)
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    mqtt_client.loop_start()

    print(f"Opening serial connection on {SERIAL_PORT} at {BAUD_RATE} baud...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)  # Allow serial connection to settle
    except Exception as e:
        print(f"[ERROR] Could not open serial port {SERIAL_PORT}: {e}")
        return

    ser.reset_input_buffer()
    print("Serial bridge is LIVE. Forwarding telemetry to MQTT and Serial Monitor log...")

    try:
        while True:
            if ser.in_waiting > 0:
                raw_line = ser.readline()
                try:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue

                    # Validate if it's clean JSON telemetry
                    if line.startswith("{") and line.endswith("}"):
                        data = json.loads(line)
                        device_id = data.get("device_id", "ESP32_SmartPlug")
                        
                        # Publish to MQTT topic
                        topic = f"smarthome/telemetry/{device_id}"
                        mqtt_client.publish(topic, json.dumps(data))
                        
                        print(f"Forwarding and logging: {line}")
                        log_to_serial_monitor(line)
                    else:
                        # Log non-JSON debug prints from ESP32 as well
                        log_to_serial_monitor(f"DEBUG: {line}")
                except json.JSONDecodeError:
                    log_to_serial_monitor(f"MALFORMED: {raw_line.decode('utf-8', errors='ignore').strip()}")
                except Exception as ex:
                    print(f"[WARNING] Parse error: {ex}")
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nStopping serial bridge...")
        ser.close()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        print("Serial bridge stopped cleanly.")

if __name__ == "__main__":
    main()
