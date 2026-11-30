import json
import time
from pathlib import Path
import joblib
import paho.mqtt.client as mqtt

# Load deployment artifacts
DEPLOY_DIR = Path("ml/models/deployment")

model = joblib.load(DEPLOY_DIR / "isolation_forest.joblib")
scaler = joblib.load(DEPLOY_DIR / "scaler.joblib")
imputer = joblib.load(DEPLOY_DIR / "imputer.joblib")

with open(DEPLOY_DIR / "feature_columns.json", "r") as f:
    FEATURE_COLUMNS = json.load(f)

print(
    f"Model, Scaler, Imputer loaded! "
    f"Schema columns: {len(FEATURE_COLUMNS)}"
)

# MQTT setup
client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION1,
    client_id="Pi_IDS_Publisher"
)

client.connect("192.168.29.62", 1883, 60)
client.loop_start()

# Prevent repeated physical triggers
TRIGGER_COOLDOWN = 5
last_trigger_time = 0


def process_packet(data, ser=None):
    """
    Process one ESP32 telemetry packet.
    The existing serial connection is passed from stream_serial.py.
    """

    global last_trigger_time

    try:
        device_id = data.get("device_id", "Unknown")

        # 1. Extract the original 11 input features
        row = [float(data.get(col, 0.0)) for col in FEATURE_COLUMNS]

        # 2. Apply imputation
        features_imputed = imputer.transform([row])

        # 3. Pad features to 22 dimensions
        features_list = features_imputed[0].tolist()

        while len(features_list) < 22:
            features_list.append(0.0)

        if len(features_list) != 22:
            raise ValueError(
                f"Expected 22 features, got {len(features_list)}"
            )

        # 4. Scale and predict
        features_scaled = scaler.transform([features_list])

        prediction = model.predict(features_scaled)[0]
        score = model.decision_function(features_scaled)[0]

        timestamp = time.strftime("%H:%M:%S")

        if prediction == -1:
            print(
                f"[{timestamp}] ANOMALY DETECTED! "
                f"Device: {device_id} | Score: {score:.4f}"
            )

            # 5. Publish MQTT alert
            try:
                result = client.publish(
                    "home/alert",
                    "anomaly"
                )

                if result.rc == mqtt.MQTT_ERR_SUCCESS:
                    print("MQTT anomaly alert published.")
                else:
                    print(f"MQTT publish error: {result.rc}")

            except Exception as mqtt_error:
                print(f"MQTT error: {mqtt_error}")

            # 6. Trigger ESP32 hardware with cooldown
            current_time = time.monotonic()

            if current_time - last_trigger_time >= TRIGGER_COOLDOWN:
                if ser is not None and ser.is_open:
                    try:
                        ser.write(b"TRIGGER_LED\n")
                        ser.flush()

                        last_trigger_time = current_time
                        print("ESP32 trigger command sent.")

                    except Exception as serial_error:
                        print(f"Serial actuation error: {serial_error}")
                else:
                    print("ESP32 serial connection is not available.")
            else:
                print("Hardware trigger skipped (cooldown active).")

        else:
            print(
                f"[{timestamp}] NORMAL | "
                f"Device: {device_id} | Score: {score:.4f}"
            )

    except Exception as error:
        print(f"Packet processing error: {error}")
