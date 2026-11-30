import time
import json
from pathlib import Path

def simulate_stream():
    log_path = Path("/home/pi/Major_Project ML/ml/logs/serial_monitor.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("Starting telemetry simulator... Press Ctrl+C to stop.")
    
    # Normal baseline payload template
    normal_template = {
        "device_id": "ESP32_SmartPlug",
        "temperature": 29.80, "humidity": 50.00,
        "src_bytes": 240, "dst_bytes": 850,
        "conn_state": 2.0, "duration": 0.15,
        "proto": 1.0, "service": 0.0,
        "sbytes": 240, "dbytes": 850,
        "sttl": 64, "dttl": 64,
        "sload": 1200.0, "dload": 4500.0,
        "sloss": 0, "dloss": 0,
        "sinpk": 2.0, "dinpk": 2.0,
        "sjpk": 0.0, "djpk": 0.0,
        "smean": 120, "dmean": 425
    }

    # Attack payload template (high load/bytes spike)
    attack_template = {
        "device_id": "ESP32_SmartPlug",
        "temperature": 85.50, "humidity": 10.00,
        "src_bytes": 95000, "dst_bytes": 120000,
        "conn_state": 0.0, "duration": 15.0,
        "proto": 1.0, "service": 1.0,
        "sbytes": 95000, "dbytes": 120000,
        "sttl": 128, "dttl": 128,
        "sload": 99999.0, "dload": 88888.0,
        "sloss": 50, "dloss": 40,
        "sinpk": 50.0, "dinpk": 60.0,
        "sjpk": 5.0, "djpk": 5.0,
        "smean": 2000, "dmean": 3000
    }

    counter = 0
    try:
        while True:
            # Send an attack packet every 5 normal packets to test detection
            counter += 1
            payload = attack_template if counter % 6 == 0 else normal_template
            
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
            
            status_type = "🚨 ATTACK" if counter % 6 == 0 else "✅ NORMAL"
            print(f"Injected simulated {status_type} packet to log.")
            
            time.sleep(3.0)
    except KeyboardInterrupt:
        print("\nSimulator stopped.")

if __name__ == "__main__":
    simulate_stream()
