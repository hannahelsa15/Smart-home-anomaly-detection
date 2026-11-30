import time
import json
import joblib
import numpy as np
from pathlib import Path
from ml.src.data.live_extractor import extract_features_from_json

def run_live_scorer():
    model_path = Path("ml/models/isolation_forest.joblib")
    
    if not model_path.exists():
        print("Model file not found.")
        return

    model = joblib.load(model_path)
    print("Isolation Forest loaded. Using precision split threshold (-0.275)...")

    serial_log = Path("/home/pi/Major_Project ML/ml/logs/serial_monitor.log")
    last_pos = 0
    if serial_log.exists():
        last_pos = serial_log.stat().st_size

    while True:
        if serial_log.exists():
            with open(serial_log, "r", encoding="utf-8") as f:
                f.seek(last_pos)
                new_lines = f.readlines()
                last_pos = f.tell()

                for line in new_lines:
                    if line.strip():
                        features = extract_features_from_json(line.strip())
                        score = model.decision_function(features)[0]
                        
                        # Precision split between normal (-0.2657) and attack (-0.2812)
                        is_normal = score >= -0.275

                        status = "✅ NORMAL" if is_normal else "🚨 ANOMALY DETECTED"
                        timestamp = time.strftime("%H:%M:%S")
                        print(f"[{timestamp}] {status} | Score: {score:.4f}")
        time.sleep(1.0)

if __name__ == "__main__":
    run_live_scorer()
