import numpy as np
import json

def extract_features_from_json(json_str: str) -> np.ndarray:
    """
    Parses incoming ESP32 JSON payload containing actual network/sensor fields
    and maps them into the 23-dimensional feature vector matching training schema.
    """
    try:
        data = json.loads(json_str)
    except Exception:
        data = {}

    # Extract actual fields sent by ESP32_SmartPlug
    duration = float(data.get("duration", 0.15))
    proto = float(data.get("proto", 1.0))
    service = float(data.get("service", 0.0))
    sbytes = float(data.get("sbytes", 240.0))
    dbytes = float(data.get("dbytes", 850.0))
    sttl = float(data.get("sttl", 64.0))
    dttl = float(data.get("dttl", 64.0))
    sload = float(data.get("sload", 1200.0))
    dload = float(data.get("dload", 4500.0))
    sloss = float(data.get("sloss", 0.0))
    dloss = float(data.get("dloss", 0.0))
    conn_state = float(data.get("conn_state", 2.0))
    smean = float(data.get("smean", 120.0))
    dmean = float(data.get("dmean", 425.0))
    temp = float(data.get("temperature", 29.9))
    hum = float(data.get("humidity", 50.0))

    # Construct the 23-dimensional feature vector
    base_features = [
        duration, proto, service, sbytes, dbytes,
        sttl, dttl, sload, dload, sloss, dloss,
        conn_state, smean, dmean, temp, hum,
        sbytes / (duration + 1e-5),  # derived byte rate
        sload * dload,              # load interaction
        np.log1p(sbytes),
        np.log1p(dbytes),
        sttl + dttl,
        temp * hum,
        0.0                         # final padding slot to reach 23
    ]
    
    features = np.array(base_features[:23], dtype=np.float32)
    return features.reshape(1, -1)
