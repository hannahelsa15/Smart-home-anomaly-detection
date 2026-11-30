import os
import json
import csv
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

DATA = "data/raw/ton_iot/train_test_network.csv"
MODEL_DIR = "models/live"
SCALER_DIR = "scalers/live"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SCALER_DIR, exist_ok=True)

FEATURES = [
    "duration", "src_bytes", "dst_bytes",
    "src_pkts", "dst_pkts",
    "bytes_per_second", "pkts_per_second",
    "byte_ratio", "log_src_bytes",
    "log_dst_bytes", "proto_enc"
]

PROTO_MAP = {"tcp": 0, "udp": 1, "icmp": 2}

def make_features(row):
    duration = float(row["duration"])
    src_bytes = float(row["src_bytes"])
    dst_bytes = float(row["dst_bytes"])
    src_pkts = float(row["src_pkts"])
    dst_pkts = float(row["dst_pkts"])

    safe_duration = max(duration, 0.001)

    proto = row["proto"].strip().lower()

    return [
        duration,
        src_bytes,
        dst_bytes,
        src_pkts,
        dst_pkts,
        (src_bytes + dst_bytes) / safe_duration,
        (src_pkts + dst_pkts) / safe_duration,
        src_bytes / (dst_bytes + 1.0),
        np.log1p(max(src_bytes, 0)),
        np.log1p(max(dst_bytes, 0)),
        PROTO_MAP.get(proto, 4)
    ]

X, y = [], []

print("Loading TON_IoT data...")

with open(DATA, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            X.append(make_features(row))
            y.append(int(row["label"]))
        except (ValueError, KeyError):
            continue

X = np.asarray(X, dtype=np.float64)
y = np.asarray(y, dtype=np.int32)

print("Dataset shape:", X.shape)
print("Labels:", np.unique(y, return_counts=True))

# Deterministic stratified split
rng = np.random.default_rng(42)
normal_idx = np.where(y == 0)[0]
attack_idx = np.where(y == 1)[0]

rng.shuffle(normal_idx)
rng.shuffle(attack_idx)

normal_cut = int(0.70 * len(normal_idx))
attack_cut = int(0.70 * len(attack_idx))

train_idx = normal_idx[:normal_cut]
test_idx = np.concatenate([
    normal_idx[normal_cut:],
    attack_idx[attack_cut:]
])

rng.shuffle(test_idx)

X_train = X[train_idx]
X_test = X[test_idx]
y_test = y[test_idx]

# Fit preprocessing on normal training records only
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train = imputer.fit_transform(X_train)
X_train = scaler.fit_transform(X_train)

X_test = imputer.transform(X_test)
X_test = scaler.transform(X_test)

print("Training Isolation Forest on normal records...")
model = IsolationForest(
    n_estimators=150,
    contamination="auto",
    random_state=42,
    n_jobs=1
)
model.fit(X_train)

# sklearn: +1 normal, -1 anomaly
predictions = (model.predict(X_test) == -1).astype(int)

print("\nEvaluation:")
print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions, zero_division=0))
print("Recall:", recall_score(y_test, predictions, zero_division=0))
print("F1:", f1_score(y_test, predictions, zero_division=0))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification report:")
print(classification_report(
    y_test, predictions,
    target_names=["Normal", "Attack"],
    zero_division=0
))

joblib.dump(model, f"{MODEL_DIR}/isolation_forest.joblib")
joblib.dump(imputer, f"{SCALER_DIR}/imputer.joblib")
joblib.dump(scaler, f"{SCALER_DIR}/scaler.joblib")

with open(f"{SCALER_DIR}/feature_columns.json", "w") as f:
    json.dump(FEATURES, f, indent=2)

print("\nNew live-model artifacts saved under:")
print(MODEL_DIR)
print(SCALER_DIR)
print("Existing model artifacts were not modified.")
