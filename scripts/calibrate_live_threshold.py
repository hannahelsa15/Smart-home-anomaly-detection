import csv
import json
import joblib
import numpy as np

from sklearn.metrics import (
    roc_curve,
    balanced_accuracy_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

DATA = "data/raw/ton_iot/train_test_network.csv"
MODEL = "models/live/isolation_forest.joblib"
IMPUTER = "scalers/live/imputer.joblib"
SCALER = "scalers/live/scaler.joblib"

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
        PROTO_MAP.get(row["proto"].strip().lower(), 4)
    ]

X, y = [], []

print("Loading dataset...")
with open(DATA, newline="") as f:
    for row in csv.DictReader(f):
        try:
            X.append(make_features(row))
            y.append(int(row["label"]))
        except (ValueError, KeyError):
            continue

X = np.asarray(X, dtype=np.float64)
y = np.asarray(y, dtype=np.int32)

# Reproduce the original training split exactly.
rng = np.random.default_rng(42)
normal_idx = np.where(y == 0)[0]
attack_idx = np.where(y == 1)[0]

rng.shuffle(normal_idx)
rng.shuffle(attack_idx)

normal_cut = int(0.70 * len(normal_idx))
attack_cut = int(0.70 * len(attack_idx))

train_idx = normal_idx[:normal_cut]
remaining_normal = normal_idx[normal_cut:]
remaining_attack = attack_idx[attack_cut:]

# Split held-out records equally into validation and test.
normal_mid = len(remaining_normal) // 2
attack_mid = len(remaining_attack) // 2

val_idx = np.concatenate([
    remaining_normal[:normal_mid],
    remaining_attack[:attack_mid]
])

test_idx = np.concatenate([
    remaining_normal[normal_mid:],
    remaining_attack[attack_mid:]
])

print("Training records:", len(train_idx))
print("Validation records:", len(val_idx))
print("Test records:", len(test_idx))

# Load existing fitted preprocessing and model.
imputer = joblib.load(IMPUTER)
scaler = joblib.load(SCALER)
model = joblib.load(MODEL)

# Apply exactly the training transformations.
X_val = scaler.transform(imputer.transform(X[val_idx]))
X_test = scaler.transform(imputer.transform(X[test_idx]))

y_val = y[val_idx]
y_test = y[test_idx]

# Higher score means more anomalous.
val_scores = -model.decision_function(X_val)
test_scores = -model.decision_function(X_test)

# Select threshold using validation balanced accuracy.
fpr, tpr, thresholds = roc_curve(y_val, val_scores)
balanced_scores = (tpr + (1.0 - fpr)) / 2.0

best_index = int(np.argmax(balanced_scores))
best_threshold = float(thresholds[best_index])

val_predictions = (val_scores >= best_threshold).astype(int)
test_predictions = (test_scores >= best_threshold).astype(int)

print("\nSelected threshold:", best_threshold)
print("Validation balanced accuracy:",
      balanced_accuracy_score(y_val, val_predictions))

print("\nFINAL HELD-OUT TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Balanced accuracy:",
      balanced_accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions, zero_division=0))
print("Recall:", recall_score(y_test, test_predictions, zero_division=0))
print("F1:", f1_score(y_test, test_predictions, zero_division=0))
print("ROC AUC:", roc_auc_score(y_test, test_scores))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Normal", "Attack"],
    zero_division=0
))

# Save calibration separately; do not modify the model.
result = {
    "threshold": best_threshold,
    "selection_metric": "validation_balanced_accuracy",
    "validation_balanced_accuracy": float(
        balanced_accuracy_score(y_val, val_predictions)
    ),
    "test_balanced_accuracy": float(
        balanced_accuracy_score(y_test, test_predictions)
    ),
    "test_precision": float(
        precision_score(y_test, test_predictions, zero_division=0)
    ),
    "test_recall": float(
        recall_score(y_test, test_predictions, zero_division=0)
    ),
    "test_f1": float(
        f1_score(y_test, test_predictions, zero_division=0)
    )
}

with open("models/live/threshold.json", "w") as f:
    json.dump(result, f, indent=2)

print("\nCalibration saved to models/live/threshold.json")
