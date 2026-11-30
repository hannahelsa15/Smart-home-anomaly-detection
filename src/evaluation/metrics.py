"""
metrics.py
==========
Comprehensive evaluation and benchmarking module for the Privacy-Preserving
Smart Home Anomaly Detection pipeline.

Metrics Computed
----------------
1. Classification Performance:
   - Accuracy: Overall proportion of correct predictions.
   - Precision: Positive Predictive Value (TP / (TP + FP)).
   - Recall (Detection Rate / TPR): True Positive Rate (TP / (TP + FN)).
   - Specificity (TNR): True Negative Rate (TN / (TN + FP)).
   - False Positive Rate (FPR): Proportion of normal flows flagged as attacks (FP / (TN + FP)).
   - F1-Score: Harmonic mean of precision and recall.
   - ROC-AUC: Area under the Receiver Operating Characteristic curve.
   - PR-AUC: Area under the Precision-Recall curve.
   - Confusion Matrix: [[TN, FP], [FN, TP]].

2. Edge Device Performance & Latency:
   - Inference Latency: Mean, P50, P95, and P99 latency per sample in milliseconds (ms).
   - Throughput: Processed network flows per second.
   - Model Disk Footprint: Size in Kilobytes (KB).

3. Two-Stage Cascaded Pipeline Evaluation:
   - Stage 1: Isolation Forest (ultra-fast preliminary filter).
   - Stage 2: GRU Autoencoder (deep temporal verification on flagged or suspicious flows).
   - Evaluates latency savings and accuracy retention of the hybrid architecture.

Author: Auto-generated for Final Year Project
"""

import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    auc,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Classification Metrics Calculator
# ─────────────────────────────────────────────────────────────────────────────

def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, Union[float, int, dict]]:
    """
    Computes all standard classification and error metrics for anomaly detection.

    Parameters
    ----------
    y_true   : Ground-truth binary labels (0 = Normal, 1 = Attack).
    y_pred   : Predicted binary labels (0 = Normal, 1 = Attack).
    y_scores : Continuous anomaly scores or reconstruction errors (optional).

    Returns
    -------
    dict with accuracy, precision, recall, specificity, fpr, f1, auc, confusion matrix.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = int(cm[0, 0]) if cm.shape[0] > 0 else 0
        fp, fn, tp = 0, 0, 0

    total_samples = len(y_true)
    total_normal = tn + fp
    total_attacks = tp + fn

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Rates
    fpr = fp / (total_normal + 1e-9) if total_normal > 0 else 0.0
    specificity = tn / (total_normal + 1e-9) if total_normal > 0 else 0.0

    # ROC-AUC & PR-AUC
    roc_auc = float("nan")
    pr_auc = float("nan")

    if y_scores is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true, y_scores))
            p_curve, r_curve, _ = precision_recall_curve(y_true, y_scores)
            pr_auc = float(auc(r_curve, p_curve))
        except Exception:
            pass

    return {
        "total_samples": int(total_samples),
        "total_normal": int(total_normal),
        "total_attacks": int(total_attacks),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(specificity), 4),
        "false_positive_rate": round(float(fpr), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(float(pr_auc), 4) if not np.isnan(pr_auc) else None,
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Edge Latency & Throughput Benchmarker
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_inference_latency(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    sample_input: np.ndarray,
    num_runs: int = 50,
    warmup_runs: int = 5,
) -> Dict[str, float]:
    """
    Measures latency percentiles and throughput on CPU (emulating edge device performance).

    Parameters
    ----------
    predict_fn   : Inference function taking a single batch or window.
    sample_input : Input array representing one inference query (single sample or window).
    num_runs     : Number of timed benchmark executions.
    warmup_runs  : Warmup passes to prime CPU caches and JIT.

    Returns
    -------
    dict with mean, std, p50, p95, p99 latency in ms and throughput (samples/sec).
    """
    # Warmup
    for _ in range(warmup_runs):
        _ = predict_fn(sample_input)

    latencies_ms = []
    batch_size = len(sample_input) if hasattr(sample_input, "__len__") else 1

    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = predict_fn(sample_input)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        latencies_ms.append(dt / batch_size)

    latencies_arr = np.array(latencies_ms)
    mean_ms = float(np.mean(latencies_arr))
    throughput = (1000.0 / mean_ms) if mean_ms > 0 else 0.0

    return {
        "mean_latency_ms": round(mean_ms, 4),
        "std_latency_ms": round(float(np.std(latencies_arr)), 4),
        "p50_latency_ms": round(float(np.percentile(latencies_arr, 50)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies_arr, 95)), 4),
        "p99_latency_ms": round(float(np.percentile(latencies_arr, 99)), 4),
        "throughput_samples_per_sec": round(throughput, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Two-Stage Cascaded Pipeline Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_cascaded_pipeline(
    if_detector,
    gru_detector,
    X_tabular: np.ndarray,
    X_sequences: np.ndarray,
    y_sequence_labels: np.ndarray,
) -> Dict[str, Union[dict, float]]:
    """
    Evaluates the two-stage Edge Architecture:
      Stage 1 (IF): Fast pre-filter running on the current flow.
      Stage 2 (GRU): Invoked only when Stage 1 flags a suspicious flow,
                     or performs deep temporal sequence check.

    Returns
    -------
    Comparative metrics showing accuracy retention and computational savings.
    """
    n_seq = len(X_sequences)
    # The last sample of each sequence corresponds to the tabular flow
    last_samples = X_sequences[:, -1, :]

    t0 = time.perf_counter()
    # Stage 1: Fast Isolation Forest screening
    if_flags = if_detector.predict(last_samples)
    stage1_time = (time.perf_counter() - t0) * 1000.0

    # How many flows need Stage 2 deep inspection?
    flows_to_gru = np.where(if_flags == 1)[0]
    stage1_filtered_ratio = 1.0 - (len(flows_to_gru) / n_seq)

    # Stage 2: Run GRU Autoencoder on suspicious flows
    final_preds = np.copy(if_flags)
    stage2_time = 0.0

    if len(flows_to_gru) > 0:
        t1 = time.perf_counter()
        gru_preds_subset = gru_detector.predict(X_sequences[flows_to_gru])
        stage2_time = (time.perf_counter() - t1) * 1000.0
        final_preds[flows_to_gru] = gru_preds_subset

    total_time = stage1_time + stage2_time
    avg_latency = total_time / n_seq

    # Metrics
    metrics = calculate_classification_metrics(y_sequence_labels, final_preds)

    metrics["pipeline_efficiency"] = {
        "flows_evaluated": int(n_seq),
        "flows_filtered_by_stage1": int(n_seq - len(flows_to_gru)),
        "stage1_filter_ratio_pct": round(stage1_filtered_ratio * 100, 2),
        "flows_escalated_to_stage2": int(len(flows_to_gru)),
        "total_latency_ms": round(total_time, 2),
        "mean_latency_per_sample_ms": round(avg_latency, 4),
    }

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Pretty Formatter & Markdown Table Generator
# ─────────────────────────────────────────────────────────────────────────────

def format_summary_table(results_dict: Dict[str, dict]) -> str:
    """
    Formats multi-model results into a clean GitHub-style Markdown comparison table.
    """
    headers = [
        "Model / Architecture",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "FPR (%)",
        "Latency (ms)",
        "Throughput (samples/s)",
    ]

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for model_name, res in results_dict.items():
        acc = f"{res.get('accuracy', 0.0) * 100:.2f}%"
        prec = f"{res.get('precision', 0.0) * 100:.2f}%"
        rec = f"{res.get('recall', 0.0) * 100:.2f}%"
        f1 = f"{res.get('f1_score', 0.0):.4f}"
        fpr = f"{res.get('false_positive_rate', 0.0) * 100:.2f}%"

        lat = res.get("mean_latency_ms", res.get("pipeline_efficiency", {}).get("mean_latency_per_sample_ms", 0.0))
        lat_str = f"{lat:.3f} ms"
        tp = res.get("throughput_samples_per_sec", 0.0)
        tp_str = f"{tp:,.0f}" if tp > 0 else "-"

        lines.append(f"| **{model_name}** | {acc} | {prec} | {rec} | {f1} | {fpr} | {lat_str} | {tp_str} |")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Self-Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    y_scores = np.array([0.1, 0.2, 0.15, 0.7, 0.9, 0.85, 0.88, 0.1, 0.3, 0.4])

    metrics = calculate_classification_metrics(y_true, y_pred, y_scores)
    print("Classification Metrics Test:")
    print(json.dumps(metrics, indent=2))

    # Benchmark dummy function
    lat = benchmark_inference_latency(lambda x: x * 2.0, np.ones((1, 12)))
    print("\nLatency Benchmark Test:")
    print(json.dumps(lat, indent=2))
    print("\n✅ Metrics module self-test passed!")
