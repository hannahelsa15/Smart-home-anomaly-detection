"""
isolation_forest.py
===================
Isolation Forest model for lightweight anomaly pre-filtering in the
Privacy-Preserving Anomaly Detection pipeline.

Role in the pipeline
--------------------
                 ┌─────────────────────────────────────┐
  Network Flow → │  Isolation Forest (fast, lightweight) │ → MAYBE anomaly?
                 └───────────────┬─────────────────────┘
                                 │  flagged samples only
                 ┌───────────────▼─────────────────────┐
                 │  GRU Autoencoder  (deep detector)    │ → CONFIRMED anomaly
                 └─────────────────────────────────────┘

Why Isolation Forest first?
  • O(n log n) training, O(log n) inference — very fast on Pi
  • No assumption about data distribution (unlike statistical methods)
  • Trained only on normal traffic (unsupervised)
  • Filters easy anomalies cheaply; hard ones go to the GRU AE

Key design choices
------------------
  • contamination : estimated fraction of anomalies in training data.
                    Set to 'auto' (scikit-learn default) or a small value
                    like 0.05 if you know the approximate attack ratio.
  • n_estimators  : 100 trees (balanced speed vs accuracy for edge device)
  • max_samples   : 'auto' → min(256, n_samples); keeps each tree small
  • random_state  : fixed for reproducibility

Usage
-----
    from src.models.isolation_forest import IsolationForestDetector

    detector = IsolationForestDetector()
    detector.fit(X_train_normal)          # train on normal traffic only
    results  = detector.evaluate(X_test, y_test)
    detector.save("ml/models/isolation_forest.joblib")

Author: Auto-generated for Final Year Project
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Default hyper-parameters
# ──────────────────────────────────────────────
DEFAULT_PARAMS = {
    "n_estimators":  100,       # number of isolation trees
    "max_samples":   "auto",    # sub-sample size per tree (256 when auto)
    "contamination": "auto",    # fraction of outliers expected
    "max_features":  1.0,       # fraction of features used per split
    "bootstrap":     False,     # sampling without replacement (faster)
    "n_jobs":        -1,        # use all CPU cores for training
    "random_state":  42,
}


class IsolationForestDetector:
    """
    Isolation Forest wrapper tailored for IoT anomaly detection.

    Parameters
    ----------
    params : dict of hyper-parameters passed to sklearn IsolationForest.
             Overrides DEFAULT_PARAMS for any key provided.
    threshold_percentile : Percentile of training anomaly scores used
                           to set the decision threshold.
                           Lower percentile → more sensitive (more FP).
                           Default: 5th percentile (top 5% most anomalous
                           training samples trigger the alarm).
    """

    def __init__(
        self,
        params: Optional[dict] = None,
        threshold_percentile: float = 5.0,
    ):
        merged = {**DEFAULT_PARAMS, **(params or {})}
        self.model = IsolationForest(**merged)
        self.threshold_percentile = threshold_percentile
        self.threshold_: Optional[float] = None      # learned from training data
        self.training_scores_: Optional[np.ndarray] = None
        self._fitted = False

    # ══════════════════════════════════════════
    # Training
    # ══════════════════════════════════════════

    def fit(self, X_normal: np.ndarray) -> "IsolationForestDetector":
        """
        Train the Isolation Forest on NORMAL traffic only.

        The model learns the 'shape' of normal traffic.
        Anything that deviates becomes an anomaly at inference.

        Parameters
        ----------
        X_normal : Feature matrix containing ONLY normal (label=0) samples.
                   Shape: (n_samples, n_features)

        Returns
        -------
        self (for method chaining)
        """
        logger.info("Training Isolation Forest on %d normal samples …", len(X_normal))
        t0 = time.perf_counter()

        self.model.fit(X_normal)

        # ── Compute anomaly scores on training data ────────────────
        # decision_function() returns higher values for normal,
        # lower (more negative) for anomalies.
        # We negate so that HIGHER score = MORE anomalous (intuitive).
        self.training_scores_ = -self.model.decision_function(X_normal)

        # ── Set threshold ──────────────────────────────────────────
        # The threshold is the Nth percentile of training anomaly scores.
        # Samples ABOVE this threshold at inference → flagged as anomaly.
        # Using a percentile of training scores is more principled than
        # a fixed constant because it adapts to the data scale.
        self.threshold_ = float(
            np.percentile(self.training_scores_, 100 - self.threshold_percentile)
        )
        self._fitted = True

        elapsed = time.perf_counter() - t0
        logger.info(
            "Training complete in %.2fs | threshold=%.6f (at %.1f%% percentile)",
            elapsed, self.threshold_, self.threshold_percentile,
        )
        return self

    # ══════════════════════════════════════════
    # Inference
    # ══════════════════════════════════════════

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels for samples in X.

        Returns
        -------
        y_pred : int array, shape (n_samples,)
                 1 = anomaly, 0 = normal
        """
        self._check_fitted()
        scores = self.anomaly_scores(X)
        return (scores > self.threshold_).astype(int)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Return raw anomaly score for each sample (higher = more anomalous).

        Use this for soft thresholding or score fusion with the GRU AE.
        """
        self._check_fitted()
        return -self.model.decision_function(X)

    def predict_with_latency(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """
        Run prediction and return (predictions, latency_ms_per_sample).
        Used for edge-device latency benchmarking.
        """
        t0 = time.perf_counter()
        preds = self.predict(X)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latency_per_sample = elapsed_ms / max(len(X), 1)
        return preds, latency_per_sample

    # ══════════════════════════════════════════
    # Evaluation
    # ══════════════════════════════════════════

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        verbose: bool = True,
    ) -> dict:
        """
        Full evaluation of the Isolation Forest on labelled test data.

        Metrics computed
        ----------------
        • Accuracy          — overall correctness
        • Precision         — of flagged anomalies, how many are real?
        • Recall            — of real anomalies, how many did we catch?
        • F1-Score          — harmonic mean of precision & recall
        • FPR               — false positive rate (normal traffic flagged)
        • AUC-ROC           — area under ROC curve (threshold-independent)
        • Latency (ms/sample) — average inference time per sample

        Parameters
        ----------
        X_test : Feature matrix (all samples, normal + attack).
        y_test : True binary labels (0=normal, 1=anomaly).

        Returns
        -------
        dict with all metric values.
        """
        self._check_fitted()
        logger.info("Evaluating Isolation Forest on %d test samples …", len(X_test))

        # ── Predictions + latency ──────────────────────────────────
        y_pred, latency_ms = self.predict_with_latency(X_test)
        scores = self.anomaly_scores(X_test)

        # ── Metrics ───────────────────────────────────────────────
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        fpr  = fp / (fp + tn + 1e-9)          # false positive rate

        try:
            auc = roc_auc_score(y_test, scores)
        except ValueError:
            auc = float("nan")                 # only one class in y_test

        results = {
            "model":     "IsolationForest",
            "n_test":    int(len(X_test)),
            "threshold": float(self.threshold_),
            "accuracy":  round(float(acc),  4),
            "precision": round(float(prec), 4),
            "recall":    round(float(rec),  4),
            "f1_score":  round(float(f1),   4),
            "fpr":       round(float(fpr),  4),
            "auc_roc":   round(float(auc),  4),
            "latency_ms_per_sample": round(float(latency_ms), 4),
            "confusion_matrix": {
                "TN": int(tn), "FP": int(fp),
                "FN": int(fn), "TP": int(tp),
            },
        }

        if verbose:
            self._print_report(results)

        return results

    # ══════════════════════════════════════════
    # Save / Load
    # ══════════════════════════════════════════

    def save(
        self,
        model_path: str | Path = "ml/models/isolation_forest.joblib",
        meta_path: str | Path  = "ml/models/if_meta.json",
    ) -> None:
        """
        Persist the trained model and its threshold to disk.

        joblib is preferred over pickle for sklearn objects:
          • Faster serialisation of large numpy arrays
          • More compact file size
          • Safe to load across compatible sklearn versions
        """
        self._check_fitted()
        model_path = Path(model_path)
        meta_path  = Path(meta_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        # Save the sklearn model object
        joblib.dump(self.model, model_path, compress=3)
        logger.info("Model saved → %s  (%.1f KB)",
                    model_path, model_path.stat().st_size / 1024)

        # Save threshold and metadata as JSON (human-readable)
        meta = {
            "threshold":             float(self.threshold_),
            "threshold_percentile":  float(self.threshold_percentile),
            "n_estimators":          self.model.n_estimators,
            "contamination":         str(self.model.contamination),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        logger.info("Metadata saved → %s", meta_path)

    @classmethod
    def load(
        cls,
        model_path: str | Path = "ml/models/isolation_forest.joblib",
        meta_path:  str | Path = "ml/models/if_meta.json",
    ) -> "IsolationForestDetector":
        """
        Reconstruct a fitted detector from disk.
        Called by the inference pipeline on the Raspberry Pi.
        """
        model_path = Path(model_path)
        meta_path  = Path(meta_path)

        detector = cls()
        detector.model = joblib.load(model_path)

        with open(meta_path) as f:
            meta = json.load(f)

        detector.threshold_            = float(meta["threshold"])
        detector.threshold_percentile  = float(meta["threshold_percentile"])
        detector._fitted               = True

        logger.info(
            "IsolationForest loaded from %s | threshold=%.6f",
            model_path, detector.threshold_,
        )
        return detector

    # ══════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model not trained. Call fit() first.")

    def _print_report(self, r: dict) -> None:
        """Pretty-print evaluation results to the console."""
        cm = r["confusion_matrix"]
        print("\n" + "=" * 52)
        print("  Isolation Forest — Evaluation Report")
        print("=" * 52)
        print(f"  Samples tested   : {r['n_test']}")
        print(f"  Decision threshold: {r['threshold']:.6f}")
        print("-" * 52)
        print(f"  Accuracy         : {r['accuracy']:.4f}")
        print(f"  Precision        : {r['precision']:.4f}")
        print(f"  Recall           : {r['recall']:.4f}")
        print(f"  F1-Score         : {r['f1_score']:.4f}")
        print(f"  False Positive Rate: {r['fpr']:.4f}")
        print(f"  AUC-ROC          : {r['auc_roc']:.4f}")
        print(f"  Latency          : {r['latency_ms_per_sample']:.4f} ms/sample")
        print("-" * 52)
        print("  Confusion Matrix:")
        print(f"    TN={cm['TN']}  FP={cm['FP']}")
        print(f"    FN={cm['FN']}  TP={cm['TP']}")
        print("=" * 52 + "\n")
