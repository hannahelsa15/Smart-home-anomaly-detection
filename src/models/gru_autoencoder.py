"""
gru_autoencoder.py
==================
GRU Autoencoder for reconstruction-error-based anomaly detection in
IoT network traffic.

Architecture
------------
                        ┌─────────────────────────────────────┐
  Input                 │           ENCODER                   │
  (seq_len, n_features) │  GRU(64) → GRU(32) → Dense(16)     │ → Bottleneck (16-D)
                        └─────────────────────────────────────┘
                                          │
                        ┌─────────────────▼───────────────────┐
                        │           DECODER                   │
                        │  RepeatVector → GRU(32) → GRU(64)  │
                        │  → TimeDistributed Dense(n_features)│
                        └─────────────────────────────────────┘
                                          │
                                    Reconstructed
                                    (seq_len, n_features)

How anomaly detection works
---------------------------
  1. Train ONLY on normal traffic — model learns to reconstruct normal patterns.
  2. At inference, compute Mean Squared Error between input and reconstruction.
  3. Reconstruction error (RE) is LOW for normal traffic.
  4. Anomalous traffic is poorly reconstructed → HIGH RE.
  5. If RE > threshold → ANOMALY.

Threshold calculation
---------------------
  threshold = percentile(RE_train, 95)
  • Computed on training normal data reconstruction errors.
  • 95th percentile means 95% of normal traffic is below threshold.
  • Adjust upward (e.g. 99th) to reduce false positives.

Why GRU over LSTM?
------------------
  • GRU has fewer parameters (no separate cell state) → ~30% smaller model
  • Comparable performance on sequence data
  • Faster training and inference — critical for Raspberry Pi

Model size target: < 500 KB  (achievable with hidden_dim=64)

Usage
-----
    from src.models.gru_autoencoder import GRUAutoencoder

    model = GRUAutoencoder(seq_len=10, n_features=12)
    model.build_model()
    model.fit(X_train_normal_seq)
    results = model.evaluate(X_test_seq, y_test)
    model.save("ml/models/gru_autoencoder.h5")

Author: Auto-generated for Final Year Project
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

# TensorFlow import with graceful error message
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, backend as K
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    raise ImportError(
        "TensorFlow not found. Install it with:\n"
        "  python -m pip install tensorflow\n"
        "  (or tensorflow-cpu for Raspberry Pi builds)"
    )

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Utility: create sliding-window sequences from a 2-D feature matrix
# ─────────────────────────────────────────────────────────────────────────────

def create_sequences(
    X: np.ndarray,
    seq_len: int = 10,
    step: int = 1,
) -> np.ndarray:
    """
    Convert a 2-D feature matrix into 3-D sequences for the GRU.

    Parameters
    ----------
    X       : shape (n_samples, n_features) — scaled feature matrix
    seq_len : number of consecutive time steps per sequence
    step    : stride between sequence start positions
              step=1  → maximum overlap (dense, best for anomaly detection)
              step=seq_len → no overlap (fastest, less context)

    Returns
    -------
    np.ndarray of shape (n_sequences, seq_len, n_features)

    Example
    -------
    X has 1000 rows, seq_len=10, step=1
    → output shape: (991, 10, n_features)
    """
    sequences = []
    for i in range(0, len(X) - seq_len + 1, step):
        sequences.append(X[i : i + seq_len])
    return np.array(sequences, dtype=np.float32)


def labels_for_sequences(
    y: np.ndarray,
    seq_len: int = 10,
    step: int = 1,
    strategy: str = "any",
) -> np.ndarray:
    """
    Map sample-level labels to sequence-level labels.

    Parameters
    ----------
    strategy : 'any'  → sequence is anomalous if ANY sample in it is anomalous
               'last' → sequence label = label of the last sample (streaming)
               'majority' → label of the majority class in the window
    """
    seq_labels = []
    for i in range(0, len(y) - seq_len + 1, step):
        window = y[i : i + seq_len]
        if strategy == "any":
            seq_labels.append(int(window.max()))
        elif strategy == "last":
            seq_labels.append(int(window[-1]))
        else:  # majority
            seq_labels.append(int(np.bincount(window.astype(int)).argmax()))
    return np.array(seq_labels, dtype=int)


# ─────────────────────────────────────────────────────────────────────────────
# GRU Autoencoder Model
# ─────────────────────────────────────────────────────────────────────────────

class GRUAutoencoder:
    """
    Lightweight GRU Autoencoder for unsupervised IoT anomaly detection.

    Parameters
    ----------
    seq_len       : Number of time steps per sequence (default: 10).
    n_features    : Number of input features (default: 12).
    encoding_dim  : Bottleneck dimension — controls compression (default: 16).
    hidden_units  : List of GRU hidden sizes for encoder [and reversed for decoder].
                    Default: [64, 32] → encoder GRU(64)→GRU(32), decoder GRU(32)→GRU(64).
    dropout_rate  : Dropout applied after each GRU layer (regularisation).
    threshold_pct : Percentile of training RE used to set the anomaly threshold.
    """

    def __init__(
        self,
        seq_len:      int        = 10,
        n_features:   int        = 12,
        encoding_dim: int        = 16,
        hidden_units: list[int]  = None,
        dropout_rate: float      = 0.2,
        threshold_pct: float     = 95.0,
    ):
        self.seq_len       = seq_len
        self.n_features    = n_features
        self.encoding_dim  = encoding_dim
        self.hidden_units  = hidden_units or [64, 32]
        self.dropout_rate  = dropout_rate
        self.threshold_pct = threshold_pct

        self.model: Optional[keras.Model]   = None
        self.encoder: Optional[keras.Model] = None
        self.threshold_: Optional[float]    = None
        self.history_: Optional[dict]       = None
        self._fitted = False

    # ══════════════════════════════════════════════════════════════
    # Model Architecture
    # ══════════════════════════════════════════════════════════════

    def build_model(self) -> keras.Model:
        """
        Construct the GRU Autoencoder using Keras Functional API.

        Architecture detail
        -------------------
        Encoder:
          Input(seq_len, n_features)
          → GRU(64, return_sequences=True)  [captures temporal patterns]
          → Dropout(0.2)
          → GRU(32, return_sequences=False) [compress to fixed-size vector]
          → Dropout(0.2)
          → Dense(encoding_dim=16)          [bottleneck — forces compression]

        Decoder:
          RepeatVector(seq_len)             [repeat bottleneck for each timestep]
          → GRU(32, return_sequences=True)  [mirror encoder in reverse]
          → Dropout(0.2)
          → GRU(64, return_sequences=True)
          → TimeDistributed(Dense(n_features)) [reconstruct each timestep]
        """
        inp = keras.Input(shape=(self.seq_len, self.n_features), name="input")

        # ── Encoder ──────────────────────────────────────────────
        x = inp
        for i, units in enumerate(self.hidden_units):
            return_seq = (i < len(self.hidden_units) - 1)   # False for last GRU
            x = layers.GRU(
                units,
                return_sequences=return_seq,
                name=f"enc_gru_{i+1}",
            )(x)
            x = layers.Dropout(self.dropout_rate, name=f"enc_drop_{i+1}")(x)

        # Bottleneck
        bottleneck = layers.Dense(
            self.encoding_dim, activation="relu", name="bottleneck"
        )(x)

        # ── Decoder ──────────────────────────────────────────────
        x = layers.RepeatVector(self.seq_len, name="repeat")(bottleneck)

        for i, units in enumerate(reversed(self.hidden_units)):
            x = layers.GRU(
                units,
                return_sequences=True,
                name=f"dec_gru_{i+1}",
            )(x)
            x = layers.Dropout(self.dropout_rate, name=f"dec_drop_{i+1}")(x)

        # Output: reconstruct original input shape
        output = layers.TimeDistributed(
            layers.Dense(self.n_features, activation="linear"),
            name="reconstruction",
        )(x)

        # ── Build full autoencoder ────────────────────────────────
        self.model = keras.Model(inputs=inp, outputs=output, name="GRU_Autoencoder")

        # ── Build encoder sub-model (for feature extraction) ─────
        self.encoder = keras.Model(
            inputs=inp, outputs=bottleneck, name="GRU_Encoder"
        )

        # ── Compile ───────────────────────────────────────────────
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="mse",          # MSE = reconstruction error training objective
            metrics=["mae"],     # MAE for monitoring (more interpretable)
        )

        total_params = self.model.count_params()
        size_kb = total_params * 4 / 1024    # float32 = 4 bytes
        logger.info(
            "Model built: %d parameters (~%.1f KB on disk)",
            total_params, size_kb,
        )
        return self.model

    def summary(self) -> None:
        """Print Keras model summary."""
        if self.model is None:
            self.build_model()
        self.model.summary()

    # ══════════════════════════════════════════════════════════════
    # Training
    # ══════════════════════════════════════════════════════════════

    def fit(
        self,
        X_train_seq: np.ndarray,          # (n_seq, seq_len, n_features) — NORMAL only
        X_val_seq:   Optional[np.ndarray] = None,
        epochs:      int   = 50,
        batch_size:  int   = 64,
        patience:    int   = 10,
        log_dir:     Optional[str] = None,
    ) -> dict:
        """
        Train the GRU Autoencoder to reconstruct NORMAL traffic sequences.

        The model learns the temporal patterns of normal IoT traffic.
        Anomalous traffic won't fit these patterns → high reconstruction error.

        Parameters
        ----------
        X_train_seq  : Normal-only training sequences (n_seq, seq_len, n_features).
        X_val_seq    : Validation sequences for early stopping monitoring.
        epochs       : Maximum training epochs.
        batch_size   : Samples per gradient update (64 works well for Pi memory).
        patience     : Early stopping patience (stop if val_loss doesn't improve).
        log_dir      : If provided, save TensorBoard logs here.

        Returns
        -------
        dict : Training history (loss, val_loss per epoch).
        """
        if self.model is None:
            self.build_model()

        logger.info(
            "Training GRU Autoencoder: %d sequences | epochs=%d | batch=%d",
            len(X_train_seq), epochs, batch_size,
        )

        # ── Autoencoder: input = target (reconstruction task) ─────
        val_data = (X_val_seq, X_val_seq) if X_val_seq is not None else None

        # ── Callbacks ─────────────────────────────────────────────
        cbs = [
            # Stop training when validation loss stops improving
            callbacks.EarlyStopping(
                monitor="val_loss" if val_data else "loss",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            ),
            # Reduce LR when stuck in a plateau (helps GRU escape saddle points)
            callbacks.ReduceLROnPlateau(
                monitor="val_loss" if val_data else "loss",
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-6,
                verbose=1,
            ),
        ]
        if log_dir:
            cbs.append(callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1))

        t0 = time.perf_counter()
        history = self.model.fit(
            X_train_seq, X_train_seq,     # target = input (autoencoder)
            validation_data=val_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=cbs,
            shuffle=True,
            verbose=1,
        )
        elapsed = time.perf_counter() - t0
        logger.info("Training complete in %.1fs (%d epochs)", elapsed, len(history.epoch))

        # ── Compute reconstruction error threshold ─────────────────
        self._compute_threshold(X_train_seq)

        self.history_ = {
            k: [float(v) for v in vals]
            for k, vals in history.history.items()
        }
        self._fitted = True
        return self.history_

    def _compute_threshold(self, X_normal_seq: np.ndarray) -> None:
        """
        Set the anomaly detection threshold from training reconstruction errors.

        threshold = percentile(RE_train, threshold_pct)

        Logic:
          • Compute MSE between input and reconstruction for each normal sequence.
          • The threshold_pct-th percentile of these errors defines "normal range".
          • At inference: RE > threshold → ANOMALY.

        This is data-driven — no need to hand-pick a constant.
        """
        logger.info("Computing anomaly threshold from training RE …")
        re = self.reconstruction_errors(X_normal_seq)
        self.threshold_ = float(np.percentile(re, self.threshold_pct))
        logger.info(
            "Threshold = %.6f  (%.1f-th percentile of %d training REs)",
            self.threshold_, self.threshold_pct, len(re),
        )

    # ══════════════════════════════════════════════════════════════
    # Inference
    # ══════════════════════════════════════════════════════════════

    def reconstruction_errors(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Compute per-sequence Mean Squared Error between input and reconstruction.

        Returns
        -------
        np.ndarray of shape (n_sequences,) with RE for each sequence.
        """
        self._check_model()
        X_recon = self.model.predict(X_seq, verbose=0)
        # MSE over (seq_len × n_features) per sequence
        re = np.mean(np.square(X_seq - X_recon), axis=(1, 2))
        return re

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Predict anomaly labels for sequences.

        Returns
        -------
        np.ndarray of int (0=normal, 1=anomaly), shape (n_sequences,)
        """
        self._check_fitted()
        re = self.reconstruction_errors(X_seq)
        return (re > self.threshold_).astype(int)

    def predict_with_scores(
        self, X_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (predictions, reconstruction_errors).
        Useful for score fusion with Isolation Forest.
        """
        self._check_fitted()
        re    = self.reconstruction_errors(X_seq)
        preds = (re > self.threshold_).astype(int)
        return preds, re

    def predict_with_latency(
        self, X_seq: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """
        Run prediction and measure latency per sample (ms).
        Benchmarks edge-device inference speed.
        """
        t0    = time.perf_counter()
        preds = self.predict(X_seq)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latency_per_sample = elapsed_ms / max(len(X_seq), 1)
        return preds, latency_per_sample

    def encode(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Return the bottleneck (latent) representation of input sequences.
        Can be used for visualisation (t-SNE/UMAP) or downstream tasks.
        """
        self._check_model()
        return self.encoder.predict(X_seq, verbose=0)

    # ══════════════════════════════════════════════════════════════
    # Evaluation
    # ══════════════════════════════════════════════════════════════

    def evaluate(
        self,
        X_test_seq: np.ndarray,
        y_test_seq: np.ndarray,
        verbose:    bool = True,
    ) -> dict:
        """
        Full evaluation of the GRU Autoencoder on labelled test sequences.

        Metrics
        -------
        Accuracy, Precision, Recall, F1, FPR, AUC-ROC, Latency

        Parameters
        ----------
        X_test_seq  : Test sequences (n_seq, seq_len, n_features).
        y_test_seq  : Sequence-level labels (0=normal, 1=anomaly).

        Returns
        -------
        dict of evaluation metrics.
        """
        self._check_fitted()
        logger.info("Evaluating GRU Autoencoder on %d sequences …", len(X_test_seq))

        y_pred, latency_ms = self.predict_with_latency(X_test_seq)
        re = self.reconstruction_errors(X_test_seq)

        acc  = accuracy_score(y_test_seq, y_pred)
        prec = precision_score(y_test_seq, y_pred, zero_division=0)
        rec  = recall_score(y_test_seq, y_pred, zero_division=0)
        f1   = f1_score(y_test_seq, y_pred, zero_division=0)

        cm = confusion_matrix(y_test_seq, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        fpr = fp / (fp + tn + 1e-9)

        try:
            auc = roc_auc_score(y_test_seq, re)
        except ValueError:
            auc = float("nan")

        results = {
            "model":        "GRU_Autoencoder",
            "n_sequences":  int(len(X_test_seq)),
            "threshold":    float(self.threshold_),
            "mean_re_normal":  float(np.mean(re[y_test_seq == 0])) if (y_test_seq==0).any() else 0.0,
            "mean_re_attack":  float(np.mean(re[y_test_seq == 1])) if (y_test_seq==1).any() else 0.0,
            "accuracy":     round(float(acc),  4),
            "precision":    round(float(prec), 4),
            "recall":       round(float(rec),  4),
            "f1_score":     round(float(f1),   4),
            "fpr":          round(float(fpr),  4),
            "auc_roc":      round(float(auc),  4),
            "latency_ms_per_sequence": round(float(latency_ms), 4),
            "confusion_matrix": {
                "TN": int(tn), "FP": int(fp),
                "FN": int(fn), "TP": int(tp),
            },
        }

        if verbose:
            self._print_report(results)

        return results

    # ══════════════════════════════════════════════════════════════
    # Save / Load
    # ══════════════════════════════════════════════════════════════

    def save(
        self,
        model_path: str | Path = "ml/models/gru_autoencoder.keras",
        meta_path:  str | Path = "ml/models/gru_meta.json",
    ) -> None:
        """
        Save the trained Keras model (.keras or .h5) and threshold metadata (.json).
        """
        self._check_fitted()
        model_path = Path(model_path)
        meta_path  = Path(meta_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        self.model.save(str(model_path))
        size_kb = model_path.stat().st_size / 1024
        logger.info("Model saved → %s  (%.1f KB)", model_path, size_kb)

        meta = {
            "threshold":      float(self.threshold_),
            "threshold_pct":  float(self.threshold_pct),
            "seq_len":        self.seq_len,
            "n_features":     self.n_features,
            "encoding_dim":   self.encoding_dim,
            "hidden_units":   self.hidden_units,
            "dropout_rate":   self.dropout_rate,
            "n_params":       int(self.model.count_params()),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        logger.info("Metadata saved → %s", meta_path)

    @classmethod
    def load(
        cls,
        model_path: str | Path = "ml/models/gru_autoencoder.keras",
        meta_path:  str | Path = "ml/models/gru_meta.json",
    ) -> "GRUAutoencoder":
        """
        Reconstruct a fitted GRUAutoencoder from disk.
        Used by the Raspberry Pi inference pipeline.
        """
        model_path = Path(model_path)
        meta_path  = Path(meta_path)

        # Fallback to .h5 if .keras does not exist
        if not model_path.exists() and model_path.suffix == ".keras":
            alt_h5 = model_path.with_suffix(".h5")
            if alt_h5.exists():
                model_path = alt_h5

        with open(meta_path) as f:
            meta = json.load(f)

        ae = cls(
            seq_len      = meta["seq_len"],
            n_features   = meta["n_features"],
            encoding_dim = meta["encoding_dim"],
            hidden_units = meta["hidden_units"],
            dropout_rate = meta["dropout_rate"],
            threshold_pct= meta["threshold_pct"],
        )
        ae.model     = keras.models.load_model(str(model_path), compile=False)
        ae.threshold_= float(meta["threshold"])

        # Rebuild encoder sub-model from loaded model
        ae.encoder = keras.Model(
            inputs  = ae.model.input,
            outputs = ae.model.get_layer("bottleneck").output,
        )
        ae._fitted = True

        logger.info(
            "GRU Autoencoder loaded from %s | threshold=%.6f",
            model_path, ae.threshold_,
        )
        return ae

    def save_history(
        self, path: str | Path = "ml/logs/training_history.json"
    ) -> None:
        """Save training loss history for later plotting."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.history_ or {}, f, indent=2)
        logger.info("Training history saved → %s", path)

    # ══════════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════════

    def _check_model(self) -> None:
        if self.model is None:
            raise RuntimeError("Model not built. Call build_model() first.")

    def _check_fitted(self) -> None:
        if not self._fitted or self.threshold_ is None:
            raise RuntimeError("Model not trained. Call fit() first.")

    def _print_report(self, r: dict) -> None:
        print("\n" + "=" * 56)
        print("  GRU Autoencoder — Evaluation Report")
        print("=" * 56)
        print(f"  Sequences tested   : {r['n_sequences']}")
        print(f"  RE threshold       : {r['threshold']:.6f}")
        print(f"  Mean RE (normal)   : {r['mean_re_normal']:.6f}")
        print(f"  Mean RE (attack)   : {r['mean_re_attack']:.6f}")
        sep = r['mean_re_attack'] / (r['mean_re_normal'] + 1e-9)
        print(f"  Separation ratio   : {sep:.2f}x  (higher = better)")
        print("-" * 56)
        print(f"  Accuracy           : {r['accuracy']:.4f}")
        print(f"  Precision          : {r['precision']:.4f}")
        print(f"  Recall             : {r['recall']:.4f}")
        print(f"  F1-Score           : {r['f1_score']:.4f}")
        print(f"  False Positive Rate: {r['fpr']:.4f}")
        print(f"  AUC-ROC            : {r['auc_roc']:.4f}")
        print(f"  Latency            : {r['latency_ms_per_sequence']:.4f} ms/seq")
        print("-" * 56)
        cm = r["confusion_matrix"]
        print("  Confusion Matrix:")
        print(f"    TN={cm['TN']}  FP={cm['FP']}")
        print(f"    FN={cm['FN']}  TP={cm['TP']}")
        print("=" * 56 + "\n")
