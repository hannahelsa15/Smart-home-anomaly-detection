"""
train_gru_autoencoder.py
========================
End-to-end training script for the GRU Autoencoder anomaly detector.

Pipeline
--------
  1. Load preprocessed feature splits (X_train/val/test, y_train/val/test).
  2. Filter training data to NORMAL traffic only (unsupervised anomaly detection).
  3. Convert 2D tabular feature time-series into 3D sliding window sequences:
       Shape: (samples, features) -> (sequences, seq_len, features)
  4. Build and train lightweight GRU Autoencoder on normal sequences.
  5. Compute reconstruction error (MSE) distribution on normal data.
  6. Set adaptive decision threshold (e.g. 95th or 99th percentile of normal RE).
  7. Evaluate on full test set (normal + attacks) measuring:
       - Accuracy, Precision, Recall, F1-Score, FPR, AUC-ROC
       - Reconstruction error separation ratio (Attack RE / Normal RE)
       - Per-sequence inference latency
  8. Save model (.h5), metadata (.json), threshold (.json), and training history.

Usage
-----
    python ml/scripts/train_gru_autoencoder.py
    python ml/scripts/train_gru_autoencoder.py --epochs 40 --batch-size 64 --seq-len 10
    python ml/scripts/train_gru_autoencoder.py --threshold-pct 97.5

Author: Auto-generated for Final Year Project
"""

import argparse
import json
import logging
import sys
from pathlib import Path
import numpy as np

# Make src/ importable
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.models.gru_autoencoder import (
    GRUAutoencoder,
    create_sequences,
    labels_for_sequences,
)
from src.data.preprocessor import load_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# CLI arguments
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train and evaluate the GRU Autoencoder anomaly detector."
    )
    p.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Directory containing X_train/val/test.npy splits (relative to ml/).",
    )
    p.add_argument(
        "--models-dir",
        default="models",
        help="Output directory for saved model artifacts (relative to ml/).",
    )
    p.add_argument(
        "--logs-dir",
        default="logs",
        help="Output directory for logs and history (relative to ml/).",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=10,
        help="Number of consecutive time steps per sequence window (default: 10).",
    )
    p.add_argument(
        "--step",
        type=int,
        default=1,
        help="Stride between sequence windows (default: 1 for overlapping).",
    )
    p.add_argument(
        "--encoding-dim",
        type=int,
        default=16,
        help="Bottleneck dimension for compression (default: 16).",
    )
    p.add_argument(
        "--hidden-units",
        nargs="+",
        type=int,
        default=[64, 32],
        help="GRU hidden units in encoder [64, 32] (decoder mirrors automatically).",
    )
    p.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate for regularisation (default: 0.2).",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Maximum training epochs (default: 30).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for gradient updates (default: 64).",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early stopping patience (default: 8).",
    )
    p.add_argument(
        "--threshold-pct",
        type=float,
        default=95.0,
        help="Percentile of normal reconstruction error used as threshold (default: 95.0).",
    )
    p.add_argument(
        "--dataset",
        choices=["ton_iot", "nbaiot", "both"],
        default="both",
        help="Dataset source — used only if splits need to be generated dynamically.",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Cap rows per dataset if generating splits dynamically.",
    )
    return p.parse_args()


# ─────────────────────────────────────────────
# Helper: load splits or regenerate
# ─────────────────────────────────────────────

def load_or_generate_splits(
    splits_dir: Path,
    dataset: str,
    max_rows: int | None,
) -> tuple[np.ndarray, ...]:
    X_train_path = splits_dir / "X_train.npy"
    if X_train_path.exists():
        logger.info("Loading pre-saved splits from %s ...", splits_dir)
        return load_splits(splits_dir)

    logger.info("Splits not found in %s — generating from raw datasets ...", splits_dir)
    from src.data.loader import load_combined
    from src.data.preprocessor import Preprocessor, save_splits
    from src.data.feature_engineer import FeatureEngineer

    df_raw = load_combined(dataset=dataset, max_rows_per_dataset=max_rows)
    fe = FeatureEngineer(dataset=dataset, top_k=12)
    df_feat = fe.fit_transform(df_raw)
    fe.save(_ML_DIR / "scalers")

    pp = Preprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = pp.fit_transform(
        df_feat, feature_cols=fe.selected_features
    )
    pp.save(_ML_DIR / "scalers")
    save_splits(X_train, X_val, X_test, y_train, y_val, y_test, out_dir=splits_dir)

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# Main Routine
# ─────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    logger.info("=" * 65)
    logger.info("   GRU Autoencoder Training — Privacy-Preserving AD")
    logger.info("=" * 65)

    splits_dir = _ML_DIR / args.splits_dir
    models_dir = _ML_DIR / args.models_dir
    logs_dir = _ML_DIR / args.logs_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load splits ──────────────────────────────────────────
    logger.info("\n[1/5] Loading feature splits ...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_or_generate_splits(
        splits_dir, args.dataset, args.max_rows
    )
    n_features = X_train.shape[1]
    logger.info("Input feature dimension: %d", n_features)

    # ── 2. Filter normal traffic for training ───────────────────
    # Unsupervised: train ONLY on normal traffic (label = 0)
    logger.info("\n[2/5] Isolating normal traffic for unsupervised learning ...")
    train_normal_mask = (y_train == 0)
    val_normal_mask = (y_val == 0)

    X_train_normal = X_train[train_normal_mask] if np.any(train_normal_mask) else X_train
    X_val_normal = X_val[val_normal_mask] if np.any(val_normal_mask) else X_val

    logger.info(
        "Normal training samples: %d / %d (%.1f%%)",
        len(X_train_normal), len(X_train), (len(X_train_normal) / len(X_train)) * 100,
    )

    # ── 3. Create temporal sequences ────────────────────────────
    logger.info(
        "\n[3/5] Transforming tabular traffic flows into time-series sequences (window=%d, step=%d) ...",
        args.seq_len, args.step,
    )
    X_train_seq = create_sequences(X_train_normal, seq_len=args.seq_len, step=args.step)
    X_val_seq = create_sequences(X_val_normal, seq_len=args.seq_len, step=args.step)
    X_test_seq = create_sequences(X_test, seq_len=args.seq_len, step=args.step)
    y_test_seq = labels_for_sequences(y_test, seq_len=args.seq_len, step=args.step, strategy="any")

    logger.info(
        "Sequence shapes: Train: %s | Val: %s | Test: %s",
        X_train_seq.shape, X_val_seq.shape, X_test_seq.shape,
    )
    logger.info("Test sequences: %d normal, %d attack (%.1f%% attack)",
                int(np.sum(y_test_seq == 0)), int(np.sum(y_test_seq == 1)),
                float(np.mean(y_test_seq) * 100))

    # ── 4. Build & Train GRU Autoencoder ────────────────────────
    logger.info("\n[4/5] Initialising & Training GRU Autoencoder ...")
    ae = GRUAutoencoder(
        seq_len=args.seq_len,
        n_features=n_features,
        encoding_dim=args.encoding_dim,
        hidden_units=args.hidden_units,
        dropout_rate=args.dropout,
        threshold_pct=args.threshold_pct,
    )
    ae.build_model()
    ae.summary()

    history = ae.fit(
        X_train_seq=X_train_seq,
        X_val_seq=X_val_seq,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
    )

    # ── 5. Evaluate on Test Set ─────────────────────────────────
    logger.info("\n[5/5] Evaluating detection performance on held-out test set ...")
    test_results = ae.evaluate(X_test_seq, y_test_seq, verbose=True)

    # ── 6. Save Artifacts ───────────────────────────────────────
    model_path = models_dir / "gru_autoencoder.keras"
    meta_path = models_dir / "gru_meta.json"
    threshold_path = models_dir / "threshold.json"

    ae.save(model_path=model_path, meta_path=meta_path)

    # Export threshold file (reconstruction error threshold for inference)
    threshold_info = {
        "model": "GRU_Autoencoder",
        "threshold": float(ae.threshold_),
        "threshold_pct": float(args.threshold_pct),
        "mean_re_normal": float(test_results.get("mean_re_normal", 0.0)),
        "mean_re_attack": float(test_results.get("mean_re_attack", 0.0)),
        "seq_len": int(args.seq_len),
        "n_features": int(n_features),
    }
    with open(threshold_path, "w") as f:
        json.dump(threshold_info, f, indent=2)
    logger.info("Threshold exported -> %s", threshold_path)

    # Save training history and evaluation metrics
    ae.save_history(logs_dir / "gru_training_history.json")
    with open(logs_dir / "gru_evaluation.json", "w") as f:
        json.dump(test_results, f, indent=2)
    logger.info("Evaluation log saved -> %s", logs_dir / "gru_evaluation.json")

    logger.info("\n" + "=" * 65)
    logger.info("   GRU Autoencoder training complete!")
    logger.info("   Model saved:     %s", model_path)
    logger.info("   Threshold:       %.6f", ae.threshold_)
    logger.info("   Test F1-Score:   %.4f", test_results["f1_score"])
    logger.info("   Test AUC-ROC:    %.4f", test_results["auc_roc"])
    logger.info("   Inference Speed: %.4f ms / sequence", test_results["latency_ms_per_sequence"])
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
