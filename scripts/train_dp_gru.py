"""
train_dp_gru.py
===============
End-to-end training script for the Differentially Private GRU Autoencoder.

Features
--------
  1. Trains GRU Autoencoder with formal (ε, δ)-Differential Privacy using DP-SGD.
  2. Bounded gradient sensitivity via micro-batch L2 clipping.
  3. Calibrated Gaussian noise addition to protect smart home IoT network privacy.
  4. Tracks privacy expenditure ε dynamically using Rényi Differential Privacy (RDP).
  5. Computes reconstruction error threshold on private representations.
  6. Evaluates utility vs privacy trade-off on held-out test data.

Usage
-----
    python ml/scripts/train_dp_gru.py
    python ml/scripts/train_dp_gru.py --noise-multiplier 1.2 --l2-norm-clip 1.0 --epochs 20
    python ml/scripts/train_dp_gru.py --noise-multiplier 0.8  # Lower noise -> higher accuracy, higher epsilon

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
from src.privacy.dp_training import DPSGDAutoencoderTrainer, compute_epsilon
from src.data.preprocessor import load_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Differentially Private GRU Autoencoder on normal IoT flows."
    )
    p.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Directory containing X_train/val/test.npy splits.",
    )
    p.add_argument(
        "--models-dir",
        default="models",
        help="Output directory for saved DP models.",
    )
    p.add_argument(
        "--logs-dir",
        default="logs",
        help="Output directory for DP evaluation metrics.",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=10,
        help="Time steps per sequence window (default: 10).",
    )
    p.add_argument(
        "--step",
        type=int,
        default=1,
        help="Stride between sequence windows (default: 1).",
    )
    p.add_argument(
        "--encoding-dim",
        type=int,
        default=16,
        help="Bottleneck latent dimension (default: 16).",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of DP-SGD training epochs (default: 15).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for DP-SGD (default: 64).",
    )
    p.add_argument(
        "--l2-norm-clip",
        type=float,
        default=1.0,
        help="Maximum gradient clipping norm C (default: 1.0).",
    )
    p.add_argument(
        "--noise-multiplier",
        type=float,
        default=1.1,
        help="Gaussian noise scale sigma = sigma_raw / C (default: 1.1).",
    )
    p.add_argument(
        "--target-delta",
        type=float,
        default=1e-5,
        help="Target privacy violation probability delta (default: 1e-5).",
    )
    p.add_argument(
        "--num-microbatches",
        type=int,
        default=4,
        help="Number of microbatches per batch (default: 4).",
    )
    p.add_argument(
        "--threshold-pct",
        type=float,
        default=95.0,
        help="Percentile of normal reconstruction error used as threshold (default: 95.0).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 65)
    logger.info("  Differentially Private GRU Autoencoder Training")
    logger.info("=" * 65)

    splits_dir = _ML_DIR / args.splits_dir
    models_dir = _ML_DIR / args.models_dir
    logs_dir = _ML_DIR / args.logs_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load splits ──────────────────────────────────────────
    logger.info("\n[1/5] Loading preprocessed data splits ...")
    X_train = np.load(splits_dir / "X_train.npy")
    y_train = np.load(splits_dir / "y_train.npy")
    X_test = np.load(splits_dir / "X_test.npy")
    y_test = np.load(splits_dir / "y_test.npy")

    n_features = X_train.shape[1]
    logger.info("Loaded features: %d", n_features)

    # ── 2. Isolate normal traffic ───────────────────────────────
    logger.info("\n[2/5] Filtering normal traffic (unsupervised learning) ...")
    train_normal_mask = (y_train == 0)
    X_train_normal = X_train[train_normal_mask] if np.any(train_normal_mask) else X_train
    logger.info("Normal training samples: %d", len(X_train_normal))

    # ── 3. Create temporal sequences ────────────────────────────
    logger.info("\n[3/5] Constructing sequence windows (seq_len=%d) ...", args.seq_len)
    X_train_seq = create_sequences(X_train_normal, seq_len=args.seq_len, step=args.step)
    X_test_seq = create_sequences(X_test, seq_len=args.seq_len, step=args.step)
    y_test_seq = labels_for_sequences(y_test, seq_len=args.seq_len, step=args.step, strategy="any")

    logger.info("Training sequences: %s | Test sequences: %s", X_train_seq.shape, X_test_seq.shape)

    # ── 4. Build Model & Train with DP-SGD ──────────────────────
    logger.info("\n[4/5] Initialising DP-SGD Trainer ...")
    ae = GRUAutoencoder(
        seq_len=args.seq_len,
        n_features=n_features,
        encoding_dim=args.encoding_dim,
        hidden_units=[64, 32],
        dropout_rate=0.1,
        threshold_pct=args.threshold_pct,
    )
    ae.build_model()

    dp_trainer = DPSGDAutoencoderTrainer(
        model=ae.model,
        learning_rate=1e-3,
        l2_norm_clip=args.l2_norm_clip,
        noise_multiplier=args.noise_multiplier,
        num_microbatches=args.num_microbatches,
        target_delta=args.target_delta,
    )

    dp_history = dp_trainer.fit_dp(
        X_train_seq=X_train_seq,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=True,
    )

    # ── 5. Compute Adaptive Anomaly Threshold ───────────────────
    logger.info("\n[5/5] Determining Anomaly Detection Threshold ...")
    ae._compute_threshold(X_train_seq)
    ae._fitted = True

    # ── 6. Evaluate Model on Test Set ───────────────────────────
    test_results = ae.evaluate(X_test_seq, y_test_seq, verbose=True)

    # Attach privacy accounting to evaluation report
    final_eps = dp_history["epsilon"][-1]
    test_results["differential_privacy"] = {
        "enabled": True,
        "epsilon": round(float(final_eps), 3),
        "delta": float(args.target_delta),
        "noise_multiplier": float(args.noise_multiplier),
        "l2_norm_clip": float(args.l2_norm_clip),
        "epochs": int(args.epochs),
    }

    # ── 7. Save DP Model Artifacts ──────────────────────────────
    model_path = models_dir / "gru_autoencoder_dp.keras"
    meta_path = models_dir / "gru_dp_meta.json"
    threshold_path = models_dir / "threshold_dp.json"

    ae.save(model_path=model_path, meta_path=meta_path)

    threshold_info = {
        "model": "GRU_Autoencoder_DP",
        "threshold": float(ae.threshold_),
        "threshold_pct": float(args.threshold_pct),
        "mean_re_normal": float(test_results.get("mean_re_normal", 0.0)),
        "mean_re_attack": float(test_results.get("mean_re_attack", 0.0)),
        "privacy": {
            "epsilon": round(float(final_eps), 3),
            "delta": float(args.target_delta),
        },
    }
    with open(threshold_path, "w") as f:
        json.dump(threshold_info, f, indent=2)

    with open(logs_dir / "gru_dp_evaluation.json", "w") as f:
        json.dump(test_results, f, indent=2)

    logger.info("\n" + "=" * 65)
    logger.info("  Differentially Private GRU Autoencoder Training Complete!")
    logger.info("  Saved Model : %s", model_path)
    logger.info("  Privacy Loss: (ε = %.2f, δ = %.0e)", final_eps, args.target_delta)
    logger.info("  Test F1-Score: %.4f", test_results["f1_score"])
    logger.info("  Test AUC-ROC : %.4f", test_results["auc_roc"])
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
