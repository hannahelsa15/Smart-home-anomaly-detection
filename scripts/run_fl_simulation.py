"""
run_fl_simulation.py
====================
End-to-end Federated Learning simulation script for smart home anomaly detection.

Simulates multiple independent smart home edge clients collaboratively training
a global GRU Autoencoder without ever sharing raw household network traffic.

Usage
-----
    # Standard Federated Learning (FedAvg with 3 smart homes, 3 rounds)
    python ml/scripts/run_fl_simulation.py --num-clients 3 --rounds 3 --local-epochs 1

    # Differentially Private Federated Learning (DP-FL)
    python ml/scripts/run_fl_simulation.py --num-clients 3 --rounds 3 --use-dp --noise-multiplier 1.1

Author: Auto-generated for Final Year Project
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np

# Make src/ importable
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.models.gru_autoencoder import create_sequences, labels_for_sequences
from src.federated.fl_manager import FederatedLearningOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run Federated Learning simulation across smart home clients."
    )
    p.add_argument(
        "--num-clients",
        type=int,
        default=3,
        help="Number of simulated smart home edge clients (default: 3).",
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of federated communication rounds (default: 3).",
    )
    p.add_argument(
        "--local-epochs",
        type=int,
        default=1,
        help="Number of local training epochs per client per round (default: 1).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for client training (default: 32).",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=10,
        help="Time steps per sequence window (default: 10).",
    )
    p.add_argument(
        "--use-dp",
        action="store_true",
        help="Enable Differential Privacy (DP-SGD) during local client training (DP-FL).",
    )
    p.add_argument(
        "--noise-multiplier",
        type=float,
        default=1.1,
        help="DP noise multiplier if --use-dp is enabled.",
    )
    p.add_argument(
        "--l2-clip",
        type=float,
        default=1.0,
        help="DP L2 gradient clipping norm if --use-dp is enabled.",
    )
    p.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Directory containing X_train.npy and test splits.",
    )
    p.add_argument(
        "--output-dir",
        default="models",
        help="Directory to save the aggregated federated model.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    splits_dir = _ML_DIR / args.splits_dir
    output_dir = _ML_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data splits
    x_train_path = splits_dir / "X_train.npy"
    y_train_path = splits_dir / "y_train.npy"
    x_test_path = splits_dir / "X_test.npy"
    y_test_path = splits_dir / "y_test.npy"

    if not x_train_path.exists():
        logger.warning("Splits not found. Generating synthetic baseline sequences...")
        rng = np.random.default_rng(42)
        X_train_raw = rng.normal(0.0, 1.0, size=(1500, 12)).astype(np.float32)
        y_train_raw = np.zeros(1500, dtype=int)
        X_test_raw = np.vstack([
            rng.normal(0.0, 1.0, size=(300, 12)),
            rng.normal(4.0, 2.0, size=(100, 12)),
        ]).astype(np.float32)
        y_test_raw = np.array([0] * 300 + [1] * 100)
    else:
        X_train_raw = np.load(x_train_path)
        y_train_raw = np.load(y_train_path)
        X_test_raw = np.load(x_test_path)
        y_test_raw = np.load(y_test_path)

        # Check if test split has attack samples; if not, inject anomalies for evaluation
        if len(np.unique(y_test_raw)) < 2:
            rng = np.random.default_rng(42)
            n_att = max(100, int(len(X_test_raw) * 0.2))
            X_att = rng.normal(loc=np.mean(X_test_raw) + 3.5, scale=2.5, size=(n_att, X_test_raw.shape[1])).astype(np.float32)
            X_test_raw = np.vstack([X_test_raw, X_att])
            y_test_raw = np.concatenate([y_test_raw, np.ones(n_att, dtype=int)])

    # Filter normal training traffic (unsupervised anomaly detection)
    normal_mask = (y_train_raw == 0)
    X_normal = X_train_raw[normal_mask] if np.any(normal_mask) else X_train_raw

    # Convert to sequences
    # Cap training sequences for quick simulation if very large
    max_train_samples = min(len(X_normal), 6000)
    X_train_seq = create_sequences(X_normal[:max_train_samples], seq_len=args.seq_len, step=1)
    X_test_seq = create_sequences(X_test_raw[:1500], seq_len=args.seq_len, step=1)
    y_test_seq = labels_for_sequences(y_test_raw[:1500], seq_len=args.seq_len, step=1, strategy="any")

    n_features = X_train_seq.shape[2]
    logger.info("Sequence dimension: (seq_len=%d, n_features=%d)", args.seq_len, n_features)

    # 2. Initialize and run Federated Learning Orchestrator
    orchestrator = FederatedLearningOrchestrator(
        num_clients=args.num_clients,
        seq_len=args.seq_len,
        n_features=n_features,
        encoding_dim=16,
        hidden_units=[64, 32],
        use_dp=args.use_dp,
        dp_noise_multiplier=args.noise_multiplier,
        dp_l2_clip=args.l2_clip,
    )

    orchestrator.run_simulation(
        X_train_seq=X_train_seq,
        X_test_seq=X_test_seq,
        y_test_seq=y_test_seq,
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
