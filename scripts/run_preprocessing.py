"""
run_preprocessing.py
====================
Entry-point script — orchestrates the full data loading and preprocessing
pipeline from raw CSVs to saved numpy splits + scaler artifacts.

Run from the ml/ directory:
    python scripts/run_preprocessing.py [--dataset both] [--normal-only] [--max-rows 50000]

Outputs
-------
  ml/data/processed/   — (optional) cleaned CSV snapshot
  ml/data/splits/      — X_train/val/test.npy + y_train/val/test.npy
  ml/scalers/          — scaler.joblib, imputer.joblib, feature_columns.json
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the ml/ directory or workspace root
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.data.loader import load_combined
from src.data.preprocessor import Preprocessor, save_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run data loading and preprocessing pipeline.")
    p.add_argument(
        "--dataset",
        choices=["ton_iot", "nbaiot", "both"],
        default="both",
        help="Which dataset(s) to load (default: both).",
    )
    p.add_argument(
        "--normal-only",
        action="store_true",
        help="Load only normal (non-attack) traffic — for unsupervised training.",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Cap rows per dataset (useful for quick iteration).",
    )
    p.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Fraction of data to hold out for testing (default: 0.15).",
    )
    p.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Fraction of data for validation (default: 0.15).",
    )
    p.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Output directory for numpy split files (relative to ml/).",
    )
    p.add_argument(
        "--scalers-dir",
        default="scalers",
        help="Output directory for scaler artifacts (relative to ml/).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("Privacy-Preserving Anomaly Detection — Preprocessing")
    logger.info("=" * 60)
    logger.info("Dataset    : %s", args.dataset)
    logger.info("Normal only: %s", args.normal_only)
    logger.info("Max rows   : %s", args.max_rows or "unlimited")

    # ── 1. Load data ─────────────────────────────────────────────
    logger.info("\n[1/3] Loading raw data...")
    df = load_combined(
        dataset=args.dataset,
        normal_only=args.normal_only,
        max_rows_per_dataset=args.max_rows,
    )
    logger.info("Loaded shape: %s", df.shape)

    # ── 2. Preprocess ────────────────────────────────────────────
    logger.info("\n[2/3] Preprocessing...")
    pp = Preprocessor(
        test_size=args.test_size,
        val_size=args.val_size,
    )
    X_train, X_val, X_test, y_train, y_val, y_test = pp.fit_transform(df)

    logger.info("Feature columns (%d): %s",
                len(pp.feature_cols), pp.feature_cols[:8])

    # ── 3. Save artifacts ────────────────────────────────────────
    logger.info("\n[3/3] Saving artifacts...")

    splits_dir  = _ML_DIR / args.splits_dir
    scalers_dir = _ML_DIR / args.scalers_dir

    save_splits(X_train, X_val, X_test, y_train, y_val, y_test, out_dir=splits_dir)
    pp.save(save_dir=scalers_dir)

    logger.info("\n✅ Preprocessing complete!")
    logger.info("  Splits  → %s", splits_dir)
    logger.info("  Scalers → %s", scalers_dir)
    logger.info("  Train shape: %s | Val: %s | Test: %s",
                X_train.shape, X_val.shape, X_test.shape)


if __name__ == "__main__":
    main()
