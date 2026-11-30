"""
train_isolation_forest.py
=========================
End-to-end training script for the Isolation Forest anomaly detector.

Pipeline
--------
  1. Load preprocessed numpy splits (from run_preprocessing.py)
     OR re-run the full data pipeline from raw CSVs if splits not found.
  2. Filter training set to normal traffic only (unsupervised approach).
  3. Train IsolationForestDetector.
  4. Evaluate on the full test set (normal + attack).
  5. Save model + metadata to ml/models/.
  6. Save evaluation results to ml/logs/if_evaluation.json.

Run from the workspace root (d:/crop-management-website/):
    python ml/scripts/train_isolation_forest.py
    python ml/scripts/train_isolation_forest.py --contamination 0.05
    python ml/scripts/train_isolation_forest.py --n-estimators 200 --dataset ton_iot

Author: Auto-generated for Final Year Project
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# ── Make src/ importable regardless of where this script is called from ──────
_ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ML_DIR))

from src.models.isolation_forest import IsolationForestDetector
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
        description="Train and evaluate the Isolation Forest anomaly detector."
    )
    p.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Directory containing X_train/val/test.npy splits (relative to ml/).",
    )
    p.add_argument(
        "--models-dir",
        default="models",
        help="Output directory for saved model (relative to ml/).",
    )
    p.add_argument(
        "--logs-dir",
        default="logs",
        help="Output directory for evaluation JSON (relative to ml/).",
    )
    p.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of isolation trees (default: 100).",
    )
    p.add_argument(
        "--contamination",
        type=str,
        default="auto",
        help="Expected fraction of anomalies in training data. "
             "Use 'auto' or a float like 0.05 (default: auto).",
    )
    p.add_argument(
        "--threshold-percentile",
        type=float,
        default=5.0,
        help="Percentile of training scores used to set the decision threshold "
             "(default: 5.0 → flags top 5%% most anomalous).",
    )
    p.add_argument(
        "--dataset",
        choices=["ton_iot", "nbaiot", "both"],
        default="both",
        help="Dataset source — used only if splits need to be regenerated.",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Cap rows per dataset when regenerating splits.",
    )
    return p.parse_args()


# ─────────────────────────────────────────────
# Helper: load splits or regenerate them
# ─────────────────────────────────────────────

def load_or_generate_splits(
    splits_dir: Path,
    dataset: str,
    max_rows: int | None,
) -> tuple[np.ndarray, ...]:
    """
    Try to load pre-saved numpy splits.
    If not found, run the full preprocessing pipeline to generate them.
    """
    X_train_path = splits_dir / "X_train.npy"

    if X_train_path.exists():
        logger.info("Loading pre-saved splits from %s …", splits_dir)
        return load_splits(splits_dir)

    # Splits missing — run the full preprocessing pipeline
    logger.info("Splits not found in %s — running preprocessing …", splits_dir)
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
# Main
# ─────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("  Isolation Forest Training — Privacy-Preserving AD")
    logger.info("=" * 60)

    splits_dir  = _ML_DIR / args.splits_dir
    models_dir  = _ML_DIR / args.models_dir
    logs_dir    = _ML_DIR / args.logs_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load data ────────────────────────────────────────
    logger.info("\n[1/4] Loading splits …")
    X_train, X_val, X_test, y_train, y_val, y_test = load_or_generate_splits(
        splits_dir, args.dataset, args.max_rows
    )
    logger.info(
        "Shapes → Train: %s | Val: %s | Test: %s",
        X_train.shape, X_val.shape, X_test.shape,
    )
    logger.info(
        "Attack %% → Train: %.1f%% | Val: %.1f%% | Test: %.1f%%",
        y_train.mean() * 100, y_val.mean() * 100, y_test.mean() * 100,
    )

    # ── Step 2: Filter normal-only training data ─────────────────
    # Isolation Forest is UNSUPERVISED — trained only on normal traffic.
    # Using only label=0 rows ensures the model learns what "normal" looks
    # like without being contaminated by attack patterns.
    logger.info("\n[2/4] Filtering training data to normal traffic only …")
    X_train_normal = X_train[y_train == 0]
    logger.info(
        "Normal training samples: %d / %d (%.1f%%)",
        len(X_train_normal), len(X_train),
        len(X_train_normal) / len(X_train) * 100,
    )

    # Edge case: if ALL training data is labelled normal, use all of it
    if len(X_train_normal) == 0:
        logger.warning(
            "No normal samples found — using full training set. "
            "This may happen with normal_only=True preprocessing."
        )
        X_train_normal = X_train

    # ── Step 3: Parse contamination ──────────────────────────────
    contamination = args.contamination
    try:
        contamination = float(contamination)  # convert "0.05" → 0.05
        logger.info("Contamination set to %.4f", contamination)
    except ValueError:
        contamination = "auto"               # keep "auto" as string
        logger.info("Contamination set to 'auto'")

    # ── Step 4: Train ────────────────────────────────────────────
    logger.info("\n[3/4] Training Isolation Forest …")
    detector = IsolationForestDetector(
        params={
            "n_estimators":  args.n_estimators,
            "contamination": contamination,
        },
        threshold_percentile=args.threshold_percentile,
    )
    detector.fit(X_train_normal)

    # Also evaluate on validation set for hyper-param tuning feedback
    logger.info("\n--- Validation set performance ---")
    val_results = detector.evaluate(X_val, y_val, verbose=True)

    # ── Step 5: Evaluate on test set ─────────────────────────────
    logger.info("\n[4/4] Evaluating on held-out test set …")
    test_results = detector.evaluate(X_test, y_test, verbose=True)

    # ── Step 6: Save model ───────────────────────────────────────
    model_path = models_dir / "isolation_forest.joblib"
    meta_path  = models_dir / "if_meta.json"
    detector.save(model_path=model_path, meta_path=meta_path)

    # ── Step 7: Save evaluation log ──────────────────────────────
    log_data = {
        "validation": val_results,
        "test":       test_results,
        "hyperparams": {
            "n_estimators":          args.n_estimators,
            "contamination":         str(args.contamination),
            "threshold_percentile":  args.threshold_percentile,
        },
    }
    log_path = logs_dir / "if_evaluation.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    logger.info("Evaluation log saved → %s", log_path)

    # ── Summary ──────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("  ✅ Isolation Forest training complete!")
    logger.info("  Model : %s", model_path)
    logger.info("  Test F1      : %.4f", test_results["f1_score"])
    logger.info("  Test AUC-ROC : %.4f", test_results["auc_roc"])
    logger.info("  Latency      : %.4f ms/sample", test_results["latency_ms_per_sample"])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
