"""
export_models.py
================
Runner script to export all trained models into lightweight edge formats
(joblib + TensorFlow Lite FP32 & INT8 Quantized + ONNX) and create the
complete Raspberry Pi deployment package.

Outputs Created in `ml/models/deployment/`:
-------------------------------------------
  ├── isolation_forest.joblib        (~300 KB) — Scikit-learn pre-filter
  ├── if_meta.json                   — Threshold and hyperparameters
  ├── gru_autoencoder.tflite         (~235 KB) — Float32 TFLite detector
  ├── gru_autoencoder_quant.tflite   (~112 KB) — Quantized INT8 detector
  ├── gru_autoencoder.onnx           (Optional ONNX runtime binary)
  ├── scaler.joblib                  — Fitted RobustScaler for real-time input
  ├── feature_columns.json           — 10-12 active feature columns
  ├── threshold.json                 — Calibrated reconstruction error threshold
  └── manifest.json                  — Complete edge deployment manifest

Usage
-----
    python ml/scripts/export_models.py
    python ml/scripts/export_models.py --output-dir models/deployment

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

from src.export.exporter import package_for_edge_deployment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export anomaly detection models to lightweight edge formats."
    )
    p.add_argument(
        "--models-dir",
        default="models",
        help="Directory containing trained model weights (.joblib, .keras).",
    )
    p.add_argument(
        "--scalers-dir",
        default="scalers",
        help="Directory containing scaler.joblib and feature_columns.json.",
    )
    p.add_argument(
        "--output-dir",
        default="models/deployment",
        help="Output directory for edge deployment files.",
    )
    p.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Directory containing data splits for quantization calibration.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 65)
    logger.info("     Exporting Models for Edge Deployment (Raspberry Pi)")
    logger.info("=" * 65)

    models_dir = _ML_DIR / args.models_dir
    scalers_dir = _ML_DIR / args.scalers_dir
    output_dir = _ML_DIR / args.output_dir
    splits_dir = _ML_DIR / args.splits_dir

    # Load sample normal sequences for calibration if available
    rep_data = None
    x_val_path = splits_dir / "X_val.npy"
    if x_val_path.exists():
        logger.info("Loading validation sequences for INT8 quantization calibration...")
        x_val = np.load(x_val_path, allow_pickle=True)
        from src.models.gru_autoencoder import create_sequences
        rep_data = create_sequences(x_val[:500], seq_len=10, step=1)

    # Run edge packaging
    manifest = package_for_edge_deployment(
        models_dir=models_dir,
        scalers_dir=scalers_dir,
        output_dir=output_dir,
        representative_data=rep_data,
    )

    print("\n" + "=" * 65)
    print("           EDGE DEPLOYMENT BUNDLE SUMMARY")
    print("=" * 65)
    print(f"Target Directory: {output_dir}")
    print("-" * 65)

    total_size = 0.0
    for f in output_dir.glob("*"):
        sz = f.stat().st_size / 1024.0
        total_size += sz
        print(f"  • {f.name:<32} {sz:>8.1f} KB")

    print("-" * 65)
    print(f"  Total Edge Bundle Size:            {total_size:>8.1f} KB (~{total_size/1024:.2f} MB)")
    print("=" * 65)
    print("\n✅ All models successfully exported and ready for Raspberry Pi deployment!\n")


if __name__ == "__main__":
    main()
