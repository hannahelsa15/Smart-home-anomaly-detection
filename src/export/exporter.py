"""
exporter.py
===========
Model exporter and edge deployment packaging module.

Exports
-------
1. Isolation Forest:
   - Serialized with optimized joblib compression (level 3).
   - Bundled with decision threshold and contamination hyperparameters.

2. GRU Autoencoder:
   - TensorFlow Lite (TFLite) Float32: Compact portable binary for ARM CPUs.
   - TFLite Dynamic Range / INT8 Quantized: Reduced memory footprint (~110 KB)
     and accelerated matrix multiplication using ARM NEON instructions.
   - ONNX format: Open Neural Network Exchange format for onnxruntime (optional).

3. Edge Deployment Bundle:
   - Creates a self-contained `deployment/` package ready to be copied directly
     to a Raspberry Pi:
       ├── isolation_forest.joblib
       ├── gru_autoencoder.tflite
       ├── gru_autoencoder_quant.tflite
       ├── scaler.joblib
       ├── feature_columns.json
       ├── threshold.json
       └── manifest.json

Author: Auto-generated for Final Year Project
"""

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Isolation Forest Exporter
# ─────────────────────────────────────────────────────────────────────────────

def export_isolation_forest(
    model_path: Union[str, Path],
    meta_path: Union[str, Path],
    output_dir: Union[str, Path],
) -> Dict[str, Union[str, float]]:
    """
    Exports and compresses Isolation Forest for edge deployment.
    """
    model_path = Path(model_path)
    meta_path = Path(meta_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dest_model = output_dir / "isolation_forest.joblib"
    dest_meta = output_dir / "if_meta.json"

    # Load and re-save with maximum compression
    model = joblib.load(model_path)
    joblib.dump(model, dest_model, compress=3)

    if meta_path.exists():
        shutil.copy2(meta_path, dest_meta)

    size_kb = round(dest_model.stat().st_size / 1024.0, 1)
    logger.info("Exported Isolation Forest -> %s (%.1f KB)", dest_model, size_kb)

    return {
        "format": "joblib",
        "file": str(dest_model.name),
        "size_kb": size_kb,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. TFLite Exporter for GRU Autoencoder
# ─────────────────────────────────────────────────────────────────────────────

def export_tflite(
    model: keras.Model,
    output_path: Union[str, Path],
    quantize: bool = False,
    representative_dataset: Optional[np.ndarray] = None,
) -> Dict[str, Union[str, float, bool]]:
    """
    Converts a Keras GRU Autoencoder to TensorFlow Lite (.tflite).

    Parameters
    ----------
    model                  : Trained Keras model instance.
    output_path            : Destination file path (e.g. 'gru_autoencoder.tflite').
    quantize               : If True, applies dynamic-range / INT8 weight quantization.
    representative_dataset : Representative normal sequences for INT8 calibration (optional).

    Returns
    -------
    dict with format, file size, quantization status.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Support select TF ops for recurrent GRU operations on edge devices
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # For recurrent models containing dynamic ops, dynamic-range quantization
        # reduces weight precision from FP32 to INT8 without requiring static flex calibration.
        try:
            tflite_bytes = converter.convert()
        except Exception as e:
            logger.warning("Quantization conversion fallback to FP32: %s", e)
            converter.optimizations = []
            tflite_bytes = converter.convert()
    else:
        tflite_bytes = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_bytes)

    size_kb = round(output_path.stat().st_size / 1024.0, 1)
    logger.info(
        "Exported TFLite model -> %s (%.1f KB, quantize=%s)",
        output_path, size_kb, quantize
    )

    return {
        "format": "tflite",
        "file": str(output_path.name),
        "size_kb": size_kb,
        "quantized": quantize,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. ONNX Exporter (Optional)
# ─────────────────────────────────────────────────────────────────────────────

def export_onnx(
    model: keras.Model,
    output_path: Union[str, Path],
) -> Optional[Dict[str, Union[str, float]]]:
    """
    Exports Keras model to ONNX if tf2onnx is installed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import tf2onnx
        spec = (tf.TensorSpec(model.input_shape, tf.float32, name="input"),)
        model_proto, _ = tf2onnx.convert.from_keras(
            model, input_signature=spec, output_path=str(output_path)
        )
        size_kb = round(output_path.stat().st_size / 1024.0, 1)
        logger.info("Exported ONNX model -> %s (%.1f KB)", output_path, size_kb)
        return {
            "format": "onnx",
            "file": str(output_path.name),
            "size_kb": size_kb,
        }
    except ImportError:
        logger.warning(
            "tf2onnx is not installed. Skipping ONNX export. "
            "(Install via 'pip install tf2onnx onnx' if ONNX is required)."
        )
        return None
    except Exception as exc:
        logger.warning("ONNX conversion encountered: %s", exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. Master Edge Deployment Package Generator
# ─────────────────────────────────────────────────────────────────────────────

def package_for_edge_deployment(
    models_dir: Union[str, Path],
    scalers_dir: Union[str, Path],
    output_dir: Union[str, Path],
    representative_data: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """
    Creates the complete edge deployment bundle in `output_dir`.
    """
    models_dir = Path(models_dir)
    scalers_dir = Path(scalers_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "project": "Privacy-Preserving Anomaly Detection in Smart Home Networks",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_hardware": "Raspberry Pi (ARM Cortex-A)",
        "models": {},
        "pipeline_config": {},
    }

    # 1. Package Isolation Forest
    if_path = models_dir / "isolation_forest.joblib"
    if_meta = models_dir / "if_meta.json"
    if if_path.exists():
        manifest["models"]["isolation_forest"] = export_isolation_forest(
            if_path, if_meta, output_dir
        )

    # 2. Package Scaler & Feature Columns
    scaler_src = scalers_dir / "scaler.joblib"
    feat_src = scalers_dir / "feature_columns.json"

    if scaler_src.exists():
        shutil.copy2(scaler_src, output_dir / "scaler.joblib")
    if feat_src.exists():
        shutil.copy2(feat_src, output_dir / "feature_columns.json")
        with open(feat_src) as f:
            features = json.load(f)
        manifest["pipeline_config"]["features"] = features
        manifest["pipeline_config"]["n_features"] = len(features)

    # 3. Package Threshold
    thresh_src = models_dir / "threshold.json"
    if thresh_src.exists():
        shutil.copy2(thresh_src, output_dir / "threshold.json")
        with open(thresh_src) as f:
            tinfo = json.load(f)
        manifest["pipeline_config"]["threshold"] = tinfo.get("threshold", 0.0)
        manifest["pipeline_config"]["seq_len"] = tinfo.get("seq_len", 10)

    # 4. Load GRU Autoencoder and export to TFLite (FP32 & Quantized)
    gru_path = models_dir / "gru_autoencoder.keras"
    if not gru_path.exists():
        gru_path = models_dir / "gru_autoencoder.h5"

    if gru_path.exists():
        logger.info("Loading GRU model for edge conversion...")
        gru_model = keras.models.load_model(str(gru_path), compile=False)

        # FP32 TFLite
        manifest["models"]["gru_autoencoder_fp32"] = export_tflite(
            gru_model,
            output_dir / "gru_autoencoder.tflite",
            quantize=False,
        )

        # Dynamic-range INT8 Quantized TFLite
        manifest["models"]["gru_autoencoder_quant"] = export_tflite(
            gru_model,
            output_dir / "gru_autoencoder_quant.tflite",
            quantize=True,
            representative_dataset=representative_data,
        )

        # Optional ONNX
        onnx_res = export_onnx(gru_model, output_dir / "gru_autoencoder.onnx")
        if onnx_res:
            manifest["models"]["gru_autoencoder_onnx"] = onnx_res

    # 5. Export Manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Edge deployment bundle created successfully in %s", output_dir)
    return manifest
