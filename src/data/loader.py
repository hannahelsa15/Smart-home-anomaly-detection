"""
loader.py
=========
Handles loading of raw network traffic datasets for anomaly detection.

Supported datasets:
  - TON_IoT  : UNSW Canberra IoT network traffic dataset (primary)
  - N-BaIoT  : UCI botnet detection dataset with per-device CSVs (secondary)

Usage
-----
    from src.data.loader import load_ton_iot, load_nbaiot, load_combined

Author: Auto-generated for Final Year Project
"""

import os
import glob
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Default paths  (relative to ml/ directory)
# ──────────────────────────────────────────────
_BASE_DIR = Path(__file__).resolve().parents[3] / "ml"
TON_IOT_DIR = _BASE_DIR / "data" / "raw" / "ton_iot"
NBAIOT_DIR  = _BASE_DIR / "data" / "raw" / "nbaiot"

# ──────────────────────────────────────────────
# TON_IoT column constants
# ──────────────────────────────────────────────
# The TON_IoT network dataset contains these key columns.
# Adjust names to match your specific CSV headers.
TON_IOT_LABEL_COL  = "label"      # 0 = normal, 1 = attack
TON_IOT_TYPE_COL   = "type"       # attack type string (e.g. 'normal', 'ddos', ...)
TON_IOT_DROP_COLS  = [            # columns to drop before processing
    "ts",                         # raw timestamp string
    "uid",                        # connection ID
    "id.orig_h", "id.resp_h",     # IP addresses (high cardinality identifiers)
]

# ──────────────────────────────────────────────
# N-BaIoT column constants
# ──────────────────────────────────────────────
# N-BaIoT has no explicit label column — filename encodes the class.
# Files in subfolders named 'benign' are normal; others are attacks.
NBAIOT_BENIGN_KEYWORD = "benign"  # keyword in folder/file path for normal traffic


# ══════════════════════════════════════════════
# TON_IoT Loader
# ══════════════════════════════════════════════

def load_ton_iot(
    data_dir: Optional[str | Path] = None,
    file_pattern: str = "*.csv",
    label_col: str = TON_IOT_LABEL_COL,
    drop_cols: list[str] = TON_IOT_DROP_COLS,
    normal_only: bool = False,
    max_rows: Optional[int] = None,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """
    Load one or more TON_IoT CSV files from *data_dir* into a single DataFrame.

    Parameters
    ----------
    data_dir   : Path to the folder containing TON_IoT CSVs.
                 Defaults to ml/data/raw/ton_iot/.
    file_pattern: Glob pattern to match CSV files (default: '*.csv').
    label_col  : Name of the binary label column (0=normal, 1=attack).
    drop_cols  : Columns to drop immediately after loading.
    normal_only: If True, return only rows where label == 0.
                 Use this for unsupervised training.
    max_rows   : Cap total rows (useful for quick testing).
    encoding   : File encoding (default: 'utf-8').

    Returns
    -------
    pd.DataFrame with a guaranteed 'label' column (int).
    """
    data_dir = Path(data_dir) if data_dir else TON_IOT_DIR
    csv_files = sorted(glob.glob(str(data_dir / file_pattern)))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir!r}. "
            "Please place TON_IoT CSVs in ml/data/raw/ton_iot/"
        )

    logger.info("TON_IoT — found %d file(s) in %s", len(csv_files), data_dir)

    chunks = []
    for fpath in csv_files:
        logger.info("  Loading: %s", os.path.basename(fpath))
        try:
            df = pd.read_csv(
                fpath,
                encoding=encoding,
                low_memory=False,
                nrows=max_rows,          # per-file cap when testing
            )
            chunks.append(df)
        except UnicodeDecodeError:
            # Fallback encoding for files with special characters
            df = pd.read_csv(fpath, encoding="latin-1", low_memory=False, nrows=max_rows)
            chunks.append(df)
        except Exception as exc:
            logger.warning("  Skipped %s — %s", fpath, exc)

    if not chunks:
        raise RuntimeError("All TON_IoT files failed to load.")

    data = pd.concat(chunks, ignore_index=True)
    logger.info("TON_IoT — raw shape: %s", data.shape)

    # ── Normalise label column ──────────────────
    data = _normalise_label_ton_iot(data, label_col)

    # ── Drop unwanted identifier columns ───────
    drop_existing = [c for c in drop_cols if c in data.columns]
    if drop_existing:
        data.drop(columns=drop_existing, inplace=True)
        logger.info("Dropped columns: %s", drop_existing)

    # ── Optional: normal traffic only ──────────
    if normal_only:
        before = len(data)
        data = data[data[label_col] == 0].reset_index(drop=True)
        logger.info(
            "normal_only=True: kept %d / %d rows", len(data), before
        )

    # ── Apply global row cap if needed ─────────
    if max_rows and len(data) > max_rows:
        data = data.sample(n=max_rows, random_state=42).reset_index(drop=True)

    logger.info("TON_IoT — final shape: %s | labels: %s",
                data.shape, data[label_col].value_counts().to_dict())
    return data


def _normalise_label_ton_iot(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """
    Ensure the label column exists and contains integers (0=normal, 1=attack).

    TON_IoT sometimes ships labels as strings ('normal', '0', '1', etc.)
    or via a 'type' column.  This function handles all variants.
    """
    if label_col in df.columns:
        # Map string labels to int
        lbl = df[label_col].astype(str).str.strip().str.lower()
        df[label_col] = lbl.map(
            lambda x: 0 if x in ("0", "normal", "benign") else 1
        ).astype(int)
    elif TON_IOT_TYPE_COL in df.columns:
        # Derive from 'type' column when 'label' is absent
        logger.warning("'%s' column not found — deriving from '%s'",
                       label_col, TON_IOT_TYPE_COL)
        df[label_col] = (
            df[TON_IOT_TYPE_COL]
            .astype(str).str.strip().str.lower()
            .apply(lambda x: 0 if x == "normal" else 1)
        )
    else:
        logger.warning(
            "No label column found — assigning label=0 (assuming normal traffic)."
        )
        df[label_col] = 0

    return df


# ══════════════════════════════════════════════
# N-BaIoT Loader
# ══════════════════════════════════════════════

def load_nbaiot(
    data_dir: Optional[str | Path] = None,
    benign_keyword: str = NBAIOT_BENIGN_KEYWORD,
    normal_only: bool = False,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load N-BaIoT CSVs from *data_dir*.

    N-BaIoT folder structure (expected):
        nbaiot/
            Danmini_Doorbell/
                benign_traffic.csv
                gafgyt_attacks/
                    combo.csv  scan.csv  ...
                mirai_attacks/
                    ack.csv  scan.csv  ...
            Ecobee_Thermostat/
                ...

    The label (0 / 1) is derived from the file path:
    - Any path containing *benign_keyword* → label = 0
    - All other paths → label = 1

    Parameters
    ----------
    data_dir      : Root folder of N-BaIoT data.
    benign_keyword: Substring in file/folder name that marks normal traffic.
    normal_only   : Keep only label == 0 rows.
    max_rows      : Cap total rows loaded.

    Returns
    -------
    pd.DataFrame with a 'label' column and an extra 'device' column.
    """
    data_dir = Path(data_dir) if data_dir else NBAIOT_DIR
    csv_files = sorted(glob.glob(str(data_dir / "**" / "*.csv"), recursive=True))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir!r}. "
            "Please place N-BaIoT CSVs in ml/data/raw/nbaiot/"
        )

    logger.info("N-BaIoT — found %d file(s) in %s", len(csv_files), data_dir)

    chunks = []
    for fpath in csv_files:
        try:
            df = pd.read_csv(fpath, low_memory=False, nrows=max_rows)

            # Derive label from path
            rel_path = fpath.replace("\\", "/").lower()
            df["label"] = 0 if benign_keyword in rel_path else 1

            # Derive device name from top-level subfolder
            rel = Path(fpath).relative_to(data_dir)
            df["device"] = rel.parts[0] if len(rel.parts) > 1 else "unknown"

            chunks.append(df)
            logger.info(
                "  Loaded: %s  rows=%d  label=%d",
                Path(fpath).name, len(df), df["label"].iloc[0],
            )
        except Exception as exc:
            logger.warning("  Skipped %s — %s", fpath, exc)

    if not chunks:
        raise RuntimeError("All N-BaIoT files failed to load.")

    data = pd.concat(chunks, ignore_index=True)
    logger.info("N-BaIoT — raw shape: %s", data.shape)

    if normal_only:
        before = len(data)
        data = data[data["label"] == 0].reset_index(drop=True)
        logger.info("normal_only=True: kept %d / %d rows", len(data), before)

    if max_rows and len(data) > max_rows:
        data = data.sample(n=max_rows, random_state=42).reset_index(drop=True)

    logger.info("N-BaIoT — final shape: %s | labels: %s",
                data.shape, data["label"].value_counts().to_dict())
    return data


# ══════════════════════════════════════════════
# Combined Loader
# ══════════════════════════════════════════════

def load_combined(
    ton_iot_dir: Optional[str | Path] = None,
    nbaiot_dir: Optional[str | Path] = None,
    normal_only: bool = False,
    max_rows_per_dataset: Optional[int] = None,
    dataset: str = "both",          # 'ton_iot' | 'nbaiot' | 'both'
) -> pd.DataFrame:
    """
    Load and concatenate TON_IoT and/or N-BaIoT into a single DataFrame.

    Common numeric columns are kept; dataset-specific ones are filled with NaN.
    A 'source' column ('ton_iot' / 'nbaiot') is added for traceability.

    Parameters
    ----------
    dataset : Which dataset(s) to load. One of 'ton_iot', 'nbaiot', 'both'.
    """
    frames = []

    if dataset in ("ton_iot", "both"):
        try:
            ton = load_ton_iot(
                data_dir=ton_iot_dir,
                normal_only=normal_only,
                max_rows=max_rows_per_dataset,
            )
            ton["source"] = "ton_iot"
            frames.append(ton)
        except FileNotFoundError as e:
            logger.warning("TON_IoT not available — %s", e)

    if dataset in ("nbaiot", "both"):
        try:
            nba = load_nbaiot(
                data_dir=nbaiot_dir,
                normal_only=normal_only,
                max_rows=max_rows_per_dataset,
            )
            nba["source"] = "nbaiot"
            frames.append(nba)
        except FileNotFoundError as e:
            logger.warning("N-BaIoT not available — %s", e)

    if not frames:
        raise RuntimeError(
            "No data loaded. Check that your dataset folders are populated."
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("Combined dataset shape: %s", combined.shape)
    logger.info("Label distribution:\n%s", combined["label"].value_counts())
    return combined


# ══════════════════════════════════════════════
# Quick sanity check (run this file directly)
# ══════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    logger.info("=== Loader sanity check ===")
    logger.info("TON_IoT dir : %s  (exists=%s)", TON_IOT_DIR, TON_IOT_DIR.exists())
    logger.info("N-BaIoT dir : %s  (exists=%s)", NBAIOT_DIR,  NBAIOT_DIR.exists())

    # Try loading whichever dataset is available
    try:
        df = load_combined(dataset="both", max_rows_per_dataset=5000)
        print(f"\nCombined shape: {df.shape}")
        print(df.dtypes.head(20))
        print(df["label"].value_counts())
    except RuntimeError as e:
        logger.error("No datasets found — place CSVs in ml/data/raw/ first. %s", e)
        sys.exit(1)
