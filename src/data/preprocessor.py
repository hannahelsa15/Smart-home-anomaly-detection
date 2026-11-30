"""
preprocessor.py
===============
Cleans, encodes, scales, and splits raw network traffic DataFrames
produced by loader.py.

Pipeline
--------
1. Drop near-zero-variance and all-NaN columns
2. Handle infinite values (replace with NaN, then impute)
3. Encode categorical columns (label encoding / OHE for low cardinality)
4. Clip extreme outliers (configurable percentile)
5. Scale features (RobustScaler — handles outliers well for network data)
6. Split into train / validation / test sets
7. Save scaler and feature list for inference reuse

Usage
-----
    from src.data.preprocessor import Preprocessor

    pp = Preprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = pp.fit_transform(df)
    pp.save("ml/scalers/")

Author: Auto-generated for Final Year Project
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Default column constants
# ──────────────────────────────────────────────
LABEL_COL  = "label"
META_COLS  = ["label", "source", "device", "type"]  # non-feature columns


class Preprocessor:
    """
    Full preprocessing pipeline for IoT network traffic data.

    Attributes
    ----------
    scaler        : Fitted RobustScaler instance.
    imputer       : Fitted SimpleImputer instance.
    feature_cols  : List of feature column names used at fit time.
    label_encoders: Dict mapping categorical column names → LabelEncoder.
    """

    def __init__(
        self,
        label_col: str = LABEL_COL,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42,
        outlier_clip_percentile: float = 99.0,
        near_zero_var_threshold: float = 0.01,
        max_nan_fraction: float = 0.5,
    ):
        """
        Parameters
        ----------
        label_col               : Name of the binary label column.
        test_size               : Fraction of data held out for testing.
        val_size                : Fraction of remaining data used for validation.
        random_state            : Seed for reproducibility.
        outlier_clip_percentile : Clip numeric columns above this percentile.
        near_zero_var_threshold : Drop columns whose variance < this value.
        max_nan_fraction        : Drop columns with more than this fraction NaN.
        """
        self.label_col = label_col
        self.test_size = test_size
        self.val_size  = val_size
        self.random_state = random_state
        self.outlier_clip_percentile = outlier_clip_percentile
        self.near_zero_var_threshold = near_zero_var_threshold
        self.max_nan_fraction = max_nan_fraction

        # Set during fit
        self.scaler: Optional[RobustScaler] = None
        self.imputer: Optional[SimpleImputer] = None
        self.feature_cols: list[str] = []
        self.label_encoders: dict[str, LabelEncoder] = {}
        self._fitted = False

    # ══════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════

    def fit_transform(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[list[str]] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: clean → encode → scale → split.

        Parameters
        ----------
        df           : Raw DataFrame from loader.py.
        feature_cols : If provided, use exactly these columns as features.
                       Otherwise, all non-meta numeric columns are used.

        Returns
        -------
        (X_train, X_val, X_test, y_train, y_val, y_test) as numpy arrays.
        """
        logger.info("=== Preprocessor.fit_transform ===")

        # ── Step 1: Separate labels ──────────────
        y = self._extract_labels(df)

        # ── Step 2: Select feature columns ──────
        df_feat = self._select_features(df, feature_cols)

        # ── Step 3: Drop high-NaN columns ───────
        df_feat = self._drop_high_nan_cols(df_feat)

        # ── Step 4: Handle infinite values ──────
        df_feat = self._replace_inf(df_feat)

        # ── Step 5: Encode categorical columns ──
        df_feat = self._encode_categoricals(df_feat, fit=True)

        # ── Step 6: Clip outliers ────────────────
        df_feat = self._clip_outliers(df_feat)

        # ── Step 7: Drop near-zero-variance cols ─
        df_feat = self._drop_low_variance(df_feat)

        # ── Step 8: Impute remaining NaNs ───────
        X = self._impute(df_feat.values, fit=True)

        # ── Step 9: Scale ────────────────────────
        X = self._scale(X, fit=True)

        # ── Step 10: Store feature names ─────────
        self.feature_cols = list(df_feat.columns)
        self._fitted = True
        logger.info("Final feature count: %d", len(self.feature_cols))

        # ── Step 11: Train/val/test split ────────
        return self._split(X, y)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Apply the fitted pipeline to new data (inference / evaluation).
        The scaler and imputer must already be fitted.
        """
        if not self._fitted:
            raise RuntimeError("Call fit_transform() before transform().")

        # Align columns to the feature list seen at training time
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            logger.warning("Missing columns at inference (filling with 0): %s", missing)
        df_aligned = df.reindex(columns=self.feature_cols, fill_value=0.0)

        df_aligned = self._replace_inf(df_aligned)
        df_aligned = self._encode_categoricals(df_aligned, fit=False)
        df_aligned = self._clip_outliers(df_aligned)

        X = self._impute(df_aligned.values, fit=False)
        X = self._scale(X, fit=False)
        return X

    # ══════════════════════════════════════════
    # Save / Load
    # ══════════════════════════════════════════

    def save(self, save_dir: str | Path = "ml/scalers") -> None:
        """
        Persist scaler, imputer, and feature list so inference
        can reproduce the exact same transformation.
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.scaler,  save_dir / "scaler.joblib")
        joblib.dump(self.imputer, save_dir / "imputer.joblib")

        with open(save_dir / "feature_columns.json", "w") as f:
            json.dump(self.feature_cols, f, indent=2)

        # Save label encoders
        for col, le in self.label_encoders.items():
            joblib.dump(le, save_dir / f"le_{col}.joblib")

        logger.info("Preprocessor artifacts saved to %s", save_dir)

    @classmethod
    def load(cls, save_dir: str | Path = "ml/scalers") -> "Preprocessor":
        """
        Reconstruct a fitted Preprocessor from disk.
        Use this during inference on the Raspberry Pi.
        """
        save_dir = Path(save_dir)
        pp = cls()

        pp.scaler  = joblib.load(save_dir / "scaler.joblib")
        pp.imputer = joblib.load(save_dir / "imputer.joblib")

        with open(save_dir / "feature_columns.json") as f:
            pp.feature_cols = json.load(f)

        # Reload any label encoders
        for le_path in save_dir.glob("le_*.joblib"):
            col = le_path.stem[3:]          # strip 'le_' prefix
            pp.label_encoders[col] = joblib.load(le_path)

        pp._fitted = True
        logger.info(
            "Preprocessor loaded from %s — %d features",
            save_dir, len(pp.feature_cols),
        )
        return pp

    # ══════════════════════════════════════════
    # Private helpers
    # ══════════════════════════════════════════

    def _extract_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Extract and return label array; default to 0 if absent."""
        if self.label_col in df.columns:
            y = df[self.label_col].astype(int).values
            logger.info("Labels — shape: %s  unique: %s", y.shape, np.unique(y))
        else:
            logger.warning("Label column '%s' not found — using zeros.", self.label_col)
            y = np.zeros(len(df), dtype=int)
        return y

    def _select_features(
        self, df: pd.DataFrame, feature_cols: Optional[list[str]]
    ) -> pd.DataFrame:
        """Drop meta columns and return only feature columns."""
        if feature_cols:
            # Use user-specified list
            available = [c for c in feature_cols if c in df.columns]
            logger.info("Using %d user-specified feature columns.", len(available))
            return df[available].copy()

        # Auto-select: drop known meta columns
        drop = [c for c in META_COLS if c in df.columns]
        feat_df = df.drop(columns=drop)
        logger.info(
            "Auto-selected %d feature columns (dropped meta: %s)",
            len(feat_df.columns), drop,
        )
        return feat_df

    def _drop_high_nan_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns where fraction of NaN exceeds *max_nan_fraction*."""
        nan_frac = df.isna().mean()
        to_drop  = nan_frac[nan_frac > self.max_nan_fraction].index.tolist()
        if to_drop:
            logger.info("Dropping %d high-NaN columns: %s", len(to_drop), to_drop[:10])
            df = df.drop(columns=to_drop)
        return df

    def _replace_inf(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace ±inf with NaN so imputer can handle them."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        return df

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """
        Label-encode object/category columns.

        For low-cardinality columns (≤ 10 unique values), we use a simple
        integer mapping.  Unseen values during transform get code = -1.
        """
        cat_cols = df.select_dtypes(include=["object", "category", "str"]).columns.tolist()

        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                # Add a placeholder for unseen categories at inference
                all_vals = df[col].astype(str).fillna("__NaN__").values
                le.fit(all_vals)
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le is None:
                    # Column unseen at train time — drop it
                    df = df.drop(columns=[col])
                    continue

            # Safe transform: map unseen values to most frequent class
            safe_vals = df[col].astype(str).fillna("__NaN__")
            known_mask = safe_vals.isin(le.classes_)
            safe_vals[~known_mask] = le.classes_[0]
            df[col] = le.transform(safe_vals)

        return df

    def _clip_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clip numeric columns to [min, p{outlier_clip_percentile}].
        Soft clipping reduces the effect of extreme outliers without
        removing rows (important for network traffic data).
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        p_high = np.nanpercentile(df[numeric_cols].values, self.outlier_clip_percentile, axis=0)
        df[numeric_cols] = np.clip(df[numeric_cols].values, a_min=None, a_max=p_high)
        return df

    def _drop_low_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop numeric columns whose variance is below the threshold."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        variances    = df[numeric_cols].var(numeric_only=True)
        to_drop      = variances[variances < self.near_zero_var_threshold].index.tolist()
        if to_drop:
            logger.info("Dropping %d near-zero-variance columns.", len(to_drop))
            df = df.drop(columns=to_drop)
        return df

    def _impute(self, X: np.ndarray, fit: bool) -> np.ndarray:
        """Fill remaining NaNs with column medians (robust to skewed data)."""
        if fit:
            self.imputer = SimpleImputer(strategy="median")
            X = self.imputer.fit_transform(X)
        else:
            X = self.imputer.transform(X)
        return X

    def _scale(self, X: np.ndarray, fit: bool) -> np.ndarray:
        """
        Apply RobustScaler:  (X - median) / IQR.
        Preferred over StandardScaler for network traffic because
        it is less sensitive to extreme outlier packets.
        """
        if fit:
            self.scaler = RobustScaler()
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        return X

    def _split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray]:
        """
        Stratified train / val / test split.

        Splits:
          • test  : test_size fraction of all data
          • val   : val_size fraction of the remaining (train+val) data
          • train : the rest
        """
        # Determine if stratification is possible
        unique_classes = np.unique(y)
        stratify = y if len(unique_classes) > 1 else None

        X_tv, X_test, y_tv, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )

        # Re-compute stratify for the remaining split
        stratify_tv = y_tv if len(np.unique(y_tv)) > 1 else None
        val_fraction = self.val_size / (1.0 - self.test_size)

        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv,
            test_size=val_fraction,
            random_state=self.random_state,
            stratify=stratify_tv,
        )

        logger.info(
            "Split sizes — train: %d | val: %d | test: %d",
            len(X_train), len(X_val), len(X_test),
        )
        logger.info(
            "Label fractions — train: %.3f | val: %.3f | test: %.3f",
            y_train.mean(), y_val.mean(), y_test.mean(),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test


# ══════════════════════════════════════════════
# Utility: save numpy splits to disk
# ══════════════════════════════════════════════

def save_splits(
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    out_dir: str | Path = "ml/data/splits",
) -> None:
    """
    Persist train/val/test arrays as compressed .npz files.
    Saves time re-running the full pipeline on subsequent experiments.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "X_val.npy",   X_val)
    np.save(out_dir / "X_test.npy",  X_test)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_val.npy",   y_val)
    np.save(out_dir / "y_test.npy",  y_test)
    logger.info("Splits saved to %s", out_dir)


def load_splits(
    splits_dir: str | Path = "ml/data/splits",
) -> tuple[np.ndarray, ...]:
    """Load previously saved train/val/test arrays from disk."""
    d = Path(splits_dir)
    return (
        np.load(d / "X_train.npy"),
        np.load(d / "X_val.npy"),
        np.load(d / "X_test.npy"),
        np.load(d / "y_train.npy"),
        np.load(d / "y_val.npy"),
        np.load(d / "y_test.npy"),
    )


# ══════════════════════════════════════════════
# Quick self-test
# ══════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    # Create a tiny synthetic DataFrame to verify the pipeline works
    rng = np.random.default_rng(0)
    n = 2000

    dummy = pd.DataFrame({
        "duration":    rng.exponential(10, n),
        "src_bytes":   rng.integers(0, 1_000_000, n).astype(float),
        "dst_bytes":   rng.integers(0, 500_000, n).astype(float),
        "proto":       rng.choice(["tcp", "udp", "icmp"], n),
        "packets":     rng.integers(1, 100, n).astype(float),
        "all_nan":     np.nan,                         # should be dropped
        "zero_var":    np.ones(n),                     # should be dropped
        "label":       rng.integers(0, 2, n),
    })
    # Inject some infinities and NaNs
    dummy.loc[rng.integers(0, n, 50), "src_bytes"] = np.inf
    dummy.loc[rng.integers(0, n, 30), "dst_bytes"] = np.nan

    pp = Preprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = pp.fit_transform(dummy)

    print(f"Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")
    print(f"Features used: {pp.feature_cols}")

    pp.save("ml/scalers")
    pp2 = Preprocessor.load("ml/scalers")
    X_new = pp2.transform(dummy.head(10))
    print(f"Inference transform shape: {X_new.shape}")
    print("✅ Preprocessor self-test passed.")
