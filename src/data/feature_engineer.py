"""
feature_engineer.py
===================
Recommends, derives, and selects the best 10–12 features for IoT network
traffic anomaly detection from TON_IoT and N-BaIoT datasets.

Strategy
--------
1. Define a hand-picked candidate list based on domain knowledge
2. Derive new statistical features (rates, ratios, log-transforms)
3. Automatically rank using three methods:
     a. Mutual Information (captures non-linear importance)
     b. Variance Threshold  (removes near-constant features)
     c. Pearson Correlation  (drops redundant/collinear features)
4. Return the final top-K feature DataFrame + a saved feature list

Why these features?
-------------------
Research on IoT anomaly detection (UNSW-NB15, TON_IoT, N-BaIoT papers)
consistently shows that *flow-level statistical features* — packet rates,
byte ratios, inter-arrival time stats — generalise well across attack types
without requiring deep-packet inspection (important for privacy).

Usage
-----
    from src.data.feature_engineer import FeatureEngineer

    fe = FeatureEngineer(dataset="ton_iot")
    df_feat = fe.fit_transform(df_raw)
    fe.save("ml/scalers/")               # saves feature list JSON

Author: Auto-generated for Final Year Project
"""

import json
import logging
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    VarianceThreshold,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Domain-knowledge feature definitions per dataset
# ──────────────────────────────────────────────────────────────────────────────

# TON_IoT Network dataset column names (Zeek/Bro-style)
# Reference: https://research.unsw.edu.au/projects/toniot-datasets
TON_IOT_CANDIDATE_COLS = [
    "duration",          # 1. Connection duration  — short = scan, long = exfil
    "proto",             # 2. Protocol (tcp/udp/icmp) — encoded as int
    "src_bytes",         # 3. Bytes sent by source  — volume anomaly
    "dst_bytes",         # 4. Bytes received at dest — asymmetry indicator
    "src_pkts",          # 5. Packets from source
    "dst_pkts",          # 6. Packets to destination
    "src_ip_bytes",      # 7. IP-level bytes (includes headers)
    "missed_bytes",      # 8. Bytes missed/dropped   — congestion or flood
    "conn_state",        # 9. Connection state (S0, S1, RSTO …) — encoded
    "service",           # 10. Application-layer service (http, dns, -) — encoded
    "src_port",          # 11. Source port (random high port = bot behaviour)
    "dst_port",          # 12. Destination port (targeting critical services)
]

# N-BaIoT statistical feature prefixes (5-second & 3-second windows)
# Each prefix resolves to: weight, mean, std, radius, magnitude, cov, pcc
# Reference: Meidan et al. 2018  (DOI 10.1109/MNET.2018.1700347)
NBAIOT_CANDIDATE_PREFIXES = [
    "MI_dir_L5_",        # 1–7.  Last-5s  statistics on same (src-IP, dest-IP) pairs
    "MI_dir_L3_",        # 8–14. Last-3s  statistics
    "H_L5_",             # 15–21.Last-5s  host-level statistics
    "HH_L5_",            # 22–28.Host-to-Host last-5s
    "HpHp_L5_",          # 29–35.Host-port to Host-port
]

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Unified final feature set (used when columns may overlap or
#              when working with the combined TON_IoT + N-BaIoT DataFrame)
# ──────────────────────────────────────────────────────────────────────────────

# These 12 features are the recommended final set for the GRU Autoencoder
# and Isolation Forest.  All are derivable from both datasets (some via
# the derived-feature step below).
FINAL_FEATURE_SET = [
    "duration",              # F1  — connection lifetime
    "src_bytes",             # F2  — upload volume
    "dst_bytes",             # F3  — download volume
    "src_pkts",              # F4  — packet count (source side)
    "dst_pkts",              # F5  — packet count (dest side)
    "bytes_per_second",      # F6  — DERIVED: throughput rate
    "pkts_per_second",       # F7  — DERIVED: packet rate
    "byte_ratio",            # F8  — DERIVED: src_bytes / (dst_bytes + 1) — asymmetry
    "log_src_bytes",         # F9  — DERIVED: log1p(src_bytes) — compress skew
    "log_dst_bytes",         # F10 — DERIVED: log1p(dst_bytes)
    "proto_enc",             # F11 — DERIVED: protocol as integer
    "conn_state_enc",        # F12 — DERIVED: connection state as integer
]


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3 — FeatureEngineer class
# ──────────────────────────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Derives and selects the best features for IoT anomaly detection.

    Parameters
    ----------
    dataset      : 'ton_iot' | 'nbaiot' | 'combined'
                   Determines which column mappings to use.
    top_k        : Number of features to keep after automated selection.
    label_col    : Name of the binary label column (used for MI scoring).
    use_auto_sel : If True, run MI + variance filtering on top of hand-picked
                   features.  Set False to use the fixed FINAL_FEATURE_SET.
    """

    def __init__(
        self,
        dataset: Literal["ton_iot", "nbaiot", "combined"] = "ton_iot",
        top_k: int = 12,
        label_col: str = "label",
        use_auto_sel: bool = True,
    ):
        self.dataset      = dataset
        self.top_k        = top_k
        self.label_col    = label_col
        self.use_auto_sel = use_auto_sel

        self.selected_features: list[str] = []
        self.mi_scores: dict[str, float]  = {}
        self._fitted = False

    # ══════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════

    def fit_transform(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Full pipeline: derive → select → return engineered DataFrame.

        The label column is preserved but NOT used as a feature.
        It IS used for supervised Mutual Information scoring (labels act
        as a guide to pick discriminative features; actual training of
        the anomaly models remains unsupervised).

        Returns
        -------
        pd.DataFrame with selected feature columns + 'label' column.
        """
        logger.info("=== FeatureEngineer.fit_transform [dataset=%s] ===", self.dataset)

        # Step 1: Extract labels (keep aside)
        y = df[self.label_col].values if self.label_col in df.columns else None

        # Step 2: Derive new features
        df = self._derive_features(df)

        # Step 3: Select features
        df_feat = self._select_features(df, y)

        # Step 4: Reattach label
        if y is not None:
            df_feat[self.label_col] = y

        self._fitted = True
        logger.info(
            "Final features (%d): %s",
            len(self.selected_features),
            self.selected_features,
        )
        return df_feat

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the same feature derivation + column selection to new data.
        Must call fit_transform() first.
        """
        if not self._fitted:
            raise RuntimeError("Call fit_transform() before transform().")

        df = self._derive_features(df)

        # Align to the stored feature list
        missing = [c for c in self.selected_features if c not in df.columns]
        if missing:
            logger.warning("Missing features at inference (filling 0): %s", missing)
        return df.reindex(columns=self.selected_features, fill_value=0.0)

    def save(self, save_dir: str | Path = "ml/scalers") -> None:
        """Save selected feature list so inference can reconstruct exact columns."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / "feature_columns.json"
        with open(path, "w") as f:
            json.dump(self.selected_features, f, indent=2)
        logger.info("Feature list saved → %s", path)

    @classmethod
    def load(cls, save_dir: str | Path = "ml/scalers") -> "FeatureEngineer":
        """Reconstruct a fitted FeatureEngineer from the saved feature list."""
        save_dir = Path(save_dir)
        fe = cls(use_auto_sel=False)
        with open(save_dir / "feature_columns.json") as f:
            fe.selected_features = json.load(f)
        fe._fitted = True
        logger.info(
            "FeatureEngineer loaded — %d features from %s",
            len(fe.selected_features), save_dir,
        )
        return fe

    def print_feature_report(self) -> None:
        """Pretty-print a feature importance report to the console."""
        print("\n" + "=" * 58)
        print(f"  Feature Engineering Report  [dataset={self.dataset}]")
        print("=" * 58)
        print(f"  Total selected : {len(self.selected_features)}")
        print("-" * 58)
        print(f"  {'#':<4} {'Feature':<28} {'MI Score':>10}")
        print("-" * 58)
        for i, feat in enumerate(self.selected_features, 1):
            score = self.mi_scores.get(feat, float("nan"))
            print(f"  {i:<4} {feat:<28} {score:>10.4f}")
        print("=" * 58 + "\n")

    # ══════════════════════════════════════════════════════════════
    # Private: Feature derivation
    # ══════════════════════════════════════════════════════════════

    def _derive_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features from raw columns.

        All derivations are safe: missing source columns produce 0-filled
        derived columns rather than raising errors (important for N-BaIoT
        which has different raw column names than TON_IoT).
        """
        df = df.copy()

        # ── F6: bytes_per_second ───────────────────────────────────
        # Throughput rate — DDoS floods and data exfiltration both
        # show extreme values here.
        if "src_bytes" in df.columns and "duration" in df.columns:
            dur = df["duration"].clip(lower=1e-6)          # avoid /0
            df["bytes_per_second"] = (
                df.get("src_bytes", 0) + df.get("dst_bytes", 0)
            ) / dur
        else:
            df["bytes_per_second"] = 0.0

        # ── F7: pkts_per_second ────────────────────────────────────
        # Packet rate — port scans generate many tiny packets fast.
        if "src_pkts" in df.columns and "duration" in df.columns:
            dur = df["duration"].clip(lower=1e-6)
            df["pkts_per_second"] = (
                df.get("src_pkts", 0) + df.get("dst_pkts", 0)
            ) / dur
        else:
            df["pkts_per_second"] = 0.0

        # ── F8: byte_ratio ─────────────────────────────────────────
        # Asymmetry between upload and download.
        # C&C (command & control) traffic is highly asymmetric:
        # small commands IN → large data OUT (or vice-versa).
        if "src_bytes" in df.columns:
            df["byte_ratio"] = df["src_bytes"] / (
                df.get("dst_bytes", pd.Series(0, index=df.index)) + 1.0
            )
        else:
            df["byte_ratio"] = 1.0

        # ── F9, F10: log-transforms ────────────────────────────────
        # Network byte counts are log-normally distributed.
        # log1p compresses the dynamic range, helping gradient-based
        # optimisers (GRU Autoencoder) train stably.
        for col, new_col in [("src_bytes", "log_src_bytes"),
                              ("dst_bytes", "log_dst_bytes"),
                              ("src_pkts", "log_src_pkts"),
                              ("dst_pkts", "log_dst_pkts")]:
            if col in df.columns:
                df[new_col] = np.log1p(df[col].clip(lower=0))
            else:
                df[new_col] = 0.0

        # ── F11: proto_enc ─────────────────────────────────────────
        # Map protocol string → integer.
        # Most IoT attack tools prefer UDP (flooding) or ICMP (ping floods).
        PROTO_MAP = {"tcp": 0, "udp": 1, "icmp": 2, "arp": 3, "other": 4}
        if "proto" in df.columns:
            df["proto_enc"] = (
                df["proto"]
                .astype(str).str.lower().str.strip()
                .map(lambda x: PROTO_MAP.get(x, 4))
                .astype(int)
            )
        else:
            df["proto_enc"] = 4   # unknown

        # ── F12: conn_state_enc ────────────────────────────────────
        # Zeek/Bro connection state carries rich attack semantics:
        #   S0 = SYN only (scan), REJ = rejected (scan/brute-force),
        #   RSTO = RST by originator, SF = normal close
        CONN_STATE_MAP = {
            "s0": 0, "s1": 1, "sf": 2, "rej": 3, "rsto": 4,
            "rstr": 5, "rstos0": 6, "rstrh": 7, "sh": 8,
            "shr": 9, "oth": 10,
        }
        if "conn_state" in df.columns:
            df["conn_state_enc"] = (
                df["conn_state"]
                .astype(str).str.lower().str.strip()
                .map(lambda x: CONN_STATE_MAP.get(x, 10))
                .astype(int)
            )
        elif "state" in df.columns:            # alternate column name
            df["conn_state_enc"] = (
                df["state"]
                .astype(str).str.lower().str.strip()
                .map(lambda x: CONN_STATE_MAP.get(x, 10))
                .astype(int)
            )
        else:
            df["conn_state_enc"] = 10

        # ── N-BaIoT: flatten prefix groups ─────────────────────────
        # N-BaIoT files already have numeric features — just ensure
        # the right prefix columns are included in candidate list.
        if self.dataset in ("nbaiot", "combined"):
            df = self._add_nbaiot_aggregate_features(df)

        return df

    def _add_nbaiot_aggregate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        For N-BaIoT data, build summary statistics across the per-time-window
        feature groups, reducing hundreds of raw N-BaIoT columns down to
        a manageable set that aligns with TON_IoT features.

        Specifically we compute cross-window aggregates:
          - mean_weight : average traffic weight across all windows
          - mean_magnitude : average vector magnitude
          - std_mean   : variability of per-window means
        """
        # Collect all numeric columns matching N-BaIoT prefixes
        nba_cols = [
            c for c in df.columns
            if any(c.startswith(pfx) for pfx in NBAIOT_CANDIDATE_PREFIXES)
        ]
        if not nba_cols:
            return df  # not an N-BaIoT frame — skip

        weight_cols    = [c for c in nba_cols if "weight"    in c]
        mean_cols      = [c for c in nba_cols if "_mean"     in c]
        std_cols       = [c for c in nba_cols if "_std"      in c]
        magnitude_cols = [c for c in nba_cols if "magnitude" in c]

        if weight_cols:
            df["src_bytes"]   = df[weight_cols].mean(axis=1)   # proxy for volume
        if mean_cols:
            df["bytes_per_second"] = df[mean_cols].mean(axis=1)
        if std_cols:
            df["pkts_per_second"]  = df[std_cols].mean(axis=1)
        if magnitude_cols:
            df["byte_ratio"] = df[magnitude_cols].mean(axis=1)

        # Create plausible duration / packet count proxies
        if "src_bytes" in df.columns and "bytes_per_second" in df.columns:
            bps = df["bytes_per_second"].replace(0, np.nan)
            df["duration"] = (df["src_bytes"] / bps).fillna(0.0)
        if "src_pkts" not in df.columns:
            df["src_pkts"] = df.get("src_bytes", 0) / 100.0   # rough proxy
        if "dst_pkts" not in df.columns:
            df["dst_pkts"] = 0.0
        if "dst_bytes" not in df.columns:
            df["dst_bytes"] = 0.0

        return df

    # ══════════════════════════════════════════════════════════════
    # Private: Feature selection
    # ══════════════════════════════════════════════════════════════

    def _select_features(
        self, df: pd.DataFrame, y: Optional[np.ndarray]
    ) -> pd.DataFrame:
        """
        Select top-K features using a three-stage filter:

        Stage 1 — Candidate pool: columns present in the DataFrame that
                   overlap with FINAL_FEATURE_SET ∪ dataset-specific list.
        Stage 2 — Variance threshold: drop near-constant columns.
        Stage 3 — Mutual Information ranking (if labels available) or
                   variance ranking (unsupervised fallback).
        """
        # ── Stage 1: Build candidate pool ─────────────────────────
        if self.dataset == "ton_iot":
            extra_candidates = TON_IOT_CANDIDATE_COLS
        elif self.dataset == "nbaiot":
            extra_candidates = [
                c for pfx in NBAIOT_CANDIDATE_PREFIXES for c in df.columns
                if c.startswith(pfx)
            ][:40]           # cap to avoid explosion
        else:
            extra_candidates = TON_IOT_CANDIDATE_COLS

        # Candidates = hand-picked set + dataset-specific cols (if present)
        all_candidates = list(
            dict.fromkeys(FINAL_FEATURE_SET + extra_candidates)  # preserve order, dedup
        )
        # Drop label and meta columns
        exclude = {"label", "source", "device", "type"}
        candidates = [
            c for c in all_candidates
            if c in df.columns and c not in exclude
        ]
        logger.info("Candidate pool: %d features", len(candidates))

        if not candidates:
            logger.warning("No matching candidates found — using all numeric columns.")
            candidates = df.select_dtypes(include=[np.number]).columns.tolist()

        df_cand = df[candidates].copy()

        if not self.use_auto_sel:
            # Return fixed set without automated filtering
            self.selected_features = candidates[: self.top_k]
            return df_cand[self.selected_features]

        # ── Stage 2: Variance threshold ────────────────────────────
        vt = VarianceThreshold(threshold=0.01)
        try:
            vt.fit(df_cand.fillna(0))
            survived_mask = vt.get_support()
            candidates_vt = [c for c, ok in zip(candidates, survived_mask) if ok]
            logger.info(
                "After variance threshold: %d / %d features remain",
                len(candidates_vt), len(candidates),
            )
        except Exception:
            candidates_vt = candidates   # fallback

        df_cand = df[candidates_vt].copy()

        # ── Stage 3: Mutual Information ranking ────────────────────
        # ── Use only numeric columns for MI / variance ranking ────
        # (raw string cols like 'proto'/'conn_state' are already encoded
        #  into 'proto_enc'/'conn_state_enc' by _derive_features)
        df_numeric = df_cand.select_dtypes(include=[np.number])
        num_candidates = df_numeric.columns.tolist()

        if y is not None and len(np.unique(y)) > 1:
            mi_scores = self._compute_mi(df_numeric, y)
            ranked    = sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)
            logger.info("Top-5 MI scores: %s", ranked[:5])
            self.mi_scores = dict(ranked)
            selected = [feat for feat, _ in ranked[: self.top_k]]
        else:
            # Unsupervised fallback: rank by variance
            logger.info("No labels — using variance-based ranking.")
            variances = df_numeric.var().sort_values(ascending=False)
            selected  = variances.index.tolist()[: self.top_k]
            self.mi_scores = {c: float(variances.get(c, 0)) for c in selected}

        # ── Drop correlated features from the selected list ────────
        selected = self._drop_correlated(df_cand[selected])

        # Ensure we have exactly top_k (pad from remaining if needed)
        if len(selected) < self.top_k:
            remaining = [c for c in candidates_vt if c not in selected]
            selected  = selected + remaining[: self.top_k - len(selected)]

        self.selected_features = selected[: self.top_k]
        return df_cand.reindex(columns=self.selected_features, fill_value=0.0)

    def _compute_mi(
        self, df: pd.DataFrame, y: np.ndarray
    ) -> dict[str, float]:
        """
        Compute Mutual Information between each feature and the label.
        MI captures non-linear dependencies — better than Pearson for
        skewed network traffic data.
        """
        X = df.fillna(0).replace([np.inf, -np.inf], 0).values
        # Clip y to valid integer labels
        y_int = y.astype(int)
        try:
            scores = mutual_info_classif(
                X, y_int, discrete_features=False, random_state=42
            )
            return dict(zip(df.columns, scores))
        except Exception as exc:
            logger.warning("MI computation failed: %s — using zeros.", exc)
            return {c: 0.0 for c in df.columns}

    def _drop_correlated(
        self,
        df: pd.DataFrame,
        threshold: float = 0.92,
    ) -> list[str]:
        """
        Remove features that are highly correlated with a higher-ranked feature.
        Keeps the first-seen (higher MI) of each correlated pair.

        Threshold = 0.92 → keeps features unless correlation is very tight.
        This prevents the GRU Autoencoder from learning redundant patterns.
        """
        corr_matrix = df.corr(numeric_only=True).abs()
        upper  = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
        )
        to_drop = {
            col for col in upper.columns
            if any(upper[col] > threshold)
        }
        kept = [c for c in df.columns if c not in to_drop]
        if to_drop:
            logger.info("Dropped %d highly correlated features: %s", len(to_drop), to_drop)
        return kept


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Standalone utility: explain the feature set
# ──────────────────────────────────────────────────────────────────────────────

def print_feature_rationale() -> None:
    """Print a human-readable explanation of why each feature was chosen."""
    rationale = {
        "duration":        "Short = scan/DoS flood; long = exfiltration/C&C session",
        "src_bytes":       "Volume of data sent — floods have very high values",
        "dst_bytes":       "Volume received — asymmetry reveals C&C or data theft",
        "src_pkts":        "Packet count from source — high = DoS, scan",
        "dst_pkts":        "Packet count at destination — completes flow picture",
        "bytes_per_second":"Throughput rate — DDoS and exfil both are extreme",
        "pkts_per_second": "Packet rate — port scans generate many tiny packets",
        "byte_ratio":      "src/dst asymmetry — C&C: small cmd in, large data out",
        "log_src_bytes":   "Log-transform compresses byte-count skew for GRU stability",
        "log_dst_bytes":   "Log-transform on destination bytes (same reason)",
        "proto_enc":       "IoT attacks prefer UDP/ICMP (flooding); TCP = brute force",
        "conn_state_enc":  "S0=scan, REJ=blocked brute-force, SF=normal — very discriminative",
    }
    print("\n" + "=" * 68)
    print("  Recommended Feature Set — IoT Anomaly Detection")
    print("=" * 68)
    print(f"  {'#':<4} {'Feature':<22} {'Rationale'}")
    print("-" * 68)
    for i, (feat, reason) in enumerate(rationale.items(), 1):
        print(f"  {i:<4} {feat:<22} {reason}")
    print("=" * 68 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    print_feature_rationale()

    # ── Simulate a TON_IoT-style DataFrame ──────────────────────
    rng = np.random.default_rng(42)
    n   = 3000
    labels = rng.integers(0, 2, n)

    # Normal traffic: short duration, moderate bytes
    # Attack traffic: extreme bytes, short duration, S0 state
    duration   = np.where(labels == 0, rng.exponential(30, n),  rng.exponential(0.5, n))
    src_bytes  = np.where(labels == 0, rng.integers(100,  5000, n), rng.integers(100000, 1000000, n)).astype(float)
    dst_bytes  = np.where(labels == 0, rng.integers(200, 10000, n), rng.integers(0, 100, n)).astype(float)
    src_pkts   = np.where(labels == 0, rng.integers(2,  50, n),    rng.integers(500, 5000, n)).astype(float)
    dst_pkts   = np.where(labels == 0, rng.integers(2,  50, n),    rng.integers(0, 5, n)).astype(float)
    proto      = rng.choice(["tcp", "udp", "icmp"], n,
                             p=[0.6, 0.35, 0.05] if labels.mean() < 0.5 else [0.3, 0.6, 0.1])
    conn_state = np.where(labels == 0,
                          rng.choice(["SF", "S1"],  n),
                          rng.choice(["S0", "REJ"], n))

    df_sim = pd.DataFrame({
        "duration":   duration,
        "src_bytes":  src_bytes,
        "dst_bytes":  dst_bytes,
        "src_pkts":   src_pkts,
        "dst_pkts":   dst_pkts,
        "proto":      proto,
        "conn_state": conn_state,
        "label":      labels,
    })
    # Inject some NaN and inf to stress-test
    df_sim.loc[rng.integers(0, n, 30), "src_bytes"] = np.nan
    df_sim.loc[rng.integers(0, n, 10), "duration"]  = np.inf

    print(f"Input shape: {df_sim.shape}")

    fe = FeatureEngineer(dataset="ton_iot", top_k=12, use_auto_sel=True)
    df_out = fe.fit_transform(df_sim)

    print(f"Output shape: {df_out.shape}")
    print(f"Selected features: {fe.selected_features}")
    fe.print_feature_report()

    fe.save("ml/scalers")
    fe2 = FeatureEngineer.load("ml/scalers")
    df_inf = fe2.transform(df_sim.head(5))
    print(f"Inference transform shape: {df_inf.shape}")
    print("✅ FeatureEngineer self-test passed.")
