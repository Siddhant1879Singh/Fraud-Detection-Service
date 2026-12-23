"""IEEE-CIS feature engineering and preprocessing shared by training and serving.

Design principles:
1. Zero target leakage: no target statistics are used in features or encoders.
2. Zero future leakage: all behavioral/velocity features use strictly past transactions.
3. Train-serve consistency: `build_features` (vectorized) and `online_features` /
   `context_features` (single-row serving) produce identical engineered features.
4. Safe handling of missing values and unseen categorical values at inference time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

SCHEMA_VERSION = "ieee-cis-v1"

SHORT_WINDOW = 60
LONG_WINDOW = 600
CARD_WINDOW = 3600
HIST_N = 100
CARD_HIST_N = 20

# Categorical identifiers and string fields in IEEE-CIS
CATEGORICAL_COLS: tuple[str, ...] = (
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "DeviceType",
    "DeviceInfo",
    "id_12",
    "id_15",
    "id_16",
    "id_23",
    "id_27",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
)

# High-cardinality categoricals that benefit from training-split frequency encoding
FREQ_ENCODE_COLS: tuple[str, ...] = (
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
    "id_31",
)

FREQ_FEATURE_COLS: tuple[str, ...] = tuple(f"{c}_freq" for c in FREQ_ENCODE_COLS)

# Continuous / count / delta numeric columns in IEEE-CIS
CORE_NUMERIC_COLS: tuple[str, ...] = (
    "TransactionAmt",
    "dist1",
    "dist2",
    *(f"C{i}" for i in range(1, 15)),
    *(f"D{i}" for i in range(1, 16)),
    *(f"id_{i:02d}" for i in range(1, 12)),
    "id_13",
    "id_14",
    *(f"id_{i:02d}" for i in range(17, 23)),
    "id_24",
    "id_25",
    "id_26",
    "id_32",
)

V_COLS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 340))

# Row-level + behavioral engineered numeric features
ENGINEERED_COLS: tuple[str, ...] = (
    "amt_log",
    "amt_decimal",
    "tx_hour",
    "tx_dow",
    "has_identity",
    "email_domain_match",
    "amt_to_dist1",
    "gap_prev",
    "vel_60",
    "vel_600",
    "amt_mean_100",
    "amt_std_100",
    "amt_dev",
    "amt_ratio",
    "card1_vel_3600",
    "card1_amt_mean_20",
    "card1_amt_dev",
)

RAW_BASE_NUMERIC_COLS: tuple[str, ...] = CORE_NUMERIC_COLS + V_COLS


def normalize_categorical_value(val: Any) -> str:
    """Normalize a categorical value to a canonical string, handling NaN and float-encoded ints."""
    if val is None:
        return "__MISSING__"
    if isinstance(val, float):
        if math.isnan(val):
            return "__MISSING__"
        if val.is_integer():
            return str(int(val))
        return str(val)
    if isinstance(val, (np.floating,)):
        fval = float(val)
        if math.isnan(fval):
            return "__MISSING__"
        if fval.is_integer():
            return str(int(fval))
        return str(fval)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return "__MISSING__"
    # Handle "13926.0" strings cleanly
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return s[:-2]
    return s


def _normalize_categorical_series(s: pd.Series) -> pd.Series:
    if s.dtype.kind in ("i", "u"):
        return s.astype(str)
    if s.dtype.kind == "f":
        # Vectorized fast path for float-encoded integer IDs (e.g. card2, addr1)
        out = pd.Series("__MISSING__", index=s.index, dtype=object)
        valid = s.notna()
        if valid.any():
            vals = s.loc[valid]
            is_int = (vals % 1) == 0
            if is_int.all():
                out.loc[valid] = vals.astype(np.int64).astype(str)
            else:
                out.loc[valid] = [normalize_categorical_value(v) for v in vals]
        return out
    return s.map(normalize_categorical_value)


def _compute_row_engineered(df: pd.DataFrame) -> dict[str, np.ndarray]:
    t = df["TransactionDT"].to_numpy(dtype=np.float64)
    amt = np.clip(df["TransactionAmt"].to_numpy(dtype=np.float64), 0.0, None)
    amt = np.where(np.isnan(amt), 0.0, amt)

    has_id = np.zeros(len(df), dtype=np.float32)
    for col in ("DeviceType", "DeviceInfo", "id_01", "id_12"):
        if col in df.columns:
            has_id = np.maximum(has_id, df[col].notna().to_numpy(dtype=np.float32))

    if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
        p_mail = _normalize_categorical_series(df["P_emaildomain"])
        r_mail = _normalize_categorical_series(df["R_emaildomain"])
        email_match = ((p_mail != "__MISSING__") & (p_mail == r_mail)).to_numpy(dtype=np.float32)
    else:
        email_match = np.zeros(len(df), dtype=np.float32)

    if "dist1" in df.columns:
        dist1 = pd.to_numeric(df["dist1"], errors="coerce").to_numpy(dtype=np.float64)
        amt_to_dist1 = np.where(np.isnan(dist1), np.nan, amt / (np.maximum(dist1, 0.0) + 1.0))
    else:
        amt_to_dist1 = np.full(len(df), np.nan, dtype=np.float32)

    return {
        "amt_log": np.log1p(amt).astype(np.float32),
        "amt_decimal": (amt - np.floor(amt)).astype(np.float32),
        "tx_hour": ((t // 3600) % 24).astype(np.float32),
        "tx_dow": ((t // 86400) % 7).astype(np.float32),
        "has_identity": has_id,
        "email_domain_match": email_match,
        "amt_to_dist1": amt_to_dist1.astype(np.float32),
    }


def _compute_card1_past_features(
    card_series: pd.Series, t: np.ndarray, amt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly past-only velocity and amount stats per card1."""
    n = len(t)
    vel_3600 = np.zeros(n, dtype=np.float32)
    mean_20 = amt.astype(np.float32).copy()
    dev_20 = np.zeros(n, dtype=np.float32)

    valid_mask = card_series != "__MISSING__"
    if not valid_mask.any():
        return vel_3600, mean_20, dev_20

    # Group indices by card1 while preserving chronological order
    work = pd.DataFrame({"card": card_series[valid_mask], "t": t[valid_mask], "amt": amt[valid_mask]})
    for _, grp in work.groupby("card", sort=False):
        idxs = grp.index.to_numpy()
        gt = grp["t"].to_numpy(dtype=np.float64)
        ga = grp["amt"].to_numpy(dtype=np.float64)
        m = len(idxs)
        g_idx = np.arange(m)
        vel_3600[idxs] = (g_idx - np.searchsorted(gt, gt - CARD_WINDOW, side="left")).astype(np.float32)

        if m > 1:
            prev = pd.Series(ga).shift(1)
            roll = prev.rolling(CARD_HIST_N, min_periods=1)
            gm = roll.mean().fillna(pd.Series(ga)).to_numpy(dtype=np.float64)
            gs = roll.std().fillna(0.0).to_numpy(dtype=np.float64)
            mean_20[idxs] = gm.astype(np.float32)
            dev_20[idxs] = np.clip((ga - gm) / (gs + 1.0), -20.0, 20.0).astype(np.float32)

    return vel_3600, mean_20, dev_20


def build_features(
    df: pd.DataFrame,
    *,
    numeric_cols: Sequence[str] = RAW_BASE_NUMERIC_COLS,
    categorical_cols: Sequence[str] = CATEGORICAL_COLS,
    include_target: bool = True,
) -> pd.DataFrame:
    """Build vectorized IEEE-CIS features sorted chronologically by TransactionDT.

    Returns a DataFrame containing:
    - `numeric_cols` (missing columns filled with NaN, float32)
    - `categorical_cols` (normalized strings, missing filled with `"__MISSING__"`)
    - `ENGINEERED_COLS` (row-level + strictly past-only behavioral features)
    - `TransactionID`, `TransactionDT`, and `isFraud` (when `include_target=True` and present)
    """
    sort_cols = ["TransactionDT", "TransactionID"] if "TransactionID" in df.columns else ["TransactionDT"]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    t = df["TransactionDT"].to_numpy(dtype=np.float64)
    amt = np.clip(pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)
    n = len(df)
    idx = np.arange(n)

    cols_data: dict[str, Any] = {}

    for col in numeric_cols:
        if col in df.columns:
            cols_data[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
        else:
            cols_data[col] = np.full(n, np.nan, dtype=np.float32)

    for col in categorical_cols:
        if col in df.columns:
            cols_data[col] = _normalize_categorical_series(df[col]).to_numpy()
        else:
            cols_data[col] = np.full(n, "__MISSING__", dtype=object)

    cols_data.update(_compute_row_engineered(df))

    # Global past-only velocity & amount stats
    cols_data["gap_prev"] = pd.Series(t).diff().fillna(0.0).clip(0.0, 3600.0).to_numpy(dtype=np.float32)
    cols_data["vel_60"] = (idx - np.searchsorted(t, t - SHORT_WINDOW, side="left")).astype(np.float32)
    cols_data["vel_600"] = (idx - np.searchsorted(t, t - LONG_WINDOW, side="left")).astype(np.float32)

    prev = pd.Series(amt).shift(1)
    roll = prev.rolling(HIST_N, min_periods=1)
    mean_100 = roll.mean().fillna(pd.Series(amt)).to_numpy(dtype=np.float64)
    std_100 = roll.std().fillna(0.0).to_numpy(dtype=np.float64)
    cols_data["amt_mean_100"] = mean_100.astype(np.float32)
    cols_data["amt_std_100"] = std_100.astype(np.float32)
    cols_data["amt_dev"] = np.clip((amt - mean_100) / (std_100 + 1.0), -20.0, 20.0).astype(np.float32)
    cols_data["amt_ratio"] = (amt / (mean_100 + 1.0)).astype(np.float32)

    # Per-card1 past-only behavioral features
    card1_norm = pd.Series(cols_data["card1"], index=df.index)
    c_vel, c_mean, c_dev = _compute_card1_past_features(card1_norm, t, amt)
    cols_data["card1_vel_3600"] = c_vel
    cols_data["card1_amt_mean_20"] = c_mean
    cols_data["card1_amt_dev"] = c_dev

    if "TransactionID" in df.columns:
        cols_data["TransactionID"] = df["TransactionID"].to_numpy()
    cols_data["TransactionDT"] = t
    if include_target and "isFraud" in df.columns:
        cols_data["isFraud"] = df["isFraud"].to_numpy(dtype=np.int32)

    return pd.DataFrame(cols_data)


def online_features(
    amount: float,
    transaction_dt: float,
    count_60: int,
    count_600: int,
    prev_amounts: Sequence[float],
    prev_time: float | None,
    *,
    card1_count_3600: int = 0,
    card1_prev_amounts: Sequence[float] = (),
    dist1: float | None = None,
    has_identity: bool = False,
    email_domain_match: bool = False,
) -> dict[str, float]:
    """Compute engineered features for ONE transaction at serving time.

    Must remain mathematically identical to `build_features`.
    """
    amt = max(float(amount), 0.0)
    if len(prev_amounts) > 0:
        mean_100 = float(np.mean(prev_amounts))
        std_100 = float(np.std(prev_amounts, ddof=1)) if len(prev_amounts) > 1 else 0.0
    else:
        mean_100, std_100 = amt, 0.0

    if len(card1_prev_amounts) > 0:
        c_mean = float(np.mean(card1_prev_amounts))
        c_std = float(np.std(card1_prev_amounts, ddof=1)) if len(card1_prev_amounts) > 1 else 0.0
        c_dev = float(np.clip((amt - c_mean) / (c_std + 1.0), -20.0, 20.0))
    else:
        c_mean, c_dev = amt, 0.0

    gap = 0.0 if prev_time is None else min(max(float(transaction_dt) - float(prev_time), 0.0), 3600.0)
    amt_to_dist1 = float("nan") if dist1 is None or (isinstance(dist1, float) and math.isnan(dist1)) else amt / (max(float(dist1), 0.0) + 1.0)

    return {
        "amt_log": math.log1p(amt),
        "amt_decimal": amt - math.floor(amt),
        "tx_hour": float(int((transaction_dt // 3600) % 24)),
        "tx_dow": float(int((transaction_dt // 86400) % 7)),
        "has_identity": 1.0 if has_identity else 0.0,
        "email_domain_match": 1.0 if email_domain_match else 0.0,
        "amt_to_dist1": amt_to_dist1,
        "gap_prev": gap,
        "vel_60": float(int(count_60)),
        "vel_600": float(int(count_600)),
        "amt_mean_100": mean_100,
        "amt_std_100": std_100,
        "amt_dev": float(np.clip((amt - mean_100) / (std_100 + 1.0), -20.0, 20.0)),
        "amt_ratio": amt / (mean_100 + 1.0),
        "card1_vel_3600": float(int(card1_count_3600)),
        "card1_amt_mean_20": c_mean,
        "card1_amt_dev": c_dev,
    }


def context_features(
    amount: float,
    transaction_dt: float,
    *,
    vel_60: int = 0,
    vel_600: int = 0,
    gap_prev: float = 0.0,
    amt_mean_100: float | None = None,
    amt_std_100: float = 0.0,
    card1_vel_3600: int = 0,
    card1_amt_mean_20: float | None = None,
    card1_amt_dev: float = 0.0,
    dist1: float | None = None,
    has_identity: bool = False,
    email_domain_match: bool = False,
) -> dict[str, float]:
    """Engineered features from precomputed history values (used by the stateless demo endpoint)."""
    amt = max(float(amount), 0.0)
    mean_100 = float(amt_mean_100) if amt_mean_100 is not None else amt
    std_100 = float(amt_std_100)
    c_mean = float(card1_amt_mean_20) if card1_amt_mean_20 is not None else amt
    amt_to_dist1 = float("nan") if dist1 is None or (isinstance(dist1, float) and math.isnan(dist1)) else amt / (max(float(dist1), 0.0) + 1.0)

    return {
        "amt_log": math.log1p(amt),
        "amt_decimal": amt - math.floor(amt),
        "tx_hour": float(int((transaction_dt // 3600) % 24)),
        "tx_dow": float(int((transaction_dt // 86400) % 7)),
        "has_identity": 1.0 if has_identity else 0.0,
        "email_domain_match": 1.0 if email_domain_match else 0.0,
        "amt_to_dist1": amt_to_dist1,
        "gap_prev": float(gap_prev),
        "vel_60": float(int(vel_60)),
        "vel_600": float(int(vel_600)),
        "amt_mean_100": mean_100,
        "amt_std_100": std_100,
        "amt_dev": float(np.clip((amt - mean_100) / (std_100 + 1.0), -20.0, 20.0)),
        "amt_ratio": amt / (mean_100 + 1.0),
        "card1_vel_3600": float(int(card1_vel_3600)),
        "card1_amt_mean_20": c_mean,
        "card1_amt_dev": float(card1_amt_dev),
    }


def build_single_feature_row(
    payload: Mapping[str, Any],
    *,
    behavioral_feats: Mapping[str, float],
    numeric_cols: Sequence[str] = RAW_BASE_NUMERIC_COLS,
    categorical_cols: Sequence[str] = CATEGORICAL_COLS,
) -> pd.DataFrame:
    """Construct a 1-row feature DataFrame from an API transaction payload + behavioral features."""
    row: dict[str, Any] = {}
    for col in numeric_cols:
        val = payload.get(col)
        row[col] = np.nan if val is None else float(val)
    for col in categorical_cols:
        row[col] = normalize_categorical_value(payload.get(col))
    for col in ENGINEERED_COLS:
        row[col] = float(behavioral_feats[col])
    return pd.DataFrame([row])


@dataclass
class IEEEPreprocessor:
    """Fitted preprocessing pipeline for IEEE-CIS features (training -> serving).

    Fitted strictly on the training split:
    - Frequency maps for high-cardinality categoricals (`FREQ_ENCODE_COLS`)
    - OrdinalEncoder for `categorical_cols` (unknown -> -1, missing -> -2)
    - Median SimpleImputer for numeric + engineered + frequency features
    """

    numeric_cols: list[str] = field(default_factory=lambda: list(RAW_BASE_NUMERIC_COLS))
    categorical_cols: list[str] = field(default_factory=lambda: list(CATEGORICAL_COLS))
    engineered_cols: list[str] = field(default_factory=lambda: list(ENGINEERED_COLS))
    freq_cols: list[str] = field(default_factory=lambda: list(FREQ_ENCODE_COLS))
    schema_version: str = SCHEMA_VERSION

    freq_maps_: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    encoder_: OrdinalEncoder | None = field(default=None, init=False)
    imputer_: SimpleImputer | None = field(default=None, init=False)
    active_numeric_cols_: list[str] = field(default_factory=list, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)

    def fit(self, df: pd.DataFrame) -> "IEEEPreprocessor":
        """Fit frequency maps, categorical encoder, and numeric imputer on training data only."""
        # Keep only numeric columns that are not 100% NaN in the training split
        all_num = self.numeric_cols + self.engineered_cols
        self.active_numeric_cols_ = [c for c in all_num if c in df.columns and df[c].notna().any()]

        n = max(len(df), 1)
        self.freq_maps_ = {}
        for col in self.freq_cols:
            if col in df.columns:
                s = _normalize_categorical_series(df[col])
                counts = s.value_counts(dropna=False)
                self.freq_maps_[col] = {str(k): float(v / n) for k, v in counts.items() if k != "__MISSING__"}
            else:
                self.freq_maps_[col] = {}

        freq_df = self._compute_freq_frame(df)
        num_matrix = pd.concat(
            [df[self.active_numeric_cols_].astype(np.float32), freq_df],
            axis=1,
        )
        self.imputer_ = SimpleImputer(strategy="median")
        self.imputer_.fit(num_matrix)

        cat_df = self._prepare_cat_frame(df)
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
            dtype=np.float32,
        )
        self.encoder_.fit(cat_df)

        freq_names = [f"{c}_freq" for c in self.freq_cols]
        self.feature_names_ = self.active_numeric_cols_ + freq_names + self.categorical_cols
        return self

    def _compute_freq_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        data = {}
        for col in self.freq_cols:
            fmap = self.freq_maps_.get(col, {})
            if col in df.columns:
                s = _normalize_categorical_series(df[col])
                data[f"{col}_freq"] = s.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            else:
                data[f"{col}_freq"] = np.zeros(len(df), dtype=np.float32)
        return pd.DataFrame(data, index=df.index)

    def _prepare_cat_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        data = {}
        for col in self.categorical_cols:
            if col in df.columns:
                data[col] = _normalize_categorical_series(df[col]).to_numpy()
            else:
                data[col] = np.full(len(df), "__MISSING__", dtype=object)
        return pd.DataFrame(data, index=df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform feature DataFrame into model-ready float32 DataFrame with fixed column order."""
        if self.encoder_ is None or self.imputer_ is None:
            raise RuntimeError("IEEEPreprocessor must be fitted before calling transform().")

        num_parts = {}
        for col in self.active_numeric_cols_:
            if col in df.columns:
                num_parts[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
            else:
                num_parts[col] = np.full(len(df), np.nan, dtype=np.float32)
        num_df = pd.DataFrame(num_parts, index=df.index)
        freq_df = self._compute_freq_frame(df)

        num_imputed = self.imputer_.transform(pd.concat([num_df, freq_df], axis=1)).astype(np.float32)
        cat_encoded = self.encoder_.transform(self._prepare_cat_frame(df)).astype(np.float32)

        combined = np.hstack([num_imputed, cat_encoded])
        return pd.DataFrame(combined, columns=self.feature_names_, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
