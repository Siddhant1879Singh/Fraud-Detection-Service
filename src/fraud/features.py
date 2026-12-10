"""Feature engineering shared by training (vectorised) and serving (online).

The Kaggle Credit Card Fraud dataset has no card/customer id, so "velocity" and
"behaviour" features are computed over the global transaction stream, using ONLY
past transactions (no leakage). The online function below must stay in sync with
`build_features` -- tests/test_features.py checks this.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
ENGINEERED = [
    "amount_log",   # log(1 + amount)
    "hour",         # hour of day derived from Time (seconds)
    "gap_prev",     # seconds since previous transaction
    "vel_60",       # number of transactions in previous 60 s
    "vel_600",      # number of transactions in previous 600 s
    "amt_mean_100", # mean amount of previous 100 transactions
    "amt_std_100",  # std of amount of previous 100 transactions
    "amt_dev",      # (amount - mean) / (std + 1)   -> amount deviation
    "amt_ratio",    # amount / (mean + 1)
]
FEATURES = V_COLS + ENGINEERED
RAW_FEATURES = V_COLS + ["amount_log"]  # baseline feature set (no engineered history)

SHORT_WINDOW = 60
LONG_WINDOW = 600
HIST_N = 100


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised features for the whole dataset. Returns a time-sorted frame
    containing FEATURES + Class + Time."""
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    t = df["Time"].to_numpy(dtype=float)
    a = df["Amount"].to_numpy(dtype=float)
    n = len(df)
    idx = np.arange(n)

    out = df[V_COLS].copy()
    out["amount_log"] = np.log1p(a)
    out["hour"] = ((t // 3600) % 24).astype(int)
    out["gap_prev"] = pd.Series(t).diff().fillna(0).clip(0, 3600).to_numpy()
    out["vel_60"] = idx - np.searchsorted(t, t - SHORT_WINDOW, side="left")
    out["vel_600"] = idx - np.searchsorted(t, t - LONG_WINDOW, side="left")

    prev = pd.Series(a).shift(1)
    roll = prev.rolling(HIST_N, min_periods=1)
    mean = roll.mean().fillna(pd.Series(a)).to_numpy()
    std = roll.std().fillna(0.0).to_numpy()
    out["amt_mean_100"] = mean
    out["amt_std_100"] = std
    out["amt_dev"] = np.clip((a - mean) / (std + 1.0), -20, 20)
    out["amt_ratio"] = a / (mean + 1.0)

    out["Class"] = df["Class"].to_numpy()
    out["Time"] = t
    return out


def online_features(
    amount: float,
    time: float,
    count_60: int,
    count_600: int,
    prev_amounts: Sequence[float],
    prev_time: float | None,
) -> dict:
    """Compute the engineered features for ONE transaction at serving time.
    `prev_amounts` = amounts of the (up to) 100 most recent earlier transactions."""
    if len(prev_amounts) > 0:
        mean = float(np.mean(prev_amounts))
        std = float(np.std(prev_amounts, ddof=1)) if len(prev_amounts) > 1 else 0.0
    else:
        mean, std = float(amount), 0.0
    gap = 0.0 if prev_time is None else min(max(time - prev_time, 0.0), 3600.0)
    return {
        "amount_log": math.log1p(amount),
        "hour": int((time // 3600) % 24),
        "gap_prev": gap,
        "vel_60": int(count_60),
        "vel_600": int(count_600),
        "amt_mean_100": mean,
        "amt_std_100": std,
        "amt_dev": float(np.clip((amount - mean) / (std + 1.0), -20, 20)),
        "amt_ratio": amount / (mean + 1.0),
    }


def context_features(amount, time, vel_60, vel_600, gap_prev, amt_mean_100, amt_std_100) -> dict:
    """Engineered features from precomputed history values (used by the public demo)."""
    mean = float(amt_mean_100) if amt_mean_100 is not None else float(amount)
    std = float(amt_std_100)
    return {
        "amount_log": math.log1p(amount), "hour": int((time // 3600) % 24),
        "gap_prev": float(gap_prev), "vel_60": int(vel_60), "vel_600": int(vel_600),
        "amt_mean_100": mean, "amt_std_100": std,
        "amt_dev": float(np.clip((amount - mean) / (std + 1.0), -20, 20)),
        "amt_ratio": amount / (mean + 1.0),
    }
