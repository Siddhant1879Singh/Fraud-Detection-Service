"""Dataset loading and validation pipeline for the IEEE-CIS Fraud Detection dataset.

Handles:
- Loading transaction and identity CSV files with memory-conscious dtypes
- Normalizing identity column names (`id-01`..`id-38` -> `id_01`..`id_38`)
- Left-joining transaction and identity data on `TransactionID`
- Validating required columns, target column (`isFraud`), and duplicate `TransactionID`s
- Supporting both training datasets (with `isFraud`) and unlabelled inference datasets
"""
from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

REQUIRED_TRANSACTION_COLS = ("TransactionID", "TransactionDT", "TransactionAmt")
TARGET_COL = "isFraud"
_ID_HYPHEN_RE = re.compile(r"^id-(\d{2})$")


def normalize_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize `id-01`..`id-38` (found in IEEE-CIS test_identity.csv) to `id_01`..`id_38`."""
    rename_map = {}
    for col in df.columns:
        m = _ID_HYPHEN_RE.match(col)
        if m:
            rename_map[col] = f"id_{m.group(1)}"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def downcast_numeric_dtypes(df: pd.DataFrame, exclude: tuple[str, ...] = ("TransactionID", TARGET_COL)) -> pd.DataFrame:
    """Downcast float64 -> float32 and int64 -> int32 where safe to reduce memory footprint."""
    exclude_set = set(exclude)
    for col in df.columns:
        if col in exclude_set:
            continue
        dtype = df[col].dtype
        if dtype == np.float64:
            df[col] = df[col].astype(np.float32)
        elif dtype == np.int64:
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
    return df


def _read_csv_checked(path: Path, kind: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{kind} CSV not found: {path}")
    if not path.is_file():
        raise ValueError(f"{kind} path is not a file: {path}")
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        raise ValueError(f"Failed to parse {kind} CSV at {path}: {exc}") from exc
    if df.empty:
        raise ValueError(f"{kind} CSV at {path} is empty.")
    return df


def _handle_duplicates(
    df: pd.DataFrame,
    name: str,
    policy: Literal["keep_first", "raise"],
) -> pd.DataFrame:
    dup_mask = df["TransactionID"].duplicated(keep="first")
    n_dups = int(dup_mask.sum())
    if n_dups > 0:
        if policy == "raise":
            raise ValueError(f"Found {n_dups} duplicate TransactionID(s) in {name}.")
        log.warning("Found %d duplicate TransactionID(s) in %s; keeping first occurrence.", n_dups, name)
        df = df.loc[~dup_mask].copy()
    return df


def validate_transaction_frame(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate required columns and target integrity."""
    missing = [c for c in REQUIRED_TRANSACTION_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Transaction data is missing required columns: {missing}")

    if df["TransactionID"].isna().any():
        raise ValueError("Transaction data contains null TransactionID values.")
    if df["TransactionDT"].isna().any():
        raise ValueError("Transaction data contains null TransactionDT values.")

    if require_target:
        if TARGET_COL not in df.columns:
            raise ValueError(f"Training data is missing target column '{TARGET_COL}'.")
        if df[TARGET_COL].isna().any():
            raise ValueError(f"Target column '{TARGET_COL}' contains null values.")
        unique_vals = set(pd.unique(df[TARGET_COL]))
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Target column '{TARGET_COL}' must be binary {{0, 1}}, got {sorted(unique_vals)}.")


def load_ieee_dataset(
    transaction_path: str | Path,
    identity_path: str | Path | None = None,
    *,
    require_target: bool = True,
    duplicate_policy: Literal["keep_first", "raise"] = "keep_first",
    downcast: bool = True,
) -> pd.DataFrame:
    """Load and left-join IEEE-CIS transaction and identity CSV files on `TransactionID`.

    Parameters
    ----------
    transaction_path:
        Path to `train_transaction.csv` or `test_transaction.csv`.
    identity_path:
        Optional path to `train_identity.csv` or `test_identity.csv`.
        If None, transaction data is returned without identity columns.
    require_target:
        If True, validates that `isFraud` is present and binary `{0, 1}`.
    duplicate_policy:
        How to handle duplicate `TransactionID` values (`"keep_first"` or `"raise"`).
    downcast:
        If True, downcasts float64/int64 columns to float32/int32 to save memory.
    """
    tx_path = Path(transaction_path)
    log.info("Loading transaction data from %s", tx_path)
    tx_df = _read_csv_checked(tx_path, "transaction")
    validate_transaction_frame(tx_df, require_target=require_target)
    tx_df = _handle_duplicates(tx_df, "transaction", duplicate_policy)
    if downcast:
        tx_df = downcast_numeric_dtypes(tx_df)

    if identity_path is not None:
        id_path = Path(identity_path)
        log.info("Loading identity data from %s", id_path)
        id_df = _read_csv_checked(id_path, "identity")
        if "TransactionID" not in id_df.columns:
            raise ValueError("Identity data is missing required column 'TransactionID'.")
        if id_df["TransactionID"].isna().any():
            raise ValueError("Identity data contains null TransactionID values.")
        id_df = normalize_identity_columns(id_df)
        id_df = _handle_duplicates(id_df, "identity", duplicate_policy)
        if downcast:
            id_df = downcast_numeric_dtypes(id_df)

        # Avoid accidental overlapping non-key columns
        overlap = [c for c in id_df.columns if c in tx_df.columns and c != "TransactionID"]
        if overlap:
            log.warning("Dropping overlapping columns from identity before merge: %s", overlap)
            id_df = id_df.drop(columns=overlap)

        merged = tx_df.merge(id_df, on="TransactionID", how="left")
        del tx_df, id_df
        gc.collect()
    else:
        merged = tx_df

    # Sort chronologically by TransactionDT (stable sort) for deterministic downstream processing
    merged = merged.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)
    log.info("Loaded %d merged rows and %d columns", len(merged), len(merged.columns))
    return merged
