"""Dataset loading and validation tests for IEEE-CIS."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraud.data import load_ieee_dataset


def test_load_and_left_join(ieee_csv_pair: tuple[Path, Path]) -> None:
    tx_path, id_path = ieee_csv_pair
    df = load_ieee_dataset(tx_path, id_path, require_target=True)
    assert len(df) == 120
    assert "DeviceType" in df.columns
    assert "isFraud" in df.columns
    # Transactions without identity records are preserved with NaN DeviceType
    assert df["DeviceType"].isna().any()
    assert df["TransactionDT"].is_monotonic_increasing


def test_normalizes_hyphenated_identity_columns(tmp_path: Path) -> None:
    tx_df = pd.DataFrame({
        "TransactionID": [1, 2],
        "TransactionDT": [100.0, 200.0],
        "TransactionAmt": [10.0, 20.0],
    })
    id_df = pd.DataFrame({
        "TransactionID": [1],
        "id-01": [-5.0],
        "id-31": ["chrome"],
    })
    tx_p = tmp_path / "test_transaction.csv"
    id_p = tmp_path / "test_identity.csv"
    tx_df.to_csv(tx_p, index=False)
    id_df.to_csv(id_p, index=False)

    df = load_ieee_dataset(tx_p, id_p, require_target=False)
    assert "id_01" in df.columns
    assert "id_31" in df.columns
    assert "id-01" not in df.columns


def test_duplicate_ids_handling(tmp_path: Path) -> None:
    tx_df = pd.DataFrame({
        "TransactionID": [1, 1, 2],
        "isFraud": [0, 0, 1],
        "TransactionDT": [100.0, 100.0, 200.0],
        "TransactionAmt": [10.0, 10.0, 20.0],
    })
    tx_p = tmp_path / "tx.csv"
    tx_df.to_csv(tx_p, index=False)

    deduped = load_ieee_dataset(tx_p, None, require_target=True, duplicate_policy="keep_first")
    assert len(deduped) == 2

    with pytest.raises(ValueError, match="duplicate TransactionID"):
        load_ieee_dataset(tx_p, None, require_target=True, duplicate_policy="raise")


def test_missing_required_columns_and_missing_file(tmp_path: Path) -> None:
    bad_p = tmp_path / "bad.csv"
    pd.DataFrame({"TransactionID": [1], "TransactionDT": [100.0]}).to_csv(bad_p, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_ieee_dataset(bad_p, None, require_target=False)

    with pytest.raises(FileNotFoundError):
        load_ieee_dataset(tmp_path / "does_not_exist.csv", None)
