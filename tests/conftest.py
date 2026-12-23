"""Shared test fixtures for IEEE-CIS Fraud Detection tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_ieee_frames(n_rows: int = 120, seed: int = 123) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tx_ids = np.arange(100000, 100000 + n_rows)
    tx_dt = np.sort(rng.integers(86400, 86400 * 10, size=n_rows)).astype(float)
    y = np.zeros(n_rows, dtype=int)
    # Ensure fraud cases exist in train, val, and test chronological slices
    y[5::10] = 1

    amt = np.round(rng.lognormal(3.5, 0.8, size=n_rows), 2)
    amt[y == 1] *= 2.0

    tx_df = pd.DataFrame({
        "TransactionID": tx_ids,
        "isFraud": y,
        "TransactionDT": tx_dt,
        "TransactionAmt": amt,
        "ProductCD": rng.choice(["W", "H", "C", "S"], size=n_rows),
        "card1": rng.choice([1001, 2002, 3003, 4004], size=n_rows),
        "card2": rng.choice([111.0, 222.0, np.nan], size=n_rows),
        "card3": rng.choice([150.0, 185.0], size=n_rows),
        "card4": rng.choice(["visa", "mastercard", None], size=n_rows),
        "card5": rng.choice([226.0, 166.0, np.nan], size=n_rows),
        "card6": rng.choice(["debit", "credit", None], size=n_rows),
        "addr1": rng.choice([299.0, 315.0, np.nan], size=n_rows),
        "addr2": rng.choice([87.0, np.nan], size=n_rows),
        "dist1": rng.uniform(1.0, 100.0, size=n_rows).round(1),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n_rows),
        "R_emaildomain": rng.choice(["gmail.com", None], size=n_rows),
        "C1": rng.integers(1, 5, size=n_rows).astype(float),
        "D1": rng.integers(0, 100, size=n_rows).astype(float),
        "M1": rng.choice(["T", "F", None], size=n_rows),
        "V1": rng.normal(0, 1, size=n_rows).round(3),
        "V2": rng.normal(0, 1, size=n_rows).round(3),
    })

    # Partial identity table (~40% coverage)
    id_ids = tx_ids[::2][: int(n_rows * 0.4)]
    m = len(id_ids)
    id_df = pd.DataFrame({
        "TransactionID": id_ids,
        "id_01": rng.normal(-5, 10, size=m).round(1),
        "id_12": rng.choice(["Found", "NotFound"], size=m),
        "id_31": rng.choice(["chrome 67.0", "safari generic", None], size=m),
        "DeviceType": rng.choice(["desktop", "mobile", None], size=m),
        "DeviceInfo": rng.choice(["Windows", "iOS Device", None], size=m),
    })
    return tx_df, id_df


@pytest.fixture()
def ieee_csv_pair(tmp_path: Path) -> tuple[Path, Path]:
    tx_df, id_df = make_ieee_frames(n_rows=120, seed=123)
    tx_path = tmp_path / "train_transaction.csv"
    id_path = tmp_path / "train_identity.csv"
    tx_df.to_csv(tx_path, index=False)
    id_df.to_csv(id_path, index=False)
    return tx_path, id_path
