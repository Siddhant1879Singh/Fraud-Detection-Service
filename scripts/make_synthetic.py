"""Generate small SYNTHETIC IEEE-CIS-shaped CSVs for smoke tests only.

WARNING: Metrics computed on synthetic data are meaningless for real fraud detection.
Use the real IEEE-CIS Fraud Detection dataset for training and evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_ieee(out_dir: str | Path, n_rows: int = 500, seed: int = 42) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tx_ids = np.arange(2987000, 2987000 + n_rows)
    tx_dt = np.sort(rng.integers(86400, 86400 * 30, size=n_rows)).astype(np.float64)
    is_fraud = (rng.random(n_rows) < 0.05).astype(int)
    amt = np.round(rng.lognormal(3.8, 1.0, size=n_rows), 2)
    amt[is_fraud == 1] *= 2.5

    tx_df = pd.DataFrame({
        "TransactionID": tx_ids,
        "isFraud": is_fraud,
        "TransactionDT": tx_dt,
        "TransactionAmt": np.round(amt, 2),
        "ProductCD": rng.choice(["W", "H", "C", "S", "R"], size=n_rows),
        "card1": rng.integers(1000, 18000, size=n_rows),
        "card2": rng.choice([111.0, 222.0, 321.0, np.nan], size=n_rows),
        "card3": rng.choice([150.0, 185.0, np.nan], size=n_rows),
        "card4": rng.choice(["visa", "mastercard", "discover", None], size=n_rows),
        "card5": rng.choice([166.0, 226.0, 224.0, np.nan], size=n_rows),
        "card6": rng.choice(["debit", "credit", None], size=n_rows),
        "addr1": rng.choice([299.0, 315.0, 441.0, np.nan], size=n_rows),
        "addr2": rng.choice([87.0, 60.0, np.nan], size=n_rows),
        "dist1": rng.exponential(50.0, size=n_rows).round(1),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com", None], size=n_rows),
        "R_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n_rows),
        "C1": rng.integers(0, 10, size=n_rows).astype(float),
        "C2": rng.integers(0, 10, size=n_rows).astype(float),
        "D1": rng.integers(0, 365, size=n_rows).astype(float),
        "M1": rng.choice(["T", "F", None], size=n_rows),
        "V1": rng.normal(0, 1, size=n_rows).round(3),
        "V2": rng.normal(0, 1, size=n_rows).round(3),
    })

    # ~35% of transactions have matching identity records
    id_mask = rng.random(n_rows) < 0.35
    id_tx_ids = tx_ids[id_mask]
    m = len(id_tx_ids)
    id_df = pd.DataFrame({
        "TransactionID": id_tx_ids,
        "id_01": rng.normal(-10, 15, size=m).round(1),
        "id_02": rng.uniform(10000, 300000, size=m).round(1),
        "id_12": rng.choice(["Found", "NotFound"], size=m),
        "id_15": rng.choice(["New", "Found", "Unknown"], size=m),
        "id_31": rng.choice(["chrome 67.0", "safari generic", "mobile safari", None], size=m),
        "DeviceType": rng.choice(["desktop", "mobile", None], size=m),
        "DeviceInfo": rng.choice(["Windows", "iOS Device", "MacOS", None], size=m),
    })

    tx_path = out / "train_transaction.csv"
    id_path = out / "train_identity.csv"
    tx_df.to_csv(tx_path, index=False)
    id_df.to_csv(id_path, index=False)
    return tx_path, id_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Create synthetic IEEE-CIS CSVs for smoke tests.")
    ap.add_argument("--out-dir", default="data/synthetic")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    tx_p, id_p = generate_synthetic_ieee(args.out_dir, n_rows=args.n)
    print(f"Wrote synthetic smoke-test CSVs: {tx_p}, {id_p}")


if __name__ == "__main__":
    main()
