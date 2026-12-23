"""Build demo samples from the REAL IEEE-CIS dataset (held-out chronological period).

Run from the project root:
    python scripts/make_samples.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data import load_ieee_dataset  # noqa: E402
from fraud.features import CATEGORICAL_COLS, RAW_BASE_NUMERIC_COLS, build_features  # noqa: E402


def _clean_value(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v == "__MISSING__":
        return None
    if isinstance(v, (np.floating, float)):
        return round(float(v), 4)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return str(v)


def main() -> None:
    n_each = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    tx_path = sys.argv[2] if len(sys.argv) > 2 else "data/train_transaction.csv"
    id_path = sys.argv[3] if len(sys.argv) > 3 else "data/train_identity.csv"

    raw = load_ieee_dataset(tx_path, id_path if Path(id_path).exists() else None, require_target=True)
    feat = build_features(raw, include_target=True)
    holdout = feat.iloc[int(len(feat) * 0.85):]

    rng = np.random.default_rng(7)
    picks: list[int] = []
    for cls in (1, 0):
        pool = holdout[holdout["isFraud"] == cls]
        if not pool.empty:
            picks.extend(rng.choice(pool.index, size=min(n_each, len(pool)), replace=False).tolist())
    rng.shuffle(picks)

    samples = []
    for n, idx in enumerate(picks, 1):
        r = feat.loc[idx]
        payload = {
            "TransactionID": int(r["TransactionID"]),
            "TransactionDT": float(r["TransactionDT"]),
            "TransactionAmt": float(r["TransactionAmt"]),
        }
        for col in list(CATEGORICAL_COLS) + list(RAW_BASE_NUMERIC_COLS):
            if col in payload:
                continue
            val = _clean_value(r.get(col))
            if val is not None:
                payload[col] = val

        samples.append({
            "label": f"Transaction {n}",
            "actual": "fraud" if int(r["isFraud"]) == 1 else "legitimate",
            "payload": payload,
            "context": {
                k: round(float(r[k]), 4)
                for k in (
                    "vel_60",
                    "vel_600",
                    "gap_prev",
                    "amt_mean_100",
                    "amt_std_100",
                    "card1_vel_3600",
                    "card1_amt_mean_20",
                    "card1_amt_dev",
                )
            },
        })

    out = Path("src/fraud/static/samples.json")
    out.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    print(f"Wrote {out} with {len(samples)} IEEE-CIS samples")


if __name__ == "__main__":
    main()
