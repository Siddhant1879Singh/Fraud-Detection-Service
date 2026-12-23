"""Benchmark the running IEEE-CIS Fraud Detection API (/score) with local latency metrics.

Note: Local benchmark measurements reflect your local machine/container and are not
production SLA claims.

Usage:
    python scripts/benchmark.py --n 200 --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data import load_ieee_dataset  # noqa: E402


def _row_to_payload(row: pd.Series) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for col, val in row.items():
        if col == "isFraud":
            continue
        if pd.isna(val):
            continue
        if isinstance(val, (np.integer, int)):
            payload[col] = int(val)
        elif isinstance(val, (np.floating, float)):
            payload[col] = float(val)
        else:
            payload[col] = str(val)
    return payload


def run_benchmark(
    *,
    transaction_csv: str,
    identity_csv: str | None,
    url: str,
    n: int,
    warmup: int,
    api_key: str,
    json_out: str | None,
) -> dict[str, Any]:
    id_path = identity_csv if identity_csv and Path(identity_csv).exists() else None
    df = load_ieee_dataset(transaction_csv, id_path, require_target=False)

    if len(df) < warmup + n:
        raise ValueError(f"Dataset has {len(df)} rows, fewer than warmup ({warmup}) + n ({n}).")

    # Use tail of dataset (holdout-like region when using train_transaction)
    start = max(warmup, int(len(df) * 0.85))
    if start + n > len(df):
        start = len(df) - n
    rows = df.iloc[start - warmup : start + n]

    headers = {"X-API-Key": api_key} if api_key else {}
    latencies_ms: list[float] = []
    success_count = 0
    failed_count = 0
    flagged_count = 0

    t_bench_start = time.perf_counter()
    with httpx.Client(base_url=url, headers=headers, timeout=15.0) as client:
        for i, (_, row) in enumerate(rows.iterrows()):
            payload = _row_to_payload(row)
            t0 = time.perf_counter()
            try:
                resp = client.post("/score", json=payload)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                resp.raise_for_status()
                if i >= warmup:
                    latencies_ms.append(dt_ms)
                    success_count += 1
                    flagged_count += int(bool(resp.json().get("flagged")))
            except Exception as exc:
                if i >= warmup:
                    failed_count += 1
                print(f"Request {i} failed: {exc}", file=sys.stderr)
    total_elapsed_s = max(time.perf_counter() - t_bench_start, 1e-6)

    summary: dict[str, Any] = {
        "environment": "local_benchmark",
        "target_url": url,
        "warmup_requests": warmup,
        "measured_requests": n,
        "successful_requests": success_count,
        "failed_requests": failed_count,
        "flagged_count": flagged_count,
        "requests_per_second": round(success_count / total_elapsed_s, 2),
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2) if latencies_ms else None,
            "p50": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else None,
            "p95": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
            "p99": round(float(np.percentile(latencies_ms, 99)), 2) if latencies_ms else None,
        },
    }

    print(json.dumps(summary, indent=2))
    if json_out:
        Path(json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark IEEE-CIS Fraud Detection API.")
    ap.add_argument("--transaction-csv", default="data/test_transaction.csv")
    ap.add_argument("--identity-csv", default="data/test_identity.csv")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    run_benchmark(
        transaction_csv=args.transaction_csv,
        identity_csv=args.identity_csv,
        url=args.url,
        n=args.n,
        warmup=args.warmup,
        api_key=args.api_key,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
