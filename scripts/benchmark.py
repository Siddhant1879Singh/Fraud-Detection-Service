"""Send transactions from the dataset's test region to the running API and
report latency percentiles.  python scripts/benchmark.py --n 500"""
import argparse, os, statistics, sys, time
import httpx, numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.features import V_COLS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/creditcard.csv")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--warmup", type=int, default=100, help="history rows sent first (not timed)")
ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
a = ap.parse_args()

df = pd.read_csv(a.data).sort_values("Time").reset_index(drop=True)
start = int(len(df) * 0.85)
rows = df.iloc[start - a.warmup : start + a.n]
headers = {"X-API-Key": a.api_key} if a.api_key else {}
lat, flagged, hits, frauds = [], 0, 0, 0
with httpx.Client(base_url=a.url, headers=headers, timeout=10) as c:
    for i, r in enumerate(rows.itertuples(index=False)):
        body = {"transaction_id": f"bench-{i}", "time": float(r.Time), "amount": float(r.Amount),
                "v": [float(getattr(r, col)) for col in V_COLS]}
        t0 = time.perf_counter()
        resp = c.post("/score", json=body)
        dt = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        if i >= a.warmup:
            lat.append(dt)
            j = resp.json()
            flagged += j["flagged"]; frauds += int(r.Class); hits += int(j["flagged"] and r.Class == 1)
print(f"requests={len(lat)}  flagged={flagged}  frauds_in_sample={frauds}  frauds_flagged={hits}")
print(f"latency ms  mean={statistics.mean(lat):.1f}  p50={np.percentile(lat,50):.1f}  "
      f"p95={np.percentile(lat,95):.1f}  p99={np.percentile(lat,99):.1f}")
