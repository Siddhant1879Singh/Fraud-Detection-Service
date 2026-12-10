"""Build demo samples from the REAL dataset (random picks from the held-out test period).
Run from the project folder:  python scripts/make_samples.py"""
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.features import V_COLS, build_features  # noqa: E402

N_EACH = int(sys.argv[1]) if len(sys.argv) > 1 else 4
df = build_features(pd.read_csv("data/creditcard.csv"))
test = df.iloc[int(len(df) * 0.85):]
rng = np.random.default_rng(7)
picks = []
for cls in (1, 0):
    pool = test[test.Class == cls]
    picks += list(rng.choice(pool.index, size=min(N_EACH, len(pool)), replace=False))
rng.shuffle(picks)

samples = []
for n, i in enumerate(picks, 1):
    r = df.loc[i]
    samples.append({
        "label": f"Transaction {n}", "actual": "fraud" if r.Class == 1 else "legitimate",
        "time": float(r.Time), "amount": round(float(np.expm1(r.amount_log)), 2),
        "v": [round(float(r[c]), 6) for c in V_COLS],
        "context": {k: round(float(r[k]), 4) for k in
                    ("vel_60", "vel_600", "gap_prev", "amt_mean_100", "amt_std_100")},
    })
out = "src/fraud/static/samples.json"
json.dump(samples, open(out, "w"))
print(f"wrote {out} with {len(samples)} samples")
