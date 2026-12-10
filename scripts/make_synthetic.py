"""Create a SYNTHETIC creditcard-like CSV so you can smoke-test the pipeline
without Kaggle. Metrics from this file are meaningless -- use the real dataset."""
import numpy as np, pandas as pd, sys

n = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
out = sys.argv[2] if len(sys.argv) > 2 else "data/creditcard.csv"
rng = np.random.default_rng(0)
df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
df["Time"] = np.sort(rng.uniform(0, 172792, n)).round(0)
df["Amount"] = rng.lognormal(3.0, 1.2, n).round(2)
fraud = rng.random(n) < 0.01
df.loc[fraud, ["V1", "V3", "V4"]] += rng.normal(2.5, 1.0, (fraud.sum(), 3)) * [-1, -1, 1]
df.loc[fraud, "Amount"] *= 3
df["Class"] = fraud.astype(int)
df.to_csv(out, index=False)
print(f"wrote {out}: {n} rows, {fraud.sum()} frauds")
