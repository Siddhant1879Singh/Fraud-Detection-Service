"""Training-time and serving-time features must match (no train/serve skew)."""
import numpy as np, pandas as pd
from fraud.features import FEATURES, V_COLS, build_features, online_features


def test_online_matches_vectorised():
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=V_COLS)
    df["Time"] = np.sort(rng.integers(0, 3000, n)).astype(float)
    df["Amount"] = rng.lognormal(3, 1, n).round(2)
    df["Class"] = 0
    feats = build_features(df)

    t, a = feats["Time"].to_numpy(), df.sort_values("Time", kind="mergesort")["Amount"].to_numpy()
    for i in [0, 1, 50, 399]:
        past_t, past_a = t[:i], a[:i]
        c60 = int((past_t >= t[i] - 60).sum()); c600 = int((past_t >= t[i] - 600).sum())
        last = list(past_a[-100:][::-1])
        prev_time = float(past_t[-1]) if i else None
        got = online_features(a[i], t[i], c60, c600, last, prev_time)
        for k, v in got.items():
            assert np.isclose(v, feats.loc[i, k], rtol=1e-6, atol=1e-6), (i, k, v, feats.loc[i, k])
    assert all(f in feats.columns for f in FEATURES)
