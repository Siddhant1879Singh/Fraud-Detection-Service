"""Feature engineering and preprocessing tests for IEEE-CIS."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.features import (
    ENGINEERED_COLS,
    IEEEPreprocessor,
    build_features,
    build_single_feature_row,
    online_features,
)
from conftest import make_ieee_frames


def test_online_matches_vectorised() -> None:
    tx_df, id_df = make_ieee_frames(n_rows=100, seed=7)
    merged = tx_df.merge(id_df, on="TransactionID", how="left")
    feats = build_features(merged, include_target=True)

    t = feats["TransactionDT"].to_numpy(dtype=float)
    a = feats["TransactionAmt"].to_numpy(dtype=float)
    c1 = feats["card1"].to_numpy()

    for i in [0, 1, 25, 99]:
        past_t, past_a, past_c1 = t[:i], a[:i], c1[:i]
        c60 = int((past_t >= t[i] - 60).sum())
        c600 = int((past_t >= t[i] - 600).sum())
        last_100 = list(past_a[-100:][::-1])
        prev_time = float(past_t[-1]) if i > 0 else None

        card_val = c1[i]
        if card_val != "__MISSING__":
            mask = past_c1 == card_val
            c1_vel = int((past_t[mask] >= t[i] - 3600).sum())
            c1_amts = list(past_a[mask][-20:][::-1])
        else:
            c1_vel, c1_amts = 0, []

        has_id = bool(feats.loc[i, "has_identity"] == 1.0)
        email_match = bool(feats.loc[i, "email_domain_match"] == 1.0)
        dist1 = float(feats.loc[i, "dist1"]) if not np.isnan(feats.loc[i, "dist1"]) else None

        got = online_features(
            a[i],
            t[i],
            c60,
            c600,
            last_100,
            prev_time,
            card1_count_3600=c1_vel,
            card1_prev_amounts=c1_amts,
            dist1=dist1,
            has_identity=has_id,
            email_domain_match=email_match,
        )
        for col in ENGINEERED_COLS:
            expected = float(feats.loc[i, col])
            if np.isnan(expected):
                assert np.isnan(got[col]), (i, col)
            else:
                assert np.isclose(got[col], expected, rtol=1e-5, atol=1e-5), (i, col, got[col], expected)


def test_preprocessor_handles_missing_and_unseen_categories() -> None:
    tx_df, id_df = make_ieee_frames(n_rows=80, seed=9)
    merged = tx_df.merge(id_df, on="TransactionID", how="left")
    feat_df = build_features(merged, include_target=True)

    prep = IEEEPreprocessor()
    X_train = prep.fit_transform(feat_df)

    # No target leakage
    assert "isFraud" not in prep.feature_names_
    assert "TransactionID" not in prep.feature_names_
    assert "TransactionDT" not in prep.feature_names_
    assert list(X_train.columns) == prep.feature_names_
    assert not X_train.isna().any().any()

    # Inference row with unseen categorical values and missing fields
    beh = online_features(50.0, 100000.0, 0, 0, [], None)
    single_raw = build_single_feature_row(
        {
            "TransactionAmt": 50.0,
            "ProductCD": "UNSEEN_PRODUCT",
            "card1": "999999",
            "P_emaildomain": "brandnewdomain.xyz",
            "DeviceType": None,
        },
        behavioral_feats=beh,
    )
    X_inf = prep.transform(single_raw)
    assert list(X_inf.columns) == prep.feature_names_
    assert not X_inf.isna().any().any()
