"""Train fraud models with a time-based split and log everything to MLflow.

Usage:
    python -m fraud.train --data data/creditcard.csv --out artifacts
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.features import FEATURES, RAW_FEATURES, build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def evaluate(y: np.ndarray, scores: np.ndarray, review_rate: float) -> dict:
    """PR-AUC, ROC-AUC and recall/precision when only the top `review_rate`
    share of transactions (highest scores) can be reviewed."""
    k = max(1, int(np.ceil(len(scores) * review_rate)))
    top = np.argsort(-scores)[:k]
    caught = y[top].sum()
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        f"recall_at_top{int(review_rate * 100)}pct": float(caught / max(y.sum(), 1)),
        f"precision_at_top{int(review_rate * 100)}pct": float(caught / k),
    }


def make_xgb(pos_weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=1.0,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--review-rate", type=float, default=0.05)
    ap.add_argument("--experiment", default="fraud-detection")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading %s", args.data)
    raw = pd.read_csv(args.data)
    df = build_features(raw)  # time-sorted

    # ---- time-based split: oldest 70% train, next 15% validation, newest 15% test
    n = len(df)
    i_tr, i_va = int(n * 0.70), int(n * 0.85)
    tr, va, te = df.iloc[:i_tr], df.iloc[i_tr:i_va], df.iloc[i_va:]
    for name, part in [("train", tr), ("val", va), ("test", te)]:
        log.info("%-5s rows=%d frauds=%d (%.3f%%)", name, len(part), part.Class.sum(), 100 * part.Class.mean())

    y_tr, y_va, y_te = tr.Class.to_numpy(), va.Class.to_numpy(), te.Class.to_numpy()
    rr = args.review_rate
    results: dict[str, dict] = {}

    # ---- 1) baseline: logistic regression on raw features
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(tr[RAW_FEATURES], y_tr)
    results["logreg_baseline"] = evaluate(y_te, lr.predict_proba(te[RAW_FEATURES])[:, 1], rr)

    # ---- 2) ablation: XGBoost on raw features only
    pos_weight = float(np.sqrt((y_tr == 0).sum() / max(y_tr.sum(), 1)))
    xgb_raw = make_xgb(pos_weight)
    xgb_raw.fit(tr[RAW_FEATURES], y_tr, eval_set=[(va[RAW_FEATURES], y_va)], verbose=False)
    results["xgb_raw_features"] = evaluate(y_te, xgb_raw.predict_proba(te[RAW_FEATURES])[:, 1], rr)

    # ---- 3) final: XGBoost with engineered velocity / deviation / behaviour features
    model = make_xgb(pos_weight)
    model.fit(tr[FEATURES], y_tr, eval_set=[(va[FEATURES], y_va)], verbose=False)
    val_scores = model.predict_proba(va[FEATURES])[:, 1]
    results["xgb_engineered"] = evaluate(y_te, model.predict_proba(te[FEATURES])[:, 1], rr)

    # Alert threshold: score that flags the top `rr` share of VALIDATION transactions
    threshold = float(np.quantile(val_scores, 1 - rr))

    for k, v in results.items():
        log.info("%-18s %s", k, {m: round(x, 4) for m, x in v.items()})

    # ---- save artifacts used by the API
    model.save_model(out_dir / "model.json")
    meta = {
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "features": FEATURES,
        "review_rate": rr,
        "threshold": threshold,
        "best_iteration": int(model.best_iteration),
        "scale_pos_weight": pos_weight,
        "test_metrics": results,
        "rows": {"train": len(tr), "val": len(va), "test": len(te)},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    log.info("Saved model + metadata to %s", out_dir)

    # ---- MLflow tracking (server via MLFLOW_TRACKING_URI, else local ./mlruns)
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name=f"xgb-{meta['model_version']}"):
            mlflow.log_params({
                "split": "time-based 70/15/15", "review_rate": rr,
                "scale_pos_weight": round(pos_weight, 2),
                "best_iteration": meta["best_iteration"], "n_features": len(FEATURES),
            })
            for name, m in results.items():
                mlflow.log_metrics({f"{name}.{k}": v for k, v in m.items()})
            mlflow.log_metric("alert_threshold", threshold)
            mlflow.log_artifacts(str(out_dir), artifact_path="model")
        log.info("Logged run to MLflow")
    except Exception as exc:  # training result is already saved; don't lose it
        log.warning("MLflow logging failed (%s). Model artifacts are still saved.", exc)


if __name__ == "__main__":
    main()
