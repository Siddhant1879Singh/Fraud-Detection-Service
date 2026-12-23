"""Train and evaluate IEEE-CIS fraud detection models with chronological splitting.

Usage:
    python -m fraud.train \
        --train-transaction data/train_transaction.csv \
        --train-identity data/train_identity.csv \
        --out artifacts
"""
from __future__ import annotations

import argparse
import gc
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.artifacts import save_artifacts
from fraud.data import load_ieee_dataset
from fraud.features import (
    RAW_BASE_NUMERIC_COLS,
    SCHEMA_VERSION,
    IEEEPreprocessor,
    build_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def evaluate_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
    review_rate: float = 0.05,
) -> dict[str, Any]:
    """Compute ranking, thresholded classification, and review-capacity metrics."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    k = max(1, int(np.ceil(n * review_rate)))
    top_idx = np.argsort(-scores)[:k]
    caught_at_k = int(y_true[top_idx].sum())
    total_pos = int(y_true.sum())

    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))

    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, scores)) if total_pos > 0 else 0.0

    pct_label = int(round(review_rate * 100))
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "review_rate": float(review_rate),
        "review_k": int(k),
        f"precision_at_top{pct_label}pct": float(caught_at_k / k),
        f"recall_at_top{pct_label}pct": float(caught_at_k / max(total_pos, 1)),
        "threshold_used": float(threshold),
    }


def make_xgb(
    pos_weight: float,
    *,
    n_estimators: int = 800,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    subsample: float = 0.8,
    colsample_bytree: float = 0.7,
    min_child_weight: float = 5.0,
    reg_lambda: float = 2.0,
    early_stopping_rounds: int | None = 50,
    seed: int = 42,
) -> xgb.XGBClassifier:
    """Create a memory-conscious XGBoost classifier for imbalanced tabular fraud data."""
    kwargs: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "min_child_weight": min_child_weight,
        "reg_lambda": reg_lambda,
        "scale_pos_weight": pos_weight,
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": seed,
    }
    if early_stopping_rounds is not None and early_stopping_rounds > 0:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    return xgb.XGBClassifier(**kwargs)


def train_pipeline(
    *,
    train_transaction: str | Path,
    train_identity: str | Path | None = None,
    out_dir: str | Path = "artifacts",
    review_rate: float = 0.05,
    experiment: str = "ieee-cis-fraud-detection",
    n_estimators: int = 800,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    early_stopping_rounds: int = 50,
    seed: int = 42,
    max_rows: int | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """End-to-end IEEE-CIS training pipeline. Returns saved metadata dictionary."""
    if not (0.0 < review_rate < 1.0):
        raise ValueError(f"review_rate must be in (0, 1), got {review_rate}")

    raw_df = load_ieee_dataset(
        train_transaction,
        train_identity,
        require_target=True,
        duplicate_policy="keep_first",
        downcast=True,
    )
    if max_rows is not None and max_rows > 0 and len(raw_df) > max_rows:
        log.info("Subsampling chronologically to first %d rows (--max-rows)", max_rows)
        raw_df = raw_df.iloc[:max_rows].copy()

    n_raw_rows = len(raw_df)
    n_raw_cols = len(raw_df.columns)
    dt_min = float(raw_df["TransactionDT"].min())
    dt_max = float(raw_df["TransactionDT"].max())

    log.info("Engineering IEEE-CIS features (chronological, past-only behavioral stats)...")
    feat_df = build_features(raw_df, include_target=True)
    del raw_df
    gc.collect()

    # Chronological split: oldest 70% train, next 15% validation, newest 15% holdout test
    n = len(feat_df)
    if n < 30:
        raise ValueError(f"Dataset too small ({n} rows) for 70/15/15 chronological split.")
    i_tr = int(n * 0.70)
    i_va = int(n * 0.85)
    tr_df = feat_df.iloc[:i_tr]
    va_df = feat_df.iloc[i_tr:i_va]
    te_df = feat_df.iloc[i_va:]

    y_tr = tr_df["isFraud"].to_numpy(dtype=int)
    y_va = va_df["isFraud"].to_numpy(dtype=int)
    y_te = te_df["isFraud"].to_numpy(dtype=int)

    for name, y_part in (("train", y_tr), ("val", y_va), ("test", y_te)):
        log.info("%-5s rows=%d frauds=%d (%.3f%%)", name, len(y_part), int(y_part.sum()), 100.0 * y_part.mean())

    # Fit preprocessor ONLY on training split (prevents validation/test leakage)
    preprocessor = IEEEPreprocessor()
    X_tr = preprocessor.fit_transform(tr_df)
    X_va = preprocessor.transform(va_df)
    X_te = preprocessor.transform(te_df)
    del feat_df, tr_df, va_df, te_df
    gc.collect()

    # ---- 1) Baseline: Logistic Regression on preprocessed features
    log.info("Training Logistic Regression baseline...")
    lr_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    )
    lr_model.fit(X_tr, y_tr)
    lr_val_scores = lr_model.predict_proba(X_va)[:, 1]
    lr_val_thr = float(np.quantile(lr_val_scores, 1.0 - review_rate))
    lr_val_metrics = evaluate_predictions(y_va, lr_val_scores, threshold=lr_val_thr, review_rate=review_rate)

    # ---- 2) Primary candidate: XGBoost with class-imbalance weighting & early stopping
    neg_count = int((y_tr == 0).sum())
    pos_count = max(int((y_tr == 1).sum()), 1)
    pos_weight = float(np.sqrt(neg_count / pos_count))
    log.info("Training XGBoost classifier (scale_pos_weight=%.2f)...", pos_weight)

    xgb_model = make_xgb(
        pos_weight,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        early_stopping_rounds=early_stopping_rounds if len(np.unique(y_va)) > 1 else None,
        seed=seed,
    )
    try:
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    except TypeError:
        # Fallback if installed xgboost rejects early_stopping_rounds in constructor
        xgb_model = make_xgb(
            pos_weight,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            early_stopping_rounds=None,
            seed=seed,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    xgb_val_scores = xgb_model.predict_proba(X_va)[:, 1]
    xgb_val_thr = float(np.quantile(xgb_val_scores, 1.0 - review_rate))
    xgb_val_metrics = evaluate_predictions(y_va, xgb_val_scores, threshold=xgb_val_thr, review_rate=review_rate)

    # Select final model strictly on VALIDATION PR-AUC (never on holdout test)
    if xgb_val_metrics["pr_auc"] >= lr_val_metrics["pr_auc"]:
        selected_name = "xgboost"
        selected_model = xgb_model
        selected_threshold = xgb_val_thr
    else:
        selected_name = "logreg"
        selected_model = lr_model
        selected_threshold = lr_val_thr

    log.info(
        "Validation PR-AUC: logreg=%.4f, xgboost=%.4f -> selected=%s (threshold=%.4f)",
        lr_val_metrics["pr_auc"],
        xgb_val_metrics["pr_auc"],
        selected_name,
        selected_threshold,
    )

    # Evaluate both models on untouched holdout test set using validation-derived thresholds
    lr_te_scores = lr_model.predict_proba(X_te)[:, 1]
    xgb_te_scores = xgb_model.predict_proba(X_te)[:, 1]
    lr_test_metrics = evaluate_predictions(y_te, lr_te_scores, threshold=lr_val_thr, review_rate=review_rate)
    xgb_test_metrics = evaluate_predictions(y_te, xgb_te_scores, threshold=xgb_val_thr, review_rate=review_rate)

    best_iter = getattr(xgb_model, "best_iteration", None)
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    training_config = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "early_stopping_rounds": early_stopping_rounds,
        "scale_pos_weight": round(pos_weight, 4),
        "seed": seed,
        "review_rate": review_rate,
        "n_raw_base_numeric_cols": len(RAW_BASE_NUMERIC_COLS),
    }

    metadata: dict[str, Any] = {
        "model_version": model_version,
        "schema_version": SCHEMA_VERSION,
        "dataset": "IEEE-CIS Fraud Detection",
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_type": selected_name,
        "features": preprocessor.feature_names_,
        "n_features": len(preprocessor.feature_names_),
        "review_rate": review_rate,
        "threshold": selected_threshold,
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "split_strategy": {
            "method": "chronological_70_15_15",
            "sort_key": "TransactionDT",
            "limitations": (
                "Chronological split prevents future leakage but may experience temporal "
                "concept drift between early and late TransactionDT periods."
            ),
        },
        "dataset_info": {
            "train_transaction_path": str(train_transaction),
            "train_identity_path": str(train_identity) if train_identity else None,
            "total_rows": n_raw_rows,
            "raw_columns": n_raw_cols,
            "transaction_dt_min": dt_min,
            "transaction_dt_max": dt_max,
        },
        "rows": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
        "fraud_rates": {
            "train": float(y_tr.mean()),
            "val": float(y_va.mean()),
            "test": float(y_te.mean()),
        },
        "training_config": training_config,
        "validation_metrics": {
            "logreg_baseline": lr_val_metrics,
            "xgb_classifier": xgb_val_metrics,
        },
        "holdout_metrics": {
            "logreg_baseline": lr_test_metrics,
            "xgb_classifier": xgb_test_metrics,
        },
    }

    save_artifacts(
        out_dir,
        model=selected_model,
        model_type=selected_name,
        preprocessor=preprocessor,
        metadata=metadata,
    )
    log.info("Saved %s artifacts to %s", selected_name, out_dir)

    if log_mlflow:
        _log_to_mlflow(
            experiment=experiment,
            metadata=metadata,
            out_dir=Path(out_dir),
        )

    return metadata


def _log_to_mlflow(*, experiment: str, metadata: dict[str, Any], out_dir: Path) -> None:
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"{metadata['selected_model_type']}-{metadata['model_version']}"):
            mlflow.log_params({
                "selected_model_type": metadata["selected_model_type"],
                "schema_version": metadata["schema_version"],
                "split": metadata["split_strategy"]["method"],
                "n_features": metadata["n_features"],
                "total_rows": metadata["dataset_info"]["total_rows"],
                **{f"cfg_{k}": v for k, v in metadata["training_config"].items()},
            })
            for split_key in ("validation_metrics", "holdout_metrics"):
                prefix = "val" if split_key == "validation_metrics" else "test"
                for model_name, m_dict in metadata[split_key].items():
                    flat: dict[str, float] = {}
                    for k, v in m_dict.items():
                        if isinstance(v, (int, float)):
                            flat[f"{prefix}.{model_name}.{k}"] = float(v)
                    mlflow.log_metrics(flat)
            mlflow.log_metric("alert_threshold", float(metadata["threshold"]))
            mlflow.log_artifacts(str(out_dir), artifact_path="model")
        log.info("Logged run to MLflow")
    except Exception as exc:
        log.warning("MLflow logging failed (%s). Model artifacts are still saved.", exc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train IEEE-CIS fraud detection models.")
    ap.add_argument("--train-transaction", default="data/train_transaction.csv")
    ap.add_argument("--train-identity", default="data/train_identity.csv")
    ap.add_argument("--no-identity", action="store_true", help="Train without joining identity CSV")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--review-rate", type=float, default=0.05)
    ap.add_argument("--experiment", default="ieee-cis-fraud-detection")
    ap.add_argument("--n-estimators", type=int, default=800)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--early-stopping-rounds", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=None, help="Optional chronological row cap for quick runs")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    train_pipeline(
        train_transaction=args.train_transaction,
        train_identity=None if args.no_identity else args.train_identity,
        out_dir=args.out,
        review_rate=args.review_rate,
        experiment=args.experiment,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        early_stopping_rounds=args.early_stopping_rounds,
        seed=args.seed,
        max_rows=args.max_rows,
        log_mlflow=not args.no_mlflow,
    )


if __name__ == "__main__":
    main()
