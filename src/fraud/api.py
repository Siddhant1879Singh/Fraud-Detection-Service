"""FastAPI service: real-time IEEE-CIS fraud scoring with SHAP explanations + public demo."""
from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import shap
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from fraud.artifacts import ModelBundle, load_artifacts
from fraud.db import Store
from fraud.features import (
    build_single_feature_row,
    context_features,
    normalize_categorical_value,
    online_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fraud-api")

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
STATIC_DIR = Path(__file__).parent / "static"
API_KEY = os.getenv("API_KEY", "")
DEMO_LIMIT_PER_MIN = 30

state: dict[str, Any] = {"bundle": None, "explainer": None, "store": None}
_hits: dict[str, deque] = defaultdict(deque)
_ID_HYPHEN_RE = re.compile(r"^id-(\d{2})$")

_READABLE_FEATURE_NAMES: dict[str, str] = {
    "amt_log": "TransactionAmt (log1p)",
    "amt_decimal": "TransactionAmt (cents)",
    "tx_hour": "Transaction Hour",
    "tx_dow": "Transaction Day of Week",
    "has_identity": "Has Identity Record",
    "email_domain_match": "P/R Email Domain Match",
    "amt_to_dist1": "Amount / Distance Ratio",
    "gap_prev": "Seconds Since Previous Txn",
    "vel_60": "Global Velocity (60s)",
    "vel_600": "Global Velocity (600s)",
    "amt_mean_100": "Global Mean Amount (Last 100)",
    "amt_std_100": "Global Std Amount (Last 100)",
    "amt_dev": "Global Amount Z-Deviation",
    "amt_ratio": "Amount / Global Mean Ratio",
    "card1_vel_3600": "Card1 Velocity (1h)",
    "card1_amt_mean_20": "Card1 Mean Amount (Last 20)",
    "card1_amt_dev": "Card1 Amount Z-Deviation",
}


def human_feature_name(name: str) -> str:
    """Map transformed feature name to a human-readable label for explanations."""
    if name in _READABLE_FEATURE_NAMES:
        return _READABLE_FEATURE_NAMES[name]
    if name.endswith("_freq"):
        return f"{name[:-5]} (frequency)"
    return name


def _init_explainer(bundle: ModelBundle) -> Any | None:
    try:
        if bundle.model_type == "xgboost":
            return shap.TreeExplainer(bundle.model)
    except Exception as exc:
        log.warning("Could not initialize SHAP TreeExplainer: %s", exc)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["store"] = Store()
    try:
        bundle = load_artifacts(ARTIFACT_DIR)
        state["bundle"] = bundle
        state["explainer"] = _init_explainer(bundle)
        log.info(
            "Model %s (%s, %d features) loaded from %s",
            bundle.metadata["model_version"],
            bundle.model_type,
            len(bundle.preprocessor.feature_names_),
            ARTIFACT_DIR,
        )
    except Exception as exc:
        state["bundle"] = None
        state["explainer"] = None
        log.error("Could not load model artifacts from %s: %s", ARTIFACT_DIR, exc)
    yield


app = FastAPI(title="IEEE-CIS Fraud Detection Service", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def demo_rate_limit(request: Request) -> None:
    ip = (request.headers.get("x-forwarded-for") or request.client.host).split(",")[0].strip()
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= DEMO_LIMIT_PER_MIN:
        raise HTTPException(429, "Too many requests - please wait a minute.")
    q.append(now)


class Context(BaseModel):
    """Precomputed history features (stateless demo endpoint only)."""

    vel_60: int = 0
    vel_600: int = 0
    gap_prev: float = 0.0
    amt_mean_100: float | None = None
    amt_std_100: float = 0.0
    card1_vel_3600: int = 0
    card1_amt_mean_20: float | None = None
    card1_amt_dev: float = 0.0


class TransactionInput(BaseModel):
    """Validated IEEE-CIS transaction + optional identity payload."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    TransactionID: str | int | None = Field(default=None)
    TransactionDT: float = Field(..., ge=0, description="Seconds from dataset reference timestamp")
    TransactionAmt: float = Field(..., ge=0, description="Transaction amount in USD")
    ProductCD: str | None = Field(default=None, description="Product code (W, H, C, S, R)")

    card1: int | float | str | None = None
    card2: int | float | str | None = None
    card3: int | float | str | None = None
    card4: str | None = None
    card5: int | float | str | None = None
    card6: str | None = None

    addr1: int | float | str | None = None
    addr2: int | float | str | None = None
    dist1: float | None = None
    dist2: float | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None

    DeviceType: str | None = None
    DeviceInfo: str | None = None

    C1: float | None = None
    C2: float | None = None
    C3: float | None = None
    C4: float | None = None
    C5: float | None = None
    C6: float | None = None
    C7: float | None = None
    C8: float | None = None
    C9: float | None = None
    C10: float | None = None
    C11: float | None = None
    C12: float | None = None
    C13: float | None = None
    C14: float | None = None

    D1: float | None = None
    D2: float | None = None
    D3: float | None = None
    D4: float | None = None
    D5: float | None = None
    D6: float | None = None
    D7: float | None = None
    D8: float | None = None
    D9: float | None = None
    D10: float | None = None
    D11: float | None = None
    D12: float | None = None
    D13: float | None = None
    D14: float | None = None
    D15: float | None = None

    M1: str | None = None
    M2: str | None = None
    M3: str | None = None
    M4: str | None = None
    M5: str | None = None
    M6: str | None = None
    M7: str | None = None
    M8: str | None = None
    M9: str | None = None

    v_features: dict[str, float | None] | None = Field(
        default=None,
        description="Optional V1..V339 Vesta engineered features (also accepted as top-level keys)",
    )
    context: Context | None = Field(default=None, description="Demo endpoint only")


class Factor(BaseModel):
    feature: str
    raw_feature: str
    value: float
    shap_value: float  # log-odds contribution; > 0 pushes toward fraud


class ScoreResponse(BaseModel):
    transaction_id: str | None
    risk_score: float
    flagged: bool
    risk_level: str
    threshold: float
    top_factors: list[Factor]
    model_version: str
    latency_ms: float


def _payload_to_dict(tx: TransactionInput) -> dict[str, Any]:
    raw = tx.model_dump()
    v_dict = raw.pop("v_features", None) or {}
    raw.pop("context", None)

    normalized: dict[str, Any] = {}
    for k, v in raw.items():
        m = _ID_HYPHEN_RE.match(k)
        key = f"id_{m.group(1)}" if m else k
        normalized[key] = v
    for k, v in v_dict.items():
        if v is not None:
            normalized[k] = v
    return normalized


def _compute_shap_factors(bundle: ModelBundle, X_transformed, top_k: int = 6) -> list[Factor]:
    explainer = state.get("explainer")
    feature_names = bundle.preprocessor.feature_names_
    row_vals = X_transformed.iloc[0].to_numpy(dtype=float)

    if explainer is not None:
        sv = explainer.shap_values(X_transformed)
        if isinstance(sv, list):
            sv = sv[1]
        sv_row = np.asarray(sv)[0]
    elif bundle.model_type == "logreg" and hasattr(bundle.model, "named_steps"):
        # Linear model contribution fallback: coef * standardized_feature
        scaler = bundle.model.named_steps.get("standardscaler")
        clf = bundle.model.named_steps.get("logisticregression")
        if scaler is not None and clf is not None:
            z = scaler.transform(X_transformed)[0]
            sv_row = z * clf.coef_[0]
        else:
            return []
    else:
        return []

    top = sorted(
        zip(feature_names, row_vals, sv_row),
        key=lambda r: abs(float(r[2])),
        reverse=True,
    )[:top_k]

    factors: list[Factor] = []
    for fname, val, sval in top:
        fval = 0.0 if (isinstance(val, float) and math.isnan(val)) else float(val)
        factors.append(
            Factor(
                feature=human_feature_name(fname),
                raw_feature=fname,
                value=fval,
                shap_value=float(sval),
            )
        )
    return factors


def _score(tx: TransactionInput, persist: bool) -> ScoreResponse:
    bundle: ModelBundle | None = state.get("bundle")
    if bundle is None:
        raise HTTPException(503, "Model not loaded. Train the model first.")

    t0 = time.perf_counter()
    store: Store = state["store"]
    payload = _payload_to_dict(tx)

    dt = float(tx.TransactionDT)
    amt = float(tx.TransactionAmt)
    card1_norm = normalize_categorical_value(payload.get("card1"))
    has_identity = any(payload.get(c) is not None for c in ("DeviceType", "DeviceInfo", "id_01", "id_12"))
    p_mail = normalize_categorical_value(payload.get("P_emaildomain"))
    r_mail = normalize_categorical_value(payload.get("R_emaildomain"))
    email_match = p_mail != "__MISSING__" and p_mail == r_mail
    dist1 = payload.get("dist1")

    if persist:
        c60, c600 = store.velocity(dt)
        prev_amounts, prev_time = store.history(dt)
        c1_vel, c1_amts = store.card_history(card1_norm, dt)
        beh = online_features(
            amt,
            dt,
            c60,
            c600,
            prev_amounts,
            prev_time,
            card1_count_3600=c1_vel,
            card1_prev_amounts=c1_amts,
            dist1=dist1,
            has_identity=has_identity,
            email_domain_match=email_match,
        )
    else:
        c = tx.context or Context()
        beh = context_features(
            amt,
            dt,
            vel_60=c.vel_60,
            vel_600=c.vel_600,
            gap_prev=c.gap_prev,
            amt_mean_100=c.amt_mean_100,
            amt_std_100=c.amt_std_100,
            card1_vel_3600=c.card1_vel_3600,
            card1_amt_mean_20=c.card1_amt_mean_20,
            card1_amt_dev=c.card1_amt_dev,
            dist1=dist1,
            has_identity=has_identity,
            email_domain_match=email_match,
        )

    raw_row = build_single_feature_row(payload, behavioral_feats=beh)
    X_proc = bundle.preprocessor.transform(raw_row)

    prob = float(bundle.model.predict_proba(X_proc)[0, 1])

    try:
        factors = _compute_shap_factors(bundle, X_proc, top_k=6)
    except Exception as exc:
        log.warning("SHAP explanation failed for TransactionID=%s: %s", tx.TransactionID, exc)
        factors = []

    meta = bundle.metadata
    threshold = float(meta["threshold"])
    version = str(meta["model_version"])
    flagged = prob >= threshold
    risk_level = "high" if flagged else ("medium" if prob >= threshold * 0.5 else "low")
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    tx_id_str = str(tx.TransactionID) if tx.TransactionID is not None else None

    if persist:
        store.save(
            transaction_id=tx_id_str,
            transaction_dt=dt,
            amount=amt,
            card1=None if card1_norm == "__MISSING__" else card1_norm,
            risk_score=prob,
            flagged=flagged,
            threshold=threshold,
            latency_ms=latency_ms,
            explanation=[f.model_dump() for f in factors],
            model_version=version,
        )

    return ScoreResponse(
        transaction_id=tx_id_str,
        risk_score=prob,
        flagged=flagged,
        risk_level=risk_level,
        threshold=threshold,
        top_factors=factors,
        model_version=version,
        latency_ms=latency_ms,
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    bundle: ModelBundle | None = state.get("bundle")
    return {
        "status": "ok",
        "model_loaded": bundle is not None,
        "model_version": bundle.metadata.get("model_version") if bundle else None,
        "schema_version": bundle.metadata.get("schema_version") if bundle else None,
        "db_ok": state["store"].ping(),
    }


@app.get("/demo/info")
def demo_info():
    bundle: ModelBundle | None = state.get("bundle")
    if bundle is None:
        raise HTTPException(503, "Model not loaded")
    m = bundle.metadata
    return {
        "model_version": m["model_version"],
        "selected_model_type": m.get("selected_model_type"),
        "schema_version": m.get("schema_version"),
        "threshold": m["threshold"],
        "review_rate": m["review_rate"],
        "validation_metrics": m.get("validation_metrics"),
        "holdout_metrics": m.get("holdout_metrics"),
        "rows": m["rows"],
    }


@app.post("/demo/score", response_model=ScoreResponse, dependencies=[Depends(demo_rate_limit)])
def demo_score(tx: TransactionInput):
    """Public, rate-limited, stateless: nothing is written to the database."""
    return _score(tx, persist=False)


@app.get("/model-info", dependencies=[Depends(require_key)])
def model_info():
    bundle: ModelBundle | None = state.get("bundle")
    if bundle is None:
        raise HTTPException(503, "Model not loaded")
    return bundle.metadata


@app.post("/score", response_model=ScoreResponse, dependencies=[Depends(require_key)])
def score(tx: TransactionInput):
    return _score(tx, persist=True)


@app.get("/transactions/recent", dependencies=[Depends(require_key)])
def recent(limit: int = 20):
    return state["store"].recent(min(max(limit, 1), 200))
