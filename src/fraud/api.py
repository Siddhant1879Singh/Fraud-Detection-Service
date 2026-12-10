"""FastAPI service: real-time fraud scoring with SHAP explanations + public demo site."""
from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import shap
import xgboost as xgb
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fraud.db import Store
from fraud.features import FEATURES, V_COLS, context_features, online_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fraud-api")

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
STATIC_DIR = Path(__file__).parent / "static"
API_KEY = os.getenv("API_KEY", "")
DEMO_LIMIT_PER_MIN = 30
state: dict = {"model": None, "explainer": None, "meta": None, "store": None}
_hits: dict[str, deque] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["store"] = Store()
    try:
        model = xgb.XGBClassifier()
        model.load_model(ARTIFACT_DIR / "model.json")
        state["model"] = model
        state["explainer"] = shap.TreeExplainer(model)
        state["meta"] = json.loads((ARTIFACT_DIR / "metadata.json").read_text())
        assert state["meta"]["features"] == FEATURES, "feature list mismatch: retrain the model"
        log.info("Model %s loaded", state["meta"]["model_version"])
    except Exception as exc:
        log.error("Could not load model from %s: %s (run training first)", ARTIFACT_DIR, exc)
    yield


app = FastAPI(title="Fraud Detection Service", version="1.1.0", lifespan=lifespan)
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
    """Precomputed history features (demo only)."""
    vel_60: int = 0
    vel_600: int = 0
    gap_prev: float = 0.0
    amt_mean_100: float | None = None
    amt_std_100: float = 0.0


class Transaction(BaseModel):
    transaction_id: str | None = Field(default=None, max_length=64)
    time: float = Field(..., ge=0, description="Seconds since the first transaction (dataset 'Time')")
    amount: float = Field(..., ge=0)
    v: list[float] = Field(..., min_length=28, max_length=28, description="PCA features V1..V28")
    context: Context | None = Field(default=None, description="Demo endpoint only")


class Factor(BaseModel):
    feature: str
    value: float
    shap_value: float  # log-odds contribution; > 0 pushes toward fraud


class ScoreResponse(BaseModel):
    transaction_id: str | None
    risk_score: float
    flagged: bool
    threshold: float
    top_factors: list[Factor]
    model_version: str
    latency_ms: float


def _score(tx: Transaction, persist: bool) -> ScoreResponse:
    if state["model"] is None:
        raise HTTPException(503, "Model not loaded. Train the model first.")
    t0 = time.perf_counter()
    store: Store = state["store"]
    row = dict(zip(V_COLS, tx.v))
    if persist:
        c60, c600 = store.velocity(tx.time)
        prev_amounts, prev_time = store.history(tx.time)
        row.update(online_features(tx.amount, tx.time, c60, c600, prev_amounts, prev_time))
    else:  # demo: stateless, history comes from the request (or neutral defaults)
        c = tx.context or Context()
        row.update(context_features(tx.amount, tx.time, c.vel_60, c.vel_600, c.gap_prev,
                                    c.amt_mean_100, c.amt_std_100))
    X = pd.DataFrame([row], columns=FEATURES)

    p = float(state["model"].predict_proba(X)[0, 1])
    sv = state["explainer"].shap_values(X)[0]
    top = sorted(zip(FEATURES, X.iloc[0].tolist(), sv), key=lambda r: abs(r[2]), reverse=True)[:6]
    factors = [Factor(feature=f, value=float(v), shap_value=float(s)) for f, v, s in top]

    threshold, version = state["meta"]["threshold"], state["meta"]["model_version"]
    flagged = p >= threshold
    if persist:
        store.save(transaction_id=tx.transaction_id, time=tx.time, amount=tx.amount, risk_score=p,
                   flagged=flagged, explanation=[f.model_dump() for f in factors], model_version=version)
    return ScoreResponse(
        transaction_id=tx.transaction_id, risk_score=p, flagged=flagged, threshold=threshold,
        top_factors=factors, model_version=version,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None, "db_ok": state["store"].ping()}


@app.get("/demo/info")
def demo_info():
    if state["meta"] is None:
        raise HTTPException(503, "Model not loaded")
    m = state["meta"]
    return {k: m[k] for k in ("model_version", "threshold", "review_rate", "test_metrics", "rows")}


@app.post("/demo/score", response_model=ScoreResponse, dependencies=[Depends(demo_rate_limit)])
def demo_score(tx: Transaction):
    """Public, rate-limited, stateless: nothing is written to the database."""
    return _score(tx, persist=False)


@app.get("/model-info", dependencies=[Depends(require_key)])
def model_info():
    if state["meta"] is None:
        raise HTTPException(503, "Model not loaded")
    return state["meta"]


@app.post("/score", response_model=ScoreResponse, dependencies=[Depends(require_key)])
def score(tx: Transaction):
    return _score(tx, persist=True)


@app.get("/transactions/recent", dependencies=[Depends(require_key)])
def recent(limit: int = 20):
    return state["store"].recent(min(max(limit, 1), 200))
