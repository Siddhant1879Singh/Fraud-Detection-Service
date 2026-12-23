"""PostgreSQL (or SQLite for local dev) storage for scored IEEE-CIS transactions.

Stores only scoring outcomes, latency, explanations, and minimal anonymized keys
(`transaction_dt`, `amount`, `card1`) required for online velocity/behavioral features.
Sensitive raw fields (emails, device info, addresses) are intentionally not persisted.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    case,
    create_engine,
    func,
    insert,
    select,
    text,
)

from fraud.features import CARD_HIST_N, CARD_WINDOW, HIST_N, LONG_WINDOW, SHORT_WINDOW

metadata = MetaData()
transactions = Table(
    "transactions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("transaction_id", String(64), index=True),
    Column("transaction_dt", Float, nullable=False),
    Column("amount", Float, nullable=False),
    Column("card1", String(64), nullable=True),
    Column("risk_score", Float, nullable=False),
    Column("flagged", Boolean, nullable=False),
    Column("threshold", Float, nullable=False),
    Column("latency_ms", Float, nullable=True),
    Column("explanation", JSON),
    Column("model_version", String(32)),
    Column("created_at", DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)
Index("ix_transactions_dt", transactions.c.transaction_dt)
Index("ix_transactions_card1_dt", transactions.c.card1, transactions.c.transaction_dt)


class Store:
    """Database wrapper for transaction persistence and online behavioral lookups."""

    def __init__(self, url: str | None = None) -> None:
        url = url or os.getenv("DATABASE_URL", "sqlite:///./fraud.db")
        kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(url, **kwargs)
        metadata.create_all(self.engine)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as c:
                c.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def velocity(self, t: float) -> tuple[int, int]:
        """Return (# txns in last 60 s, # txns in last 600 s) with transaction_dt <= t."""
        tx = transactions.c
        q = select(
            func.coalesce(func.sum(case((tx.transaction_dt >= t - SHORT_WINDOW, 1), else_=0)), 0),
            func.count(),
        ).where(tx.transaction_dt >= t - LONG_WINDOW, tx.transaction_dt <= t)
        with self.engine.connect() as c:
            c60, c600 = c.execute(q).one()
        return int(c60), int(c600)

    def history(self, t: float) -> tuple[list[float], float | None]:
        """Return amounts of the last HIST_N transactions (newest first) and previous txn time."""
        tx = transactions.c
        q = (
            select(tx.transaction_dt, tx.amount)
            .where(tx.transaction_dt <= t)
            .order_by(tx.transaction_dt.desc(), tx.id.desc())
            .limit(HIST_N)
        )
        with self.engine.connect() as c:
            rows = c.execute(q).all()
        if not rows:
            return [], None
        return [float(r.amount) for r in rows], float(rows[0].transaction_dt)

    def card_history(self, card1: str | None, t: float) -> tuple[int, list[float]]:
        """Return (# txns in last 3600 s for card1, last CARD_HIST_N amounts) with dt <= t."""
        if not card1 or card1 == "__MISSING__":
            return 0, []
        tx = transactions.c
        q_vel = select(func.count()).where(
            tx.card1 == card1,
            tx.transaction_dt >= t - CARD_WINDOW,
            tx.transaction_dt <= t,
        )
        q_amt = (
            select(tx.amount)
            .where(tx.card1 == card1, tx.transaction_dt <= t)
            .order_by(tx.transaction_dt.desc(), tx.id.desc())
            .limit(CARD_HIST_N)
        )
        with self.engine.connect() as c:
            c_vel = int(c.execute(q_vel).scalar_one())
            c_amts = [float(r.amount) for r in c.execute(q_amt).all()]
        return c_vel, c_amts

    def save(self, **row: Any) -> None:
        with self.engine.begin() as c:
            c.execute(insert(transactions).values(**row))

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        q = select(transactions).order_by(transactions.c.id.desc()).limit(limit)
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(q)]
