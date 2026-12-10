"""PostgreSQL (or SQLite for local dev) storage for scored transactions.
The same table powers the online velocity / behaviour features."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import (
    JSON, Boolean, Column, DateTime, Float, Index, Integer, MetaData, String, Table,
    case, create_engine, func, insert, select, text,
)

from fraud.features import HIST_N, LONG_WINDOW, SHORT_WINDOW

metadata = MetaData()
transactions = Table(
    "transactions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("transaction_id", String(64), index=True),
    Column("time", Float, nullable=False),
    Column("amount", Float, nullable=False),
    Column("risk_score", Float, nullable=False),
    Column("flagged", Boolean, nullable=False),
    Column("explanation", JSON),
    Column("model_version", String(32)),
    Column("created_at", DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)),
)
Index("ix_transactions_time", transactions.c.time)


class Store:
    def __init__(self, url: str | None = None):
        url = url or os.getenv("DATABASE_URL", "sqlite:///./fraud.db")
        kwargs = {"pool_pre_ping": True}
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
        """(# txns in last 60 s, # txns in last 600 s) before time t."""
        tx = transactions.c
        q = select(
            func.coalesce(func.sum(case((tx.time >= t - SHORT_WINDOW, 1), else_=0)), 0),
            func.count(),
        ).where(tx.time >= t - LONG_WINDOW)
        with self.engine.connect() as c:
            c60, c600 = c.execute(q).one()
        return int(c60), int(c600)

    def history(self, t: float) -> tuple[list[float], float | None]:
        """Amounts of the last HIST_N transactions (newest first) and the previous txn time."""
        tx = transactions.c
        q = (select(tx.time, tx.amount).where(tx.time <= t)
             .order_by(tx.time.desc(), tx.id.desc()).limit(HIST_N))
        with self.engine.connect() as c:
            rows = c.execute(q).all()
        if not rows:
            return [], None
        return [float(r.amount) for r in rows], float(rows[0].time)

    def save(self, **row) -> None:
        with self.engine.begin() as c:
            c.execute(insert(transactions).values(**row))

    def recent(self, limit: int = 20) -> list[dict]:
        q = select(transactions).order_by(transactions.c.id.desc()).limit(limit)
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(q)]
