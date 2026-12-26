import logging
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import isfinite

import pandas as pd
from sqlalchemy import BigInteger, Column, Float, Integer, MetaData, String, Table, create_engine, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError

from market import ASSETS, MARKETS, MarketUnavailable, market_data
from model import latest_score, prepare

STAKE = 1000.0
COST = 0.0015
BUY = 0.60
MODEL_VERSION = "xgboost-3.5.0-paper-v1"
logger = logging.getLogger(__name__)
metadata = MetaData()
predictions = Table(
    "paper_predictions", metadata,
    Column("symbol", String(12), primary_key=True),
    Column("signal_at", BigInteger, primary_key=True),
    Column("recorded_at", BigInteger, nullable=False),
    Column("source", String(40), nullable=False),
    Column("currency", String(4), nullable=False),
    Column("horizon", Integer, nullable=False),
    Column("version", String(40), nullable=False),
    Column("score", Float, nullable=False),
    Column("direction", Integer, nullable=False),
    Column("stake", Float, nullable=False),
    Column("cost", Float, nullable=False),
    Column("status", String(12), nullable=False, index=True),
    Column("entry_at", BigInteger),
    Column("entry_price", Float),
    Column("exit_at", BigInteger),
    Column("exit_price", Float),
    Column("actual", Integer),
    Column("pnl", Float),
)


class DatabaseNotConfigured(Exception):
    pass


@lru_cache(maxsize=1)
def database(url):
    if url.startswith(("postgres://", "postgresql://")):
        url = "postgresql+psycopg://" + url.split("://", 1)[1]
    engine = create_engine(url, pool_pre_ping=True)
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(40015001)"))
        metadata.create_all(connection)
    return engine


def paper_database():
    url = os.getenv("PAPER_DATABASE_URL") or os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL")
    if os.getenv("VERCEL") and (not url or url.startswith("sqlite")):
        raise DatabaseNotConfigured
    return database(url or "sqlite:///paper.sqlite3")


def epoch(value):
    return int(value.timestamp())


def settlement(row, frame):
    """Use the first eligible open after recording, then hold for the stored horizon."""
    recorded = pd.Timestamp(row.recorded_at, unit="s", tz="UTC")
    times = frame["timestamp"]
    if row.entry_at is None:
        position = times.searchsorted(recorded, side="right")
        if position == len(frame):
            return {}
        max_gap = pd.Timedelta(days=7) if row.horizon == 1 else pd.Timedelta(hours=1)
        if times.iloc[position] - recorded > max_gap:
            return dict(status="expired")
        entry_at = epoch(times.iloc[position])
        entry_price = float(frame["open"].iloc[position])
    else:
        entry_at, entry_price = row.entry_at, row.entry_price
        opened = pd.Timestamp(entry_at, unit="s", tz="UTC")
        position = times.searchsorted(opened)
        if position == len(frame) or times.iloc[position] != opened:
            return dict(status="expired")

    entry = dict(entry_at=entry_at, entry_price=entry_price)
    close = position + row.horizon
    if close >= len(frame):
        return entry
    exit_price = float(frame["open"].iloc[close])
    if not all(isfinite(price) and price > 0 for price in (entry_price, exit_price)):
        raise ValueError("Invalid paper trade price")
    payout = row.stake * (exit_price / entry_price * (1 - row.cost) ** 2 - 1)
    return dict(
        **entry, status="resolved", exit_at=epoch(times.iloc[close]), exit_price=exit_price,
        actual=int(exit_price > entry_price), pnl=payout,
    )


def collect_symbol(engine, symbol):
    market = market_data(symbol)
    category = ASSETS[symbol][1]
    daily = category != "crypto"
    frame = prepare(market.frame, daily=daily)
    signal_at = epoch(frame["timestamp"].iloc[-1])
    with engine.begin() as connection:
        pending = predictions.c.status == "pending"
        rows = connection.execute(select(predictions).where(
            predictions.c.symbol == symbol, predictions.c.source == market.source, pending,
        )).all()
        for row in rows:
            outcome = settlement(row, frame)
            if outcome:
                connection.execute(predictions.update().where(
                    predictions.c.symbol == symbol, predictions.c.signal_at == row.signal_at,
                    pending,
                ).values(**outcome))
        exists = connection.execute(select(predictions.c.symbol).where(
            predictions.c.symbol == symbol, predictions.c.signal_at == signal_at,
        )).first()
    if exists:
        return False
    score = latest_score(frame)
    now = pd.Timestamp.now(tz="UTC")
    if not daily and frame["timestamp"].iloc[-1] + pd.Timedelta(hours=1) != now.floor("h"):
        return False
    insert = pg_insert if engine.dialect.name == "postgresql" else sqlite_insert
    with engine.begin() as connection:
        result = connection.execute(insert(predictions).values(
            symbol=symbol, signal_at=signal_at, recorded_at=epoch(now), source=market.source,
            currency=MARKETS[category][1], horizon=1 if daily else 24,
            version=MODEL_VERSION, score=score, direction=int(score >= .5),
            stake=STAKE if score >= BUY else 0.0, cost=COST, status="pending",
        ).on_conflict_do_nothing(index_elements=["symbol", "signal_at"]))
    return result.rowcount == 1


def collect(engine):
    def run(symbol):
        try:
            return symbol, "recorded" if collect_symbol(engine, symbol) else "unchanged"
        except (SQLAlchemyError, MarketUnavailable, ValueError, OSError):
            logger.warning("Paper collection failed for %s", symbol)
            return symbol, "error"

    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(pool.map(run, ASSETS))


def report(engine, symbol=None):
    where = predictions.c.symbol == symbol if symbol else True
    p = predictions.c
    resolved = p.status == "resolved"
    traded = resolved & (p.stake > 0)
    def count(condition):
        return func.count().filter(condition)
    with engine.connect() as connection:
        totals = connection.execute(select(
            count(resolved).label("resolved"),
            count(resolved & (p.actual == p.direction)).label("correct"),
            count(p.status == "pending").label("pending"),
            count(p.status == "expired").label("expired"),
            count(traded).label("trades"),
            func.coalesce(func.sum(p.pnl).filter(traded & (p.currency == "USD")), 0).label("usd"),
            func.coalesce(func.sum(p.pnl).filter(traded & (p.currency == "USDT")), 0).label("usdt"),
            func.coalesce(func.sum(p.pnl).filter(traded & (p.currency == "THB")), 0).label("thb"),
        ).select_from(predictions).where(where)).one()
        rows = connection.execute(select(predictions).where(where).order_by(
            p.recorded_at.desc(), p.symbol,
        ).limit(100)).all()
    return dict(
        rows=rows, resolved=totals.resolved, correct=totals.correct,
        pending=totals.pending, expired=totals.expired, trades=totals.trades,
        pnl={"USD": totals.usd, "USDT": totals.usdt, "THB": totals.thb},
    )
