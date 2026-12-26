import json
import logging
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_CEILING
from functools import lru_cache
from threading import Lock
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from model import predict

HOUR_MS = 3_600_000
HISTORY = 6000
ASSETS = {
    "BTC": ("Bitcoin", "crypto"),
    "ETH": ("Ethereum", "crypto"),
    "SOL": ("Solana", "crypto"),
    "XRP": ("XRP", "crypto"),
    "ADA": ("Cardano", "crypto"),
    "DOGE": ("Dogecoin", "crypto"),
    "LINK": ("Chainlink", "crypto"),
    "AVAX": ("Avalanche", "crypto"),
    "AAPL": ("Apple", "stock"),
    "MSFT": ("Microsoft", "stock"),
    "NVDA": ("NVIDIA", "stock"),
    "AMZN": ("Amazon", "stock"),
    "JPM": ("JPMorgan Chase", "stock"),
    "XOM": ("Exxon Mobil", "stock"),
    "JNJ": ("Johnson & Johnson", "stock"),
    "WMT": ("Walmart", "stock"),
    "ADVANC": ("AIS", "thai"),
    "AOT": ("Airports of Thailand", "thai"),
    "BDMS": ("Bangkok Dusit Medical Services", "thai"),
    "CPALL": ("CP All", "thai"),
    "KBANK": ("Kasikornbank", "thai"),
    "MINT": ("Minor International", "thai"),
    "PTT": ("PTT", "thai"),
    "SCC": ("Siam Cement", "thai"),
}
MARKETS = {
    "crypto": ("คริปโต", "USDT", "UTC"),
    "stock": ("หุ้นสหรัฐ", "USD", "America/New_York"),
    "thai": ("หุ้นไทย", "THB", "Asia/Bangkok"),
}
Market = namedtuple("Market", "source frame minimum")
logger = logging.getLogger(__name__)
cache_locks = {symbol: Lock() for symbol in ASSETS}
cached = {}


class MarketUnavailable(Exception):
    """The market source did not return suitable data."""


def get_json(url, **params):
    request = Request(f"{url}?{urlencode(params)}", headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def binance(base_url, end, pair, count):
    rows = []
    for offset in range(0, count, 1000):
        limit = min(1000, count - offset)
        page = get_json(
            f"{base_url}/api/v3/klines",
            symbol=pair, interval="1h", endTime=end - 1, limit=limit,
        )
        rows.extend((int(row[0]), row[1], row[4], row[5]) for row in page if int(row[6]) < end)
        end = int(page[0][0])
    return rows


def crypto_minimum(base_url, pair, price):
    try:
        payload = get_json(f"{base_url}/api/v3/exchangeInfo", symbol=pair)
        info = payload["symbols"][0]
        if info["status"] != "TRADING" or not info["isSpotTradingAllowed"] or "MARKET" not in info["orderTypes"]:
            return None
        minimums = []
        for rule in info["filters"]:
            kind = rule["filterType"]
            if kind in ("LOT_SIZE", "MARKET_LOT_SIZE"):
                minimums.append(float(rule["minQty"]) * price)
            elif kind == "MIN_NOTIONAL" and rule["applyToMarket"]:
                minimums.append(float(rule["minNotional"]))
            elif kind == "NOTIONAL" and rule["applyMinToMarket"]:
                minimums.append(float(rule["minNotional"]))
        return max(minimums, default=None)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        logger.warning("%s order minimum unavailable: %s", pair, error)
        return None


def crypto_market(symbol, end, count=HISTORY):
    pair = f"{symbol}USDT"
    for name, base_url in (
        ("Binance", "https://data-api.binance.vision"),
        ("Binance.US", "https://api.binance.us"),
    ):
        try:
            data = pd.DataFrame(
                binance(base_url, end, pair, count), columns=["timestamp", "open", "close", "volume"],
            )
            data = data.drop_duplicates("timestamp").sort_values("timestamp").tail(HISTORY)
            expected = range(end - count * HOUR_MS, end, HOUR_MS)
            if data["timestamp"].tolist() != list(expected):
                raise MarketUnavailable("Missing the latest closed candle or required history")
            data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
            data[["open", "close", "volume"]] = data[["open", "close", "volume"]].astype(float)
            return Market(name, data, crypto_minimum(base_url, pair, data["close"].iloc[-1]))
        except (MarketUnavailable, OSError, ValueError, TypeError, KeyError, IndexError) as error:
            logger.warning("%s %s market feed unavailable: %s", name, pair, error)
    raise MarketUnavailable


def stock_market(symbol):
    category = ASSETS[symbol][1]
    _, currency, exchange_tz = MARKETS[category]
    ticker = f"{symbol}.BK" if category == "thai" else symbol
    result = get_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}", range="2y", interval="1d",
    )["chart"]["result"][0]
    meta = result["meta"]
    if meta["currency"] != currency or meta["instrumentType"] != "EQUITY":
        raise MarketUnavailable
    quotes = result["indicators"]["quote"][0]
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(result["timestamp"], unit="s", utc=True),
        "open": quotes["open"], "close": quotes["close"], "volume": quotes["volume"],
    }).dropna().sort_values("timestamp")
    now = pd.Timestamp.now(tz="UTC")
    today = now.tz_convert(exchange_tz).date()
    regular = meta.get("currentTradingPeriod", {}).get("regular", {})
    session_end = pd.to_datetime(regular.get("end"), unit="s", utc=True)
    session_days = data["timestamp"].dt.tz_convert(exchange_tz).dt.date
    # Use today's bar only once its regular session has closed.
    if pd.isna(session_end) or session_end.tz_convert(exchange_tz).date() != today or now < session_end:
        data = data[session_days < today]
    # Zero-volume placeholders do not represent an executable daily opening price.
    data = data[data["volume"] > 0]
    if len(data) < 400 or now - data["timestamp"].iloc[-1] > pd.Timedelta(days=7):
        raise MarketUnavailable
    lot = 100 if category == "thai" else 1
    return Market("Yahoo Finance", data, float(data["close"].iloc[-1]) * lot)


def market_data(symbol, quote_only=False):
    daily = ASSETS[symbol][1] != "crypto"
    end = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp() * 1000)
    with cache_locks[symbol]:
        previous = cached.get(symbol)
        if previous and previous[0] == end and monotonic() < previous[1]:
            if previous[2] is None:
                raise MarketUnavailable
            return previous[2]
        try:
            if quote_only and not daily:
                # Other rows in the budget list need one closed price, not a training set.
                return crypto_market(symbol, end, count=1)
            market = stock_market(symbol) if daily else crypto_market(symbol, end)
        except (MarketUnavailable, OSError, ValueError, KeyError, IndexError, TypeError) as error:
            logger.warning("%s market unavailable: %s", symbol, error)
            cached[symbol] = (end, monotonic() + 30, None)
            raise MarketUnavailable from error
        expiry = 600 if daily or market.minimum is None else 3600
        cached[symbol] = (end, monotonic() + expiry, market)
        return market


@lru_cache(maxsize=len(ASSETS))
def trained_model(symbol, source, candles):
    data = pd.DataFrame(candles, columns=["timestamp", "open", "close", "volume"])
    return predict(data, daily=ASSETS[symbol][1] != "crypto", with_factors=True)


def live_prediction(symbol):
    source, data, _ = market_data(symbol)
    candles = tuple(data[["timestamp", "open", "close", "volume"]].itertuples(index=False, name=None))
    return (source, *trained_model(symbol, source, candles))


def budget_options(asset_type, budget, cost, rate=1.0):
    symbols = [symbol for symbol, (_, category) in ASSETS.items() if category == asset_type]

    def estimate(symbol):
        try:
            market = market_data(symbol, quote_only=True)
        except MarketUnavailable:
            return symbol, None, None, None, False
        minimum = None
        if market.minimum is not None:
            total = Decimal(str(market.minimum)) * Decimal(str(rate)) * (1 + Decimal(str(cost)))
            minimum = float(total.quantize(Decimal("0.01"), rounding=ROUND_CEILING))
        price = float(market.frame["close"].iloc[-1]) * rate
        return symbol, price, market.source, minimum, (
            minimum is not None and budget >= minimum
        )

    with ThreadPoolExecutor(max_workers=min(6, len(symbols))) as pool:
        estimates = list(pool.map(estimate, symbols))
    return sorted(estimates, key=lambda row: (not row[4], row[0]))
