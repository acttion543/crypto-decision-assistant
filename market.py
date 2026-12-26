import json
import logging
from threading import Lock
from time import monotonic
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from model import predict

HOUR_MS = 3_600_000
HISTORY = 1500
logger = logging.getLogger(__name__)
cache_lock = Lock()
cached = None


class MarketUnavailable(Exception):
    """The exchanges did not return a fresh, continuous series."""


def get_json(url, **params):
    with urlopen(f"{url}?{urlencode(params)}", timeout=4) as response:
        return json.load(response)


def binance(base_url, end):
    rows = []
    for limit in (1000, HISTORY - 1000):
        page = get_json(
            f"{base_url}/api/v3/klines",
            symbol="BTCUSDT", interval="1h", endTime=end - 1, limit=limit,
        )
        rows.extend((int(row[0]), row[1], row[4], row[5]) for row in page if int(row[6]) < end)
        end = int(page[0][0])
    return rows


def live_prediction():
    global cached
    end = int(pd.Timestamp.now(tz="UTC").floor("h").timestamp() * 1000)
    with cache_lock:
        if cached and cached[0] == end and monotonic() < cached[1]:
            if cached[2] is None:
                raise MarketUnavailable
            return cached[2]
        for name, base_url in (
            ("Binance", "https://data-api.binance.vision"),
            ("Binance.US", "https://api.binance.us"),
        ):
            try:
                data = pd.DataFrame(binance(base_url, end), columns=["timestamp", "open", "close", "volume"])
                data = data.drop_duplicates("timestamp").sort_values("timestamp").tail(HISTORY)
                if len(data) != HISTORY or data["timestamp"].iloc[-1] != end - HOUR_MS:
                    raise MarketUnavailable("Missing the latest closed candle or required history")
                data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ms", utc=True)
                result = (name, *predict(data))
                cached = (end, monotonic() + 3600, result)
                return result
            except (MarketUnavailable, OSError, ValueError, TypeError, KeyError, IndexError) as error:
                logger.warning("%s market feed unavailable: %s", name, error)
        cached = (end, monotonic() + 30, None)
        raise MarketUnavailable
