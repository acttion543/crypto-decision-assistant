from functools import lru_cache
from math import isfinite
from time import time

import pandas as pd

from market import get_json


@lru_cache(maxsize=2)
def baht_per_dollar(hour):
    row = get_json(
        "https://api.frankfurter.dev/v2/rates", base="USD", quotes="THB", providers="ECB",
    )[0]
    date = pd.Timestamp(row["date"], tz="UTC")
    age = pd.Timestamp.now(tz="UTC").normalize() - date
    if row["base"] != "USD" or row["quote"] != "THB" or not 0 <= age.days <= 7:
        raise ValueError("Invalid USD/THB reference")
    return float(row["rate"]), date.strftime("%d %b %Y")


@lru_cache(maxsize=2)
def dollars_per_tether(bucket):
    row = get_json("https://api.exchange.coinbase.com/products/USDT-USD/ticker")
    stamp = pd.to_datetime(row["time"], utc=True)
    age = (pd.Timestamp.now(tz="UTC") - stamp).total_seconds()
    if not -60 <= age <= 900:
        raise ValueError("Stale USDT/USD quote")
    return float(row["price"]), stamp.strftime("%d %b %Y %H:%M UTC")


def conversion(native, selected):
    """Units of the selected currency per unit of the market quote currency."""
    if native == selected:
        return 1.0, ""
    sources = []
    usd_rates = {"USD": 1.0}
    now = int(time())
    if "USDT" in (native, selected):
        usd, stamp = dollars_per_tether(now // 300)
        if not isfinite(usd) or usd <= 0:
            raise ValueError("Invalid USDT/USD price")
        usd_rates["USDT"] = usd
        sources.append(f"Coinbase {stamp}")
    if "THB" in (native, selected):
        thb, date = baht_per_dollar(now // 3600)
        if not isfinite(thb) or thb <= 0:
            raise ValueError("Invalid USD/THB rate")
        usd_rates["THB"] = 1 / thb
        sources.append(f"ECB ผ่าน Frankfurter {date}")
    return usd_rates[native] / usd_rates[selected], " · ".join(sources)
