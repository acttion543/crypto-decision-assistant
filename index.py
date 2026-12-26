import os
from hmac import compare_digest

import pandas as pd
from flask import Flask, render_template, request, url_for
from sqlalchemy.exc import SQLAlchemyError

from currency import conversion
from market import ASSETS, MARKETS, MarketUnavailable, budget_options, live_prediction
from model import evaluate, predict, simulate
from paper import BUY, COST, STAKE, DatabaseNotConfigured, collect, paper_database, report

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


def signal_explanation(score, holding, buy, sell):
    threshold = sell if holding else buy
    reached = score <= threshold / 100 if holding else score >= threshold / 100
    if holding:
        signal = "พิจารณาขาย" if reached else "ถือ"
        reason = "คะแนนลงถึงเกณฑ์ขายหรือต่ำกว่า" if reached else "คะแนนยังสูงกว่าเกณฑ์ขาย"
        rule = "เกณฑ์ขาย"
        position = "คุณระบุว่าถืออยู่"
    else:
        signal = "พิจารณาซื้อ" if reached else "รอ"
        reason = "คะแนนถึงเกณฑ์ซื้อหรือสูงกว่า" if reached else "คะแนนยังต่ำกว่าเกณฑ์ซื้อ"
        rule = "เกณฑ์ซื้อ"
        position = "คุณระบุว่ายังไม่ได้ถือ"
    threshold_text = f"{threshold:.2f}".rstrip("0").rstrip(".")
    return signal, f"{position} และ{reason} ({rule} {threshold_text}%)"


@app.template_filter("paper_time")
def paper_time(value):
    return pd.Timestamp(value, unit="s", tz="UTC").strftime("%d %b %Y %H:%M UTC")


@app.get("/paper")
def paper_dashboard():
    symbol = request.args.get("symbol", "")
    if symbol and symbol not in ASSETS:
        return "ไม่พบสินทรัพย์นี้", 404
    context = dict(assets=ASSETS, markets=MARKETS, symbol=symbol, stake=STAKE, cost=COST, buy=BUY)
    try:
        return render_template("paper.html", **context, report=report(paper_database(), symbol))
    except (DatabaseNotConfigured, SQLAlchemyError, ValueError):
        return render_template("paper.html", **context, report=None), 503


@app.get("/api/paper/collect")
def paper_collect():
    secret = os.getenv("CRON_SECRET")
    if not secret:
        return {"error": "collector not configured"}, 503
    authorization = request.headers.get("Authorization", "").encode()
    if not compare_digest(authorization, f"Bearer {secret}".encode()):
        return {"error": "unauthorized"}, 401
    try:
        results = collect(paper_database())
    except (DatabaseNotConfigured, SQLAlchemyError, ValueError):
        return {"error": "paper database unavailable"}, 503
    return {"results": results}, 503 if "error" in results.values() else 200


@app.cli.command("collect-paper")
def collect_paper_command():
    results = collect(paper_database())
    for symbol, status in results.items():
        print(f"{symbol} {status}")
    if "error" in results.values():
        raise SystemExit(1)


@app.after_request
def prevent_stale_dashboard(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/", methods=["GET", "POST"])
def dashboard():
    symbol = request.values.get("symbol", "BTC")
    if symbol not in ASSETS:
        return "ไม่พบสินทรัพย์นี้", 404
    name, asset_type = ASSETS[symbol]
    daily = asset_type != "crypto"
    market_name, native, exchange_tz = MARKETS[asset_type]
    buy, sell, fee, slippage = 60.0, 40.0, 0.10, 0.05
    holding = request.values.get("holding") == "on"
    uploaded = request.files.get("data")
    budget = request.values.get("budget", "").strip()
    # Bookmarks created before the currency picker used the market currency.
    currency = request.values.get("currency", native if budget else "THB").upper()
    if currency not in ("THB", "USDT", "USD"):
        return "เลือกหน่วยเงิน THB, USDT หรือ USD", 400
    context = {
        "symbol": symbol, "name": name, "daily": daily, "assets": ASSETS,
        "asset_type": asset_type,
        "asset_label": symbol if daily else f"{symbol} / USDT",
        "currency": currency, "native": native,
        "market_label": f"{market_name} · รายวัน" if daily else "คริปโต Spot · รายชั่วโมง",
        "time_label": "เวลาไทย" if asset_type == "thai" else "เวลานิวยอร์ก",
        "horizon_label": "1 วันทำการ" if daily else "24 ชั่วโมง",
        "holding": holding, "budget": budget,
    }
    try:
        buy, sell, fee, slippage = [
            float(request.values.get(key, default))
            for key, default in (("buy", buy), ("sell", sell), ("fee", fee), ("slippage", slippage))
        ]
        if not (0 <= sell < buy <= 100 and 0 <= fee <= 10 and 0 <= slippage <= 10):
            raise ValueError("คะแนนขายต้องต่ำกว่าคะแนนซื้อ และค่าต้นทุนต้องอยู่ระหว่าง 0–10%")
        amount = float(budget) if budget else None
        if amount is not None and not (0.01 <= amount <= 100_000_000):
            raise ValueError("กรอกงบระหว่าง 0.01 ถึง 100,000,000")
        if uploaded:
            data = pd.read_csv(uploaded, nrows=10001)
            if len(data) > 10000:
                raise ValueError("รองรับ CSV สูงสุด 10,000 แถว")
            frame, test, score, factors = predict(data, daily=daily, with_factors=True)
            source = "ไฟล์ CSV"
        else:
            source, frame, test, score, factors = live_prediction(symbol)

        signal, reason = signal_explanation(score, holding, buy, sell)
        cost = (fee + slippage) / 100
        curve, trades = simulate(test, buy / 100, sell / 100, cost)
        metrics = evaluate(test, curve)
        try:
            rate, attribution = conversion(native, currency)
        except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
            app.logger.warning("Exchange rate unavailable for %s to %s", native, currency)
            rate, attribution = None, ""
        price_factor = rate if rate is not None else 1.0
        options = None
        if amount is not None and rate is not None:
            options = budget_options(asset_type, amount, cost, rate)
        latest = frame.iloc[-1]
        unit = "วันซื้อขาย" if daily else "ชั่วโมง"
        medium, long = (5, 20) if daily else (6, 24)
        observations = {
            "return_short": (f"ผลตอบแทนย้อนหลัง 1 {unit}", f"{latest.return_short:+.2%}"),
            "return_medium": (f"ผลตอบแทนย้อนหลัง {medium} {unit}", f"{latest.return_medium:+.2%}"),
            "return_long": (f"ผลตอบแทนย้อนหลัง {long} {unit}", f"{latest.return_long:+.2%}"),
            "volatility": (f"ความผันผวนในช่วง {long} {unit}", f"{latest.volatility:.2%}"),
            "volume_ratio": (f"ปริมาณซื้อขายเทียบค่าเฉลี่ย {long} {unit}", f"{latest.volume_ratio:.2f} เท่า"),
        }
        now = pd.Timestamp.now(tz="UTC")
        closed_at = latest.timestamp if daily else latest.timestamp + pd.Timedelta(hours=1)
        if not uploaded and not daily and closed_at != now.floor("h"):
            raise MarketUnavailable
        refresh = 600 if daily else int((now.ceil("h") - now).total_seconds()) + 45
        price_data = frame.tail(60 if daily else 168)
        dates = price_data["timestamp"] if daily else price_data["timestamp"] + pd.Timedelta(hours=1)
        dates = dates.dt.tz_convert(exchange_tz) if daily else dates
        date_format = "%d %b %Y" if daily else "%d %b %Y %H:%M UTC"
        return render_template(
            "dashboard.html", **context, buy=buy, sell=sell, fee=fee, slippage=slippage,
            source=source, live=not uploaded, signal=signal, score=score, reason=reason, refresh=refresh,
            drivers=[(*observations[name], effect > 0) for name, effect in factors],
            timestamp=dates.iloc[-1].strftime(date_format),
            price=latest.close * price_factor, trades=trades, result=curve.iloc[-1] - 1,
            rate=rate, attribution=attribution, price_currency=currency if rate else native,
            metrics=metrics, history=len(frame) + (20 if daily else 24),
            test_start=test.timestamp.iloc[0].strftime("%d %b %Y"),
            test_end=test.exit_timestamp.iloc[-1].strftime("%d %b %Y"),
            change=latest.return_short if daily else latest.return_long,
            prices=(price_data["close"] * price_factor).tolist(),
            price_dates=dates.dt.strftime(date_format).tolist(),
            curves=curve.values.T.tolist(),
            options=options, amount=amount,
            refresh_url=url_for("dashboard", symbol=symbol, buy=buy, sell=sell, fee=fee,
                                slippage=slippage, budget=budget, currency=currency,
                                **({"holding": "on"} if holding else {})),
        )
    except MarketUnavailable:
        error_message, status = "ดึงข้อมูลตลาดไม่ได้ ลองเลือกตัวอื่น หรือลองใหม่อีกครั้ง", 503
    except (ValueError, KeyError) as error:
        error_message, status = str(error), 400
    return render_template(
        "dashboard.html", **context, error=error_message, buy=buy, sell=sell, fee=fee, slippage=slippage,
    ), status
