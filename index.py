import pandas as pd
from flask import Flask, render_template, request, url_for

from market import ASSETS, MarketUnavailable, budget_options, live_prediction
from model import predict, simulate

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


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
    daily = asset_type == "stock"
    buy, sell, fee, slippage = 60.0, 40.0, 0.10, 0.05
    holding = request.values.get("holding") == "on"
    uploaded = request.files.get("data")
    budget = request.values.get("budget", "").strip()
    context = {
        "symbol": symbol, "name": name, "daily": daily, "assets": ASSETS,
        "asset_label": symbol if daily else f"{symbol} / USDT",
        "currency": "USD" if daily else "USDT",
        "market_label": "หุ้นสหรัฐ · รายวัน" if daily else "คริปโต Spot · รายชั่วโมง",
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
            frame, test, score = predict(data, daily=daily)
            source = "ไฟล์ CSV"
        else:
            source, frame, test, score = live_prediction(symbol)

        signal = "ถือ" if holding else "รอ"
        if holding and score <= sell / 100:
            signal = "พิจารณาขาย"
        elif not holding and score >= buy / 100:
            signal = "พิจารณาซื้อ"
        cost = (fee + slippage) / 100
        curve, trades = simulate(test, buy / 100, sell / 100, cost)
        latest = frame.iloc[-1]
        now = pd.Timestamp.now(tz="UTC")
        closed_at = latest.timestamp if daily else latest.timestamp + pd.Timedelta(hours=1)
        if not uploaded and not daily and closed_at != now.floor("h"):
            raise MarketUnavailable
        refresh = 600 if daily else int((now.ceil("h") - now).total_seconds()) + 45
        price_data = frame.tail(60 if daily else 168)
        dates = price_data["timestamp"] if daily else price_data["timestamp"] + pd.Timedelta(hours=1)
        dates = dates.dt.tz_convert("America/New_York") if daily else dates
        date_format = "%d %b %Y" if daily else "%d %b %Y %H:%M UTC"
        return render_template(
            "dashboard.html", **context, buy=buy, sell=sell, fee=fee, slippage=slippage,
            source=source, live=not uploaded, signal=signal, score=score, refresh=refresh,
            timestamp=dates.iloc[-1].strftime(date_format),
            price=latest.close, trades=trades, result=curve.iloc[-1] - 1,
            change=latest.return_short if daily else latest.return_long,
            prices=price_data["close"].tolist(), price_dates=dates.dt.strftime(date_format).tolist(),
            curves=curve.values.T.tolist(),
            options=budget_options(asset_type, amount, cost) if amount is not None else None,
            amount=amount,
            refresh_url=url_for("dashboard", symbol=symbol, buy=buy, sell=sell, fee=fee,
                                slippage=slippage, budget=budget,
                                **({"holding": "on"} if holding else {})),
        )
    except MarketUnavailable:
        error_message, status = "ดึงข้อมูลตลาดไม่ได้ ลองเลือกตัวอื่น หรือลองใหม่อีกครั้ง", 503
    except (ValueError, KeyError) as error:
        error_message, status = str(error), 400
    return render_template(
        "dashboard.html", **context, error=error_message, buy=buy, sell=sell, fee=fee, slippage=slippage,
    ), status
