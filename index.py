import pandas as pd
from flask import Flask, render_template, request, url_for

from market import MarketUnavailable, live_prediction
from model import predict, simulate

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


@app.after_request
def prevent_stale_dashboard(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/", methods=["GET", "POST"])
def dashboard():
    buy, sell, fee, slippage = 60.0, 40.0, 0.10, 0.05
    holding = request.values.get("holding") == "on"
    uploaded = request.files.get("data")
    market_error = "ดึงข้อมูลตลาดล่าสุดไม่ได้ กรุณาลองอีกครั้ง หรือใช้ไฟล์ CSV"
    try:
        buy, sell, fee, slippage = [
            float(request.values.get(key, default))
            for key, default in (("buy", buy), ("sell", sell), ("fee", fee), ("slippage", slippage))
        ]
        if not (0 <= sell < buy <= 100 and 0 <= fee <= 10 and 0 <= slippage <= 10):
            raise ValueError("ตรวจสอบเกณฑ์ซื้อขายและต้นทุน")
        if uploaded:
            data = pd.read_csv(uploaded, nrows=10001)
            if len(data) > 10000:
                raise ValueError("รองรับ CSV สูงสุด 10,000 แถว")
            frame, test, score = predict(data)
            source = "ไฟล์ CSV"
        else:
            source, frame, test, score = live_prediction()
        signal = "ถือ" if holding else "รอ"
        if holding and score <= sell / 100:
            signal = "พิจารณาขาย"
        elif not holding and score >= buy / 100:
            signal = "พิจารณาซื้อ"
        curve, trades = simulate(test, buy / 100, sell / 100, (fee + slippage) / 100)
        latest = frame.iloc[-1]
        closed_at = latest.timestamp + pd.Timedelta(hours=1)
        now = pd.Timestamp.now(tz="UTC")
        if not uploaded and closed_at != now.floor("h"):
            raise MarketUnavailable
        refresh = int((now.ceil("h") - now).total_seconds()) + 45
        price_data = frame.tail(168)
        return render_template(
            "dashboard.html", buy=buy, sell=sell, fee=fee, slippage=slippage,
            holding=holding, source=source, live=not uploaded, signal=signal, score=score,
            refresh=refresh, timestamp=closed_at.strftime("%d %b %Y %H:%M UTC"),
            price=latest.close, trades=trades, result=curve.iloc[-1] - 1,
            change=latest.return_24h, prices=price_data["close"].tolist(),
            price_dates=(price_data["timestamp"] + pd.Timedelta(hours=1)).dt.strftime("%d %b %H:%M UTC").tolist(),
            curves=curve.values.T.tolist(),
            refresh_url=url_for("dashboard", buy=buy, sell=sell, fee=fee, slippage=slippage,
                                **({"holding": "on"} if holding else {})),
        )
    except MarketUnavailable:
        error_message, status = market_error, 503
    except (ValueError, KeyError) as error:
        error_message, status = str(error), 400
    return render_template(
        "dashboard.html", error=error_message, buy=buy, sell=sell, fee=fee,
        slippage=slippage, holding=holding,
    ), status
