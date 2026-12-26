from functools import lru_cache

import pandas as pd
from flask import Flask, render_template, request

from model import demo_data, predict, simulate

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


@lru_cache(maxsize=1)
def demo_prediction():
    return predict(demo_data())


@app.route("/", methods=["GET", "POST"])
def dashboard():
    buy, sell, fee, slippage = 60.0, 40.0, 0.10, 0.05
    holding = request.form.get("holding") == "on"
    uploaded = request.files.get("data")
    try:
        if request.method == "POST":
            buy, sell, fee, slippage = [
                float(request.form[key]) for key in ("buy", "sell", "fee", "slippage")
            ]
        if not (0 <= sell < buy <= 100 and 0 <= fee <= 10 and 0 <= slippage <= 10):
            raise ValueError("ตรวจสอบเกณฑ์ซื้อขายและต้นทุน")
        if uploaded:
            data = pd.read_csv(uploaded, nrows=10001)
            if len(data) > 10000:
                raise ValueError("รองรับ CSV สูงสุด 10,000 แถว")
            frame, test, score = predict(data)
        else:
            frame, test, score = demo_prediction()
        signal = "ถือ" if holding else "รอ"
        if holding and score <= sell / 100:
            signal = "พิจารณาขาย"
        elif not holding and score >= buy / 100:
            signal = "พิจารณาซื้อ"
        curve, trades = simulate(test, buy / 100, sell / 100, (fee + slippage) / 100)
        latest = frame.iloc[-1]
        return render_template(
            "dashboard.html", buy=buy, sell=sell, fee=fee, slippage=slippage,
            holding=holding, demo=not uploaded, signal=signal, score=score,
            timestamp=latest.timestamp.strftime("%Y-%m-%d %H:%M UTC"),
            price=latest.close, trades=trades, result=curve.iloc[-1] - 1,
            prices=frame["close"].tail(168).tolist(), curves=curve.values.T.tolist(),
        )
    except (ValueError, KeyError) as error:
        return render_template(
            "dashboard.html", error=str(error), buy=buy, sell=sell, fee=fee,
            slippage=slippage, holding=holding,
        ), 400
