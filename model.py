import numpy as np
import pandas as pd
try:
    from xgboost import XGBClassifier
except ModuleNotFoundError as error:
    if error.name != "xgboost":
        raise
    from sklearn.ensemble import HistGradientBoostingClassifier

    XGBClassifier = None

HORIZON = 24
FEATURES = ["return_1h", "return_6h", "return_24h", "volatility", "volume_ratio"]


def demo_data():
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2025-01-01", periods=2500, freq="h", tz="UTC")
    close = 60000 * np.exp(np.cumsum(rng.normal(0, 0.004, len(timestamps))))
    return pd.DataFrame({
        "timestamp": timestamps,
        "open": np.r_[close[0], close[:-1]],
        "close": close,
        "volume": rng.lognormal(6, 0.5, len(timestamps)),
    })


def prepare(data):
    frame = data[["timestamp", "open", "close", "volume"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame.sort_values("timestamp", inplace=True)
    if len(frame) < 1000 or frame["timestamp"].isna().any():
        raise ValueError("ต้องมีข้อมูลรายชั่วโมงอย่างน้อย 1,000 แถว")
    if not frame["timestamp"].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("เวลาต้องต่อเนื่องทุกชั่วโมงและไม่มีแถวซ้ำ")
    columns = ["open", "close", "volume"]
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[columns]).all().all() or (frame[columns] <= 0).any().any():
        raise ValueError("ราคาและปริมาณซื้อขายต้องเป็นตัวเลขบวก")
    for step in (1, 6, 24):
        frame[f"return_{step}h"] = frame["close"].pct_change(step)
    frame["volatility"] = frame["return_1h"].rolling(24).std()
    frame["volume_ratio"] = frame["volume"] / frame["volume"].rolling(24).mean()
    frame["entry"] = frame["open"].shift(-1)
    frame["exit"] = frame["open"].shift(-(HORIZON + 1))
    return frame.dropna(subset=FEATURES).reset_index(drop=True)


def fit(train):
    label = (train["exit"] > train["entry"]).astype(int)
    if label.nunique() < 2:
        raise ValueError("ชุดฝึกต้องมีทั้งช่วงที่ราคาขึ้นและช่วงที่ราคาลงหรือทรงตัว")
    if XGBClassifier is None:
        model = HistGradientBoostingClassifier(
            max_iter=120, max_depth=3, learning_rate=0.04, random_state=42,
        )
    else:
        model = XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.04,
            subsample=0.9, random_state=42, n_jobs=2,
        )
    return model.fit(train[FEATURES], label)


def predict(data):
    frame = prepare(data)
    labeled = frame.dropna(subset=["exit"])
    start = int(len(labeled) * 0.6)
    # Refit weekly. Each signal is evaluated over a distinct 24-hour window.
    predictions = []
    for left in range(start, len(labeled), 7 * HORIZON):
        test = labeled.iloc[left:left + 7 * HORIZON:HORIZON].copy()
        train = labeled.iloc[:left - HORIZON - 1]
        test["score"] = fit(train).predict_proba(test[FEATURES])[:, 1]
        predictions.append(test)
    latest = frame.iloc[[-1]]
    latest_score = fit(labeled).predict_proba(latest[FEATURES])[0, 1]
    return frame, pd.concat(predictions, ignore_index=True), float(latest_score)


def simulate(test, buy, sell, cost):
    holding = False
    equity = 1.0
    values = []
    transitions = 0
    for row in test.itertuples():
        before = holding
        if row.score >= buy:
            holding = True
        elif row.score <= sell:
            holding = False
        if before != holding:
            equity *= 1 - cost
            transitions += 1
        if holding:
            equity *= row.exit / row.entry
        values.append(equity)
    if holding:
        values[-1] *= 1 - cost
        transitions += 1
    baseline = test["exit"] / test["entry"].iloc[0] * (1 - cost)
    baseline.iloc[-1] *= 1 - cost
    return pd.DataFrame({"AI strategy": values, "Buy & hold": baseline,
                         "Cash": 1.0, "timestamp": test["timestamp"] + pd.Timedelta(hours=25)}
                        ).set_index("timestamp"), transitions


