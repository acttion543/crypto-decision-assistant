import numpy as np
import pandas as pd
try:
    from xgboost import DMatrix, XGBClassifier
except ModuleNotFoundError as error:
    if error.name != "xgboost":
        raise
    from sklearn.ensemble import HistGradientBoostingClassifier

    XGBClassifier = None

FEATURES = ["return_short", "return_medium", "return_long", "volatility", "volume_ratio"]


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


def prepare(data, daily=False):
    frame = data[["timestamp", "open", "close", "volume"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame.sort_values("timestamp", inplace=True)
    minimum = 400 if daily else 1000
    if len(frame) < minimum or frame["timestamp"].isna().any():
        raise ValueError(f"ข้อมูลราคาต้องมีอย่างน้อย {minimum:,} แถว")
    if frame["timestamp"].duplicated().any():
        raise ValueError("พบเวลาเปิดแท่งซ้ำ")
    if daily and frame["timestamp"].dt.normalize().duplicated().any():
        raise ValueError("ข้อมูลหุ้นต้องมีหนึ่งแถวต่อวันซื้อขาย")
    if not daily and not frame["timestamp"].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("เวลาต้องต่อเนื่องทุกชั่วโมงและไม่มีแถวซ้ำ")
    columns = ["open", "close", "volume"]
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[columns]).all().all() or (frame[columns] <= 0).any().any():
        raise ValueError("ราคาและปริมาณซื้อขายต้องเป็นตัวเลขบวก")
    medium, long, horizon = (5, 20, 1) if daily else (6, 24, 24)
    for feature, step in zip(FEATURES[:3], (1, medium, long)):
        frame[feature] = frame["close"].pct_change(step)
    frame["volatility"] = frame["return_short"].rolling(long).std()
    frame["volume_ratio"] = frame["volume"] / frame["volume"].rolling(long).mean()
    frame["entry"] = frame["open"].shift(-1)
    frame["exit"] = frame["open"].shift(-(horizon + 1))
    frame["exit_timestamp"] = frame["timestamp"].shift(-(horizon + 1))
    return frame.dropna(subset=FEATURES).reset_index(drop=True)


def fit(train):
    label = (train["exit"] > train["entry"]).astype(int)
    if label.nunique() < 2:
        raise ValueError("ชุดฝึกต้องมีทั้งช่วงที่ราคาขึ้นและช่วงที่ราคาลงหรือทรงตัว")
    if XGBClassifier is None:
        model = HistGradientBoostingClassifier(
            max_iter=120, max_depth=3, learning_rate=0.04, random_state=42, early_stopping=False,
        )
    else:
        model = XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.04,
            subsample=1.0, tree_method="hist", random_state=42, n_jobs=2,
        )
    return model.fit(train[FEATURES], label)


def chronological_splits(labeled, daily):
    """Non-overlapping forecasts, ending at the most recent known outcome."""
    horizon = 1 if daily else 24
    first = int(len(labeled) * 0.6)
    first += (len(labeled) - 1 - first) % horizon
    # Bound work for long CSV histories. Typical live folds cover 20 or 7 decisions.
    decisions = 20 if daily else 7
    stride = max(decisions, int(np.ceil((len(labeled) - first) / (horizon * 24))))
    for left in range(first, len(labeled), stride * horizon):
        test = labeled.iloc[left:left + stride * horizon:horizon].copy()
        cutoff = test["timestamp"].iloc[0]
        # A prediction is issued after this bar closes. Its open is already known.
        train = labeled.loc[labeled["exit_timestamp"] <= cutoff]
        yield train, test


def predict(data, daily=False, with_factors=False):
    frame = prepare(data, daily=daily)
    labeled = frame.dropna(subset=["exit"])
    predictions = []
    for train, test in chronological_splits(labeled, daily):
        test["score"] = fit(train).predict_proba(test[FEATURES])[:, 1]
        test["prior"] = (train["exit"] > train["entry"]).mean()
        test["momentum"] = test["return_short" if daily else "return_long"] > 0
        predictions.append(test)
    backtest = pd.concat(predictions, ignore_index=True)
    if with_factors:
        score, factors = latest_score(frame, with_factors=True)
        return frame, backtest, score, factors
    return frame, backtest, latest_score(frame)


def latest_score(frame, with_factors=False):
    labeled = frame.dropna(subset=["exit"])
    model = fit(labeled)
    sample = frame.iloc[[-1]][FEATURES]
    score = float(model.predict_proba(sample)[0, 1])
    if not with_factors:
        return score
    if XGBClassifier is None:
        return score, []
    # The last contribution is the model baseline, not an input feature.
    contributions = model.get_booster().predict(DMatrix(sample, nthread=2), pred_contribs=True)[0, :-1]
    factors = sorted(zip(FEATURES, contributions), key=lambda item: abs(item[1]), reverse=True)
    return score, [(name, float(effect)) for name, effect in factors[:3] if abs(effect) > 1e-6]


def evaluate(test, curve):
    up = test["exit"] > test["entry"]
    equity = curve["AI strategy"]
    peak = equity.cummax().clip(lower=1.0)
    return {
        "count": len(test),
        "accuracy": ((test["score"] >= 0.5) == up).mean(),
        "momentum": (test["momentum"] == up).mean(),
        "prior_accuracy": ((test["prior"] >= 0.5) == up).mean(),
        "brier": ((test["score"] - up.astype(float)) ** 2).mean(),
        "prior_brier": ((test["prior"] - up.astype(float)) ** 2).mean(),
        "drawdown": (equity / peak - 1).min(),
    }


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
                         "Cash": 1.0, "timestamp": test["exit_timestamp"]}
                        ).set_index("timestamp"), transitions


