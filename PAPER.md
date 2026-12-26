# Paper Trading

The dashboard lives at `/paper`. It reports recorded forecasts separately from the retrospective backtest on the main dashboard.

## Local collection

```powershell
python -m pip install -r requirements.txt
python -m flask --app index collect-paper
python -m flask --app index run
```

The local database is `paper.sqlite3` in the current directory. Repeat collection later to evaluate outstanding forecasts. Starting a collector after a gap never retroactively produces forecasts.

## Vercel configuration

Connect a persistent PostgreSQL database through the project's Storage integration. Set `PAPER_DATABASE_URL`, or use the integration's `DATABASE_URL` or `POSTGRES_URL`. Use a TLS-enabled connection string. Set a strong random `CRON_SECRET` in production and redeploy. The application creates its table on the first successful connection. The production collector is scheduled daily at 22:30 UTC. Vercel sends the secret as a bearer token. The collector can also be called manually with the same bearer token for the initial capture.

## Evaluation

- Each asset and signal timestamp has one immutable forecast. The collector stores its recording time, model version, original feed, score, and decision.
- Settlement uses the first eligible open strictly after recording. It closes at the following daily open for stocks or 24 hours after entry for crypto. Only candles from the original feed can settle the forecast. Each collector run evaluates whatever complete bars have become available.
- A score of at least 50% predicts a rise. A score of at least 60% also opens an independent simulated long trade with 1,000 units of its native currency (THB, USD, or USDT) and a 0.15% cost on each side. The simulator assumes fractional sizing. The main dashboard's Thai stock budget estimates use 100 shares per board lot for the listed symbols.
- Profit and loss is realized only and aggregated by native currency. Budget selection and exchange rates from the main dashboard do not affect simulated trades. Accuracy excludes unresolved and expired forecasts.
