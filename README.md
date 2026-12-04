# \# Bitcoin Next-Day Direction Prediction
# Bitcoin Next-Day Direction Prediction

Can simple technical features predict whether Bitcoin closes higher tomorrow? This project tests that question with a leak-free pipeline: chronological split, baselines, three models, a backtest with trading fees, SHAP explainability, and a Streamlit demo.

**Short answer: no.** On the test period, none of the models beat simple baselines or buy-and-hold after fees. That is the honest result, and the project is about the method, not a trading signal.

![App screenshot](images/app_screenshot.png)

## Data
- BTC-USD daily OHLCV from Yahoo Finance via `yfinance`, starting 2018-01-01.
- Today's unfinished candle is dropped so the model never sees an incomplete day.
- Target: `1` if the next day's close is higher than today's close, else `0`.

## Features
Only today's and past data are used (no look-ahead): daily return, 3 lagged returns, 5-day and 10-day returns, price-to-SMA ratios (10 and 30 days), 10-day volatility, volume change, high-low range, and 14-day RSI.

## Method
- **Chronological split, not random.** Train: 2018-01-30 to 2025-02-23 (2,582 days). Test: 2025-02-24 to 2026-12-01 (646 days).
- **Baselines:** always predict "up" (49.1% accuracy) and "same direction as today" (49.2%).
- **Models:** Logistic Regression, Random Forest, XGBoost.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.475 | 0.473 | 0.618 | 0.536 | 0.478 |
| Random Forest | 0.481 | 0.472 | 0.483 | 0.477 | 0.485 |
| XGBoost | 0.472 | 0.465 | 0.505 | 0.484 | 0.496 |

All models score at or below the baselines, and ROC-AUC sits around 0.50, which is random guessing.

## Backtest
The XGBoost signal was held for one day at a time (long BTC when it predicts "up", cash otherwise) with a 0.1% fee per trade.

| Strategy | Final value of $1 |
|---|---|
| Buy and hold | $0.64 |
| Model strategy | $0.54 |

The model made 250 trades. Frequent switching on a weak signal lost money to fees on top of the weak predictions.

![Backtest](images/backtest.png)

## Explainability
SHAP shows which features XGBoost relied on most. This describes what the model used, not a real pattern, since the model did not predict accurately.

![SHAP summary](images/shap_summary.png)

## Limitations
- Daily crypto direction is close to a coin flip, so near-random scores are expected.
- One asset (BTC) and one test period, a period in which BTC fell about 36%.
- The backtest ignores slippage, spreads, and taxes, and assumes trading at the close.
- No hyperparameter tuning, to avoid overfitting to the test period.
- Results are not financial advice.

## Project structure
```
notebooks/01_crypto_direction.ipynb   # full analysis
src/features.py                       # feature engineering used by the app
models/                               # saved XGBoost model and feature list
images/                               # charts used in this README
app.py                                # Streamlit demo
```

## Run it locally
```
python -m venv .venv
.venv\Scripts\activate        # Windows (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python -m streamlit run app.py
```

## Tech
Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, yfinance, Streamlit.
# 

## Author

Created by **Syeda Fatima Naqvi** as a portfolio project.

---

## License

This project is available for educational and personal use.

You may modify the project for your own requirements. If you redistribute or significantly modify the project, please provide appropriate attribution.
e
