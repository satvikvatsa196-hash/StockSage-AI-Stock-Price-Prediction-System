"""
Flask REST API backend for Stock Price Prediction System.
Endpoints:
  GET  /api/stocks          → list available tickers
  GET  /api/data/<ticker>   → OHLCV + indicators
  POST /api/predict         → run LSTM or ARIMA prediction
  POST /api/backtest        → backtest a model
  GET  /                    → serve dashboard HTML
"""
import sys
import os
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, jsonify, request, send_from_directory
from models.lstm_model import LSTMPredictor
from models.arima_model import ARIMA
from utils.data_utils import (
    generate_stock_data, compute_indicators,
    compute_metrics, STOCK_PROFILES
)

app = Flask(__name__, static_folder="static", template_folder="templates")

# ─── In-memory cache ──────────────────────────────────────────────────────────
_stock_cache = {}
_model_cache = {}


def get_stock(ticker):
    if ticker not in _stock_cache:
        _stock_cache[ticker] = generate_stock_data(ticker, days=500)
    return _stock_cache[ticker]


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/api/stocks")
def list_stocks():
    stocks = []
    for ticker, profile in STOCK_PROFILES.items():
        data = get_stock(ticker)
        closes = data["close"]
        change = ((closes[-1] - closes[-2]) / closes[-2]) * 100
        stocks.append({
            "ticker": ticker,
            "name": profile["name"],
            "price": round(closes[-1], 2),
            "change": round(change, 2),
            "change_pct": round(change, 2),
        })
    return jsonify(stocks)


@app.route("/api/data/<ticker>")
def get_data(ticker):
    ticker = ticker.upper()
    if ticker not in STOCK_PROFILES:
        return jsonify({"error": f"Unknown ticker: {ticker}"}), 404

    data = get_stock(ticker)
    indicators = compute_indicators(data)

    return jsonify({
        "ticker": ticker,
        "name": data["name"],
        "dates": data["dates"],
        "open": [round(v, 2) for v in data["open"]],
        "high": [round(v, 2) for v in data["high"]],
        "low": [round(v, 2) for v in data["low"]],
        "close": [round(v, 2) for v in data["close"]],
        "volume": data["volume"],
        "indicators": indicators,
        "current_price": round(data["close"][-1], 2),
        "prev_price": round(data["close"][-2], 2),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json() or {}
    ticker = body.get("ticker", "AAPL").upper()
    model_type = body.get("model", "arima").lower()
    n_days = int(body.get("n_days", 30))

    if ticker not in STOCK_PROFILES:
        return jsonify({"error": f"Unknown ticker: {ticker}"}), 404

    data = get_stock(ticker)
    prices = np.array(data["close"])
    t0 = time.time()

    try:
        if model_type == "lstm":
            model = LSTMPredictor(hidden_size=32, seq_len=20)
            model.train(prices, epochs=60, lr=0.002)
            forecast = model.predict(prices, n_future=n_days)
            # Backtest on last 60 days
            bt_preds, bt_actual = model.backtest(prices)
            metrics = compute_metrics(bt_actual[-60:], bt_preds[-60:])
            model_info = {
                "type": "LSTM",
                "hidden_size": 32,
                "seq_len": 20,
                "epochs": 60,
                "loss_history": model.train_history[::5],
            }

        elif model_type == "arima":
            model = ARIMA(p=3, d=1, q=2)
            model.fit(prices)
            forecast = model.predict(n_forecast=n_days)
            bt_preds, bt_actual = model.backtest(prices, test_size=60)
            metrics = compute_metrics(bt_actual, bt_preds)
            model_info = {
                "type": "ARIMA",
                "order": f"({model.p}, {model.d}, {model.q})",
                "ar_params": [round(v, 5) for v in (model.ar_params or [])],
                "ma_params": [round(v, 5) for v in (model.ma_params or [])],
            }

        elif model_type == "ensemble":
            # Average LSTM + ARIMA
            lstm = LSTMPredictor(hidden_size=32, seq_len=20)
            lstm.train(prices, epochs=50, lr=0.002)
            lstm_fc = lstm.predict(prices, n_future=n_days)

            arima = ARIMA(p=3, d=1, q=2)
            arima.fit(prices)
            arima_fc = arima.predict(n_forecast=n_days)

            forecast = (lstm_fc + arima_fc) / 2

            # Metrics from both
            lstm_bt, lstm_act = lstm.backtest(prices)
            lstm_metrics = compute_metrics(lstm_act[-60:], lstm_bt[-60:])
            arima_bt, arima_act = arima.backtest(prices, test_size=60)
            arima_metrics = compute_metrics(arima_act, arima_bt)

            metrics = {k: round((lstm_metrics[k] + arima_metrics[k]) / 2, 3)
                       for k in lstm_metrics}
            model_info = {
                "type": "Ensemble (LSTM + ARIMA)",
                "components": ["LSTM(32, seq=20)", "ARIMA(3,1,2)"],
                "weighting": "Equal (0.5 / 0.5)",
            }

        else:
            return jsonify({"error": f"Unknown model: {model_type}"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    elapsed = round(time.time() - t0, 2)

    # Build forecast dates
    from datetime import datetime, timedelta
    last_date = datetime.strptime(data["dates"][-1], "%Y-%m-%d")
    forecast_dates = [
        (last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d")
        for i in range(n_days)
    ]

    # Confidence interval (simple ±std of residuals)
    residual_std = float(np.std(np.diff(prices[-60:])))
    ci_mult = np.linspace(1.0, 1.6, n_days)
    upper_ci = (forecast + residual_std * ci_mult * 1.96).tolist()
    lower_ci = (forecast - residual_std * ci_mult * 1.96).tolist()

    return jsonify({
        "ticker": ticker,
        "model": model_info,
        "forecast": {
            "dates": forecast_dates,
            "values": [round(v, 2) for v in forecast.tolist()],
            "upper_ci": [round(v, 2) for v in upper_ci],
            "lower_ci": [round(v, 2) for v in lower_ci],
        },
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "historical_tail": {
            "dates": data["dates"][-60:],
            "values": [round(v, 2) for v in prices[-60:].tolist()],
        }
    })


@app.route("/api/compare", methods=["POST"])
def compare_models():
    """Run both LSTM and ARIMA and return side-by-side metrics."""
    body = request.get_json() or {}
    ticker = body.get("ticker", "AAPL").upper()

    if ticker not in STOCK_PROFILES:
        return jsonify({"error": f"Unknown ticker: {ticker}"}), 404

    data = get_stock(ticker)
    prices = np.array(data["close"])

    results = {}

    # ARIMA
    try:
        arima = ARIMA(p=3, d=1, q=2)
        bt_preds, bt_actual = arima.backtest(prices, test_size=60)
        results["arima"] = {
            "metrics": compute_metrics(bt_actual, bt_preds),
            "backtest_preds": [round(v, 2) for v in bt_preds.tolist()],
            "backtest_actual": [round(v, 2) for v in bt_actual.tolist()],
        }
    except Exception as e:
        results["arima"] = {"error": str(e)}

    # LSTM
    try:
        lstm = LSTMPredictor(hidden_size=32, seq_len=20)
        lstm.train(prices, epochs=50, lr=0.002)
        bt_preds, bt_actual = lstm.backtest(prices)
        results["lstm"] = {
            "metrics": compute_metrics(bt_actual[-60:], bt_preds[-60:]),
            "backtest_preds": [round(v, 2) for v in bt_preds[-60:].tolist()],
            "backtest_actual": [round(v, 2) for v in bt_actual[-60:].tolist()],
        }
    except Exception as e:
        results["lstm"] = {"error": str(e)}

    return jsonify({
        "ticker": ticker,
        "comparison": results,
        "dates": data["dates"][-60:],
    })


if __name__ == "__main__":
    print("🚀  Stock Prediction Server starting on http://localhost:5000")
    app.run(debug=True,use_reloader=False, host="0.0.0.0", port=5000)
