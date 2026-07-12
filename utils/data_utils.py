"""
Utilities: synthetic stock data generation, technical indicators, metrics.
"""
import numpy as np
import json
from datetime import datetime, timedelta


STOCK_PROFILES = {
    "AAPL": {"start": 150, "drift": 0.0003, "vol": 0.018, "name": "Apple Inc."},
    "GOOGL": {"start": 2800, "drift": 0.0002, "vol": 0.020, "name": "Alphabet Inc."},
    "TSLA": {"start": 250, "drift": 0.0004, "vol": 0.035, "name": "Tesla Inc."},
    "MSFT": {"start": 380, "drift": 0.0003, "vol": 0.015, "name": "Microsoft Corp."},
    "NVDA": {"start": 450, "drift": 0.0006, "vol": 0.040, "name": "NVIDIA Corp."},
    "AMZN": {"start": 3200, "drift": 0.0002, "vol": 0.022, "name": "Amazon.com Inc."},
    "META": {"start": 320, "drift": 0.0003, "vol": 0.028, "name": "Meta Platforms"},
}


def generate_stock_data(ticker="AAPL", days=500, seed=None):
    """Generate realistic synthetic OHLCV stock data using GBM + regime switching."""
    profile = STOCK_PROFILES.get(ticker, STOCK_PROFILES["AAPL"])
    rng = np.random.RandomState(seed or hash(ticker) % (2**31))

    drift = profile["drift"]
    vol = profile["vol"]
    S0 = profile["start"]

    closes = [S0]
    regime = 0  # 0=normal, 1=bull, 2=bear

    for i in range(days - 1):
        # Regime switching
        if rng.rand() < 0.02:
            regime = rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2])

        r_drift = drift
        r_vol = vol
        if regime == 1:
            r_drift += 0.0005
            r_vol *= 0.8
        elif regime == 2:
            r_drift -= 0.0008
            r_vol *= 1.5

        ret = r_drift + r_vol * rng.randn()
        closes.append(closes[-1] * np.exp(ret))

    closes = np.array(closes)

    # Generate OHLV from close
    daily_vol = closes * vol * 0.5
    opens = closes * (1 + rng.randn(days) * 0.003)
    highs = closes + np.abs(rng.randn(days)) * daily_vol
    lows = closes - np.abs(rng.randn(days)) * daily_vol
    volumes = (rng.lognormal(15, 0.5, days) * 1000).astype(int)

    # Dates
    end_date = datetime.today()
    dates = [(end_date - timedelta(days=days - i - 1)).strftime("%Y-%m-%d")
             for i in range(days)]

    return {
        "ticker": ticker,
        "name": profile["name"],
        "dates": dates,
        "open": opens.tolist(),
        "high": highs.tolist(),
        "low": lows.tolist(),
        "close": closes.tolist(),
        "volume": volumes.tolist(),
    }


def compute_indicators(data):
    """Compute SMA, EMA, RSI, Bollinger Bands, MACD."""
    closes = np.array(data["close"])
    n = len(closes)

    def sma(arr, window):
        result = np.full(len(arr), np.nan)
        for i in range(window - 1, len(arr)):
            result[i] = np.mean(arr[i - window + 1:i + 1])
        return result

    def ema(arr, span):
        result = np.full(len(arr), np.nan)
        k = 2.0 / (span + 1)
        result[span - 1] = np.mean(arr[:span])
        for i in range(span, len(arr)):
            result[i] = arr[i] * k + result[i - 1] * (1 - k)
        return result

    def rsi(arr, period=14):
        deltas = np.diff(arr)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.full(len(arr), np.nan)
        avg_loss = np.full(len(arr), np.nan)
        avg_gain[period] = np.mean(gains[:period])
        avg_loss[period] = np.mean(losses[:period])
        for i in range(period + 1, len(arr)):
            avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i - 1]) / period
            avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i - 1]) / period
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))

    sma20 = sma(closes, 20)
    sma50 = sma(closes, 50)
    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    macd = ema12 - ema26
    signal = ema(macd, 9)
    bb_std = np.array([np.std(closes[max(0, i-20):i+1]) if i >= 19 else np.nan for i in range(n)])
    bb_upper = sma20 + 2 * bb_std
    bb_lower = sma20 - 2 * bb_std

    def safe_list(arr):
        return [None if np.isnan(v) else round(float(v), 4) for v in arr]

    return {
        "sma20": safe_list(sma20),
        "sma50": safe_list(sma50),
        "rsi": safe_list(rsi(closes)),
        "macd": safe_list(macd),
        "macd_signal": safe_list(signal),
        "bb_upper": safe_list(bb_upper),
        "bb_lower": safe_list(bb_lower),
    }


def compute_metrics(actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100)
    direction_actual = np.sign(np.diff(actual))
    direction_pred = np.sign(np.diff(predicted))
    dir_acc = float(np.mean(direction_actual == direction_pred) * 100)
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE": round(mape, 3),
        "DirectionalAccuracy": round(dir_acc, 1),
    }
