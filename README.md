# StockSage AI — Stock Price Prediction System

A complete stock price prediction system featuring LSTM neural networks and ARIMA time series models, with both a Flask REST API dashboard and a Streamlit interface.

---

## Architecture

```text
stock_predictor/
├── app.py                  # Flask REST API + HTML dashboard
├── streamlit_app.py        # Streamlit dashboard
├── requirements.txt
├── models/
│   ├── lstm_model.py       # NumPy LSTM (no TF required)
│   └── arima_model.py      # Pure-Python ARIMA(p,d,q)
├── utils/
│   └── data_utils.py       # Data generation, indicators, metrics
└── templates/
    └── index.html          # Dark terminal-style dashboard UI
```

### System Architecture Diagram

```mermaid
flowchart TB
    U[User] --> UI[Web Dashboard or Streamlit UI]
    UI --> API[Flask REST API]
    API --> DATA[Data Utilities]
    DATA --> SRC[Generated Price Series / Optional Real Market Data]
    API --> LSTM[LSTM Predictor]
    API --> ARIMA[ARIMA Predictor]
    LSTM --> ENS[Ensemble Forecast]
    ARIMA --> ENS
    ENS --> RESP[Forecast + Metrics + Confidence Intervals]
```

### Prediction Request Sequence

```mermaid
sequenceDiagram
    participant User
    participant UI as Dashboard
    participant API as Flask API
    participant Data as Data Utils
    participant Model as Prediction Model

    User->>UI: Select ticker, model, horizon
    UI->>API: POST /api/predict
    API->>Data: Load historical OHLCV data
    Data-->>API: Prices and indicators
    API->>Model: Train or fit model
    Model-->>API: Forecast + backtest metrics
    API-->>UI: JSON response
    UI-->>User: Render chart and predictions
```

---

## Quick Start

### Flask Dashboard (Primary)
```bash
cd stock_predictor
pip install flask numpy pandas scikit-learn
python app.py
# Open http://localhost:5000
```

### Streamlit Dashboard (Bonus)
```bash
pip install streamlit plotly
streamlit run streamlit_app.py
# Open http://localhost:8501
```

---

## Models

### LSTM (Long Short-Term Memory)
- **Implementation**: Pure NumPy — no TensorFlow/PyTorch dependency
- **Architecture**: Input → LSTM Cell (32 hidden units) → Dense Output
- **Gates**: Forget, Input, Output, Cell with Sigmoid/Tanh activations
- **Training**: SGD with finite-difference gradient estimation
- **Sequence length**: 20 time steps
- **Use case**: Captures complex non-linear patterns

### ARIMA (AutoRegressive Integrated Moving Average)
- **Order**: ARIMA(3, 1, 2) — tunable via API
- **AR(3)**: Autoregressive with 3 lags
- **I(1)**: First-order differencing for stationarity
- **MA(2)**: Moving average on 2 residual lags
- **Estimation**: Ordinary Least Squares (numpy.linalg.lstsq)
- **Use case**: Strong on linear trends and seasonality

### Ensemble
- Combines ARIMA + LSTM with equal weighting (0.5 / 0.5)
- 95% confidence intervals via residual standard deviation

---

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Dashboard UI |
| GET | `/api/stocks` | All tickers with live prices |
| GET | `/api/data/<ticker>` | OHLCV + technical indicators |
| POST | `/api/predict` | Run LSTM/ARIMA/Ensemble forecast |
| POST | `/api/compare` | Side-by-side model backtest |

### Predict Request Body
```json
{
  "ticker": "AAPL",
  "model": "lstm",       // "arima" | "lstm" | "ensemble"
  "n_days": 30
}
```

### Predict Response
```json
{
  "ticker": "AAPL",
  "model": { "type": "LSTM", "hidden_size": 32, ... },
  "forecast": {
    "dates": ["2025-01-01", ...],
    "values": [152.3, ...],
    "upper_ci": [158.1, ...],
    "lower_ci": [146.5, ...]
  },
  "metrics": {
    "MAE": 4.23,
    "RMSE": 5.91,
    "MAPE": 2.84,
    "DirectionalAccuracy": 57.4
  },
  "elapsed_seconds": 3.14
}
```

---

## Technical Indicators

- **SMA 20 / SMA 50**: Simple Moving Averages
- **EMA 12 / 26**: Exponential Moving Averages
- **RSI (14)**: Relative Strength Index
- **MACD + Signal**: Moving Average Convergence Divergence
- **Bollinger Bands**: ±2σ around SMA20

---

## Live Data Integration (Optional)

To use real market data instead of synthetic data, install yfinance:
```bash
pip install yfinance
```
Then in `utils/data_utils.py`, replace `generate_stock_data()` with:
```python
import yfinance as yf
def get_real_data(ticker, period="2y"):
    df = yf.download(ticker, period=period)
    return df["Close"].dropna().values
```

---

## Performance Metrics

| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error in $ |
| RMSE | Root Mean Squared Error |
| MAPE | Mean Absolute Percentage Error |
| Directional Accuracy | % of correct up/down predictions |

---

## Extending the System

1. **Add real data**: Swap `generate_stock_data` for `yfinance.download`
2. **Tune ARIMA**: Change `p,d,q` via POST body or auto-select with AIC
3. **Deep LSTM**: Stack multiple LSTM cells for more complex patterns
4. **More models**: Add Prophet, XGBoost, or Transformer models
5. **Alerts**: Add email/SMS alerts when forecast crosses a threshold
