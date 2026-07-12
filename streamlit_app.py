"""
Streamlit dashboard for Stock Price Prediction.
Run with: streamlit run streamlit_app.py
Requires: pip install streamlit plotly
"""

try:
    import streamlit as st
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import numpy as np
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from models.lstm_model import LSTMPredictor
    from models.arima_model import ARIMA
    from utils.data_utils import generate_stock_data, compute_indicators, compute_metrics, STOCK_PROFILES
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install streamlit plotly")
    raise


# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StockSage AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: #0f1117; color: #e0e0e0; }
    .metric-card {
        background: #1a1d2e;
        border: 1px solid #2d3561;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: bold; color: #00d2ff; }
    .metric-label { color: #888; font-size: 0.85rem; }
    .positive { color: #00ff88 !important; }
    .negative { color: #ff4444 !important; }
    h1 { color: #00d2ff; }
    .stButton>button {
        background: linear-gradient(135deg, #00d2ff, #0055ff);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
    }
    .stSelectbox label, .stSlider label { color: #aaa; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 📈 StockSage AI")
    st.markdown("---")

    ticker = st.selectbox(
        "Select Stock",
        list(STOCK_PROFILES.keys()),
        format_func=lambda t: f"{t} — {STOCK_PROFILES[t]['name']}"
    )

    model_choice = st.selectbox(
        "Prediction Model",
        ["ARIMA", "LSTM", "Ensemble"],
        help="ARIMA: classical time series | LSTM: deep learning | Ensemble: combined"
    )

    n_days = st.slider("Forecast Horizon (days)", 7, 90, 30)
    history_days = st.slider("History to Display (days)", 60, 500, 180)

    st.markdown("---")
    st.markdown("### Model Parameters")
    if model_choice == "ARIMA":
        ar_p = st.number_input("AR order (p)", 1, 5, 3)
        diff_d = st.number_input("Differencing (d)", 0, 2, 1)
        ma_q = st.number_input("MA order (q)", 0, 5, 2)
    elif model_choice == "LSTM":
        hidden = st.number_input("Hidden units", 16, 128, 32, step=16)
        seq_len = st.number_input("Sequence length", 5, 60, 20)
        epochs = st.number_input("Training epochs", 20, 200, 60, step=20)

    run_btn = st.button("🚀 Run Prediction", use_container_width=True)
    compare_btn = st.button("⚖️ Compare Models", use_container_width=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data(ticker):
    return generate_stock_data(ticker, days=500)

data = load_data(ticker)
prices = np.array(data["close"])
indicators = compute_indicators(data)
closes_display = prices[-history_days:]
dates_display = data["dates"][-history_days:]


# ─── Header ───────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
current = prices[-1]
prev = prices[-2]
chg = current - prev
chg_pct = chg / prev * 100
clr = "positive" if chg > 0 else "negative"
arrow = "▲" if chg > 0 else "▼"

with col1:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>{ticker}</div>
        <div class='metric-value'>${current:.2f}</div>
        <div class='{clr}'>{arrow} {abs(chg):.2f} ({abs(chg_pct):.2f}%)</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>52-Week High</div>
        <div class='metric-value'>${max(prices[-252:]):.2f}</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>52-Week Low</div>
        <div class='metric-value'>${min(prices[-252:]):.2f}</div>
    </div>""", unsafe_allow_html=True)

with col4:
    vol_arr = np.array(indicators["rsi"])
    rsi_val = next((v for v in reversed(vol_arr) if v is not None), 50)
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>RSI (14)</div>
        <div class='metric-value'>{rsi_val:.1f}</div>
    </div>""", unsafe_allow_html=True)

with col5:
    avg_vol = int(np.mean(data["volume"][-20:]))
    st.markdown(f"""<div class='metric-card'>
        <div class='metric-label'>Avg Volume (20d)</div>
        <div class='metric-value'>{avg_vol/1e6:.1f}M</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─── Price Chart ──────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Price Chart", "📉 Technical Indicators", "🔬 Model Analysis"])

with tab1:
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.75, 0.25],
        shared_xaxes=True,
        vertical_spacing=0.05
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=dates_display,
        open=[round(v, 2) for v in data["open"][-history_days:]],
        high=[round(v, 2) for v in data["high"][-history_days:]],
        low=[round(v, 2) for v in data["low"][-history_days:]],
        close=closes_display.tolist(),
        name="OHLC",
        increasing_line_color="#00ff88",
        decreasing_line_color="#ff4444",
    ), row=1, col=1)

    # SMA lines
    sma20 = indicators["sma20"][-history_days:]
    sma50 = indicators["sma50"][-history_days:]
    fig.add_trace(go.Scatter(x=dates_display, y=sma20, name="SMA 20",
                             line=dict(color="#00d2ff", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates_display, y=sma50, name="SMA 50",
                             line=dict(color="#ff9900", width=1.5, dash="dash")), row=1, col=1)

    # Bollinger Bands
    bb_upper = indicators["bb_upper"][-history_days:]
    bb_lower = indicators["bb_lower"][-history_days:]
    fig.add_trace(go.Scatter(x=dates_display, y=bb_upper, name="BB Upper",
                             line=dict(color="rgba(120,80,255,0.5)", width=1),
                             fill=None), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates_display, y=bb_lower, name="BB Lower",
                             line=dict(color="rgba(120,80,255,0.5)", width=1),
                             fill="tonexty",
                             fillcolor="rgba(120,80,255,0.05)"), row=1, col=1)

    # Volume bars
    vol_colors = ["#00ff88" if data["close"][-(history_days)+i] >= data["open"][-(history_days)+i]
                  else "#ff4444" for i in range(len(dates_display))]
    fig.add_trace(go.Bar(x=dates_display, y=data["volume"][-history_days:],
                         marker_color=vol_colors, name="Volume", opacity=0.7), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        height=600,
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0.5)"),
        margin=dict(t=20)
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)

    rsi_vals = indicators["rsi"][-history_days:]
    fig2.add_trace(go.Scatter(x=dates_display, y=rsi_vals, name="RSI",
                              line=dict(color="#ff9900", width=2)), row=1, col=1)
    fig2.add_hline(y=70, line_dash="dash", line_color="red", row=1, col=1)
    fig2.add_hline(y=30, line_dash="dash", line_color="green", row=1, col=1)

    macd_vals = indicators["macd"][-history_days:]
    sig_vals = indicators["macd_signal"][-history_days:]
    hist_vals = [m - s if m is not None and s is not None else None
                 for m, s in zip(macd_vals, sig_vals)]
    fig2.add_trace(go.Bar(x=dates_display, y=hist_vals, name="MACD Hist",
                          marker_color=["#00ff88" if (v or 0) > 0 else "#ff4444" for v in hist_vals]), row=2, col=1)
    fig2.add_trace(go.Scatter(x=dates_display, y=macd_vals, name="MACD",
                              line=dict(color="#00d2ff", width=1.5)), row=2, col=1)
    fig2.add_trace(go.Scatter(x=dates_display, y=sig_vals, name="Signal",
                              line=dict(color="#ff9900", width=1.5, dash="dash")), row=2, col=1)

    fig2.update_layout(template="plotly_dark", paper_bgcolor="#0f1117",
                       plot_bgcolor="#0f1117", height=500)
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.markdown("### Model Architecture")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**LSTM Architecture:**
- Input → Sequence window (20 steps)
- LSTM Cell (32 hidden units)
- Sigmoid + Tanh gate activations
- Dense output layer (1 unit)
- Optimizer: SGD with lr=0.002
- Loss: Mean Squared Error
        """)
    with c2:
        st.markdown("""
**ARIMA Architecture:**
- AR(3): 3 autoregressive lags
- I(1): first-order differencing
- MA(2): 2 moving-average terms
- Estimation: OLS via `lstsq`
- Residuals: iterative refinement
- Forecasting: recursive rollout
        """)


# ─── Prediction ───────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner(f"Training {model_choice} model on {ticker}..."):
        try:
            if model_choice == "ARIMA":
                model = ARIMA(p=ar_p, d=diff_d, q=ma_q)
                model.fit(prices)
                forecast = model.predict(n_forecast=n_days)
                bt_preds, bt_actual = model.backtest(prices, test_size=60)
                metrics = compute_metrics(bt_actual, bt_preds)
                label = f"ARIMA({ar_p},{diff_d},{ma_q})"

            elif model_choice == "LSTM":
                model = LSTMPredictor(hidden_size=int(hidden), seq_len=int(seq_len))
                model.train(prices, epochs=int(epochs), lr=0.002)
                forecast = model.predict(prices, n_future=n_days)
                bt_preds, bt_actual = model.backtest(prices)
                metrics = compute_metrics(bt_actual[-60:], bt_preds[-60:])
                label = f"LSTM(h={hidden}, seq={seq_len})"

            else:  # Ensemble
                m1 = ARIMA(p=3, d=1, q=2)
                m1.fit(prices)
                fc1 = m1.predict(n_forecast=n_days)
                m2 = LSTMPredictor(hidden_size=32, seq_len=20)
                m2.train(prices, epochs=50, lr=0.002)
                fc2 = m2.predict(prices, n_future=n_days)
                forecast = (fc1 + fc2) / 2
                bt_preds = (m1.backtest(prices, test_size=60)[0] +
                            m2.backtest(prices)[0][-60:]) / 2
                bt_actual = m1.backtest(prices, test_size=60)[1]
                metrics = compute_metrics(bt_actual, bt_preds)
                label = "Ensemble"

            from datetime import datetime, timedelta
            last = datetime.strptime(data["dates"][-1], "%Y-%m-%d")
            fc_dates = [(last + timedelta(days=i+1)).strftime("%Y-%m-%d")
                        for i in range(n_days)]
            residual_std = float(np.std(np.diff(prices[-60:])))
            ci_mult = np.linspace(1.0, 1.6, n_days)
            upper_ci = forecast + residual_std * ci_mult * 1.96
            lower_ci = forecast - residual_std * ci_mult * 1.96

            st.success(f"✅ {label} trained and forecast generated!")

            # Metrics
            m1c, m2c, m3c, m4c = st.columns(4)
            m1c.metric("MAE", f"${metrics['MAE']:.2f}")
            m2c.metric("RMSE", f"${metrics['RMSE']:.2f}")
            m3c.metric("MAPE", f"{metrics['MAPE']:.2f}%")
            m4c.metric("Dir. Accuracy", f"{metrics['DirectionalAccuracy']:.1f}%")

            # Forecast chart
            fig3 = go.Figure()
            tail_dates = data["dates"][-90:]
            tail_prices = prices[-90:]
            fig3.add_trace(go.Scatter(x=tail_dates, y=tail_prices.tolist(),
                                      name="Historical", line=dict(color="#00d2ff", width=2)))
            fig3.add_trace(go.Scatter(
                x=fc_dates + fc_dates[::-1],
                y=upper_ci.tolist() + lower_ci.tolist()[::-1],
                fill="toself", fillcolor="rgba(0,200,255,0.1)",
                line=dict(color="rgba(0,0,0,0)"), name="95% CI"
            ))
            fig3.add_trace(go.Scatter(x=fc_dates, y=forecast.tolist(),
                                      name=f"{label} Forecast",
                                      line=dict(color="#ff9900", width=2.5, dash="dot")))
            fig3.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0f1117",
                plot_bgcolor="#0f1117",
                title=f"{ticker} — {n_days}-Day Forecast",
                height=450
            )
            st.plotly_chart(fig3, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ─── Model Comparison ─────────────────────────────────────────────────────────
if compare_btn:
    with st.spinner("Running backtest comparison..."):
        try:
            arima = ARIMA(p=3, d=1, q=2)
            arima_preds, arima_actual = arima.backtest(prices, test_size=60)
            arima_metrics = compute_metrics(arima_actual, arima_preds)

            lstm = LSTMPredictor(hidden_size=32, seq_len=20)
            lstm.train(prices, epochs=50, lr=0.002)
            lstm_preds, lstm_actual = lstm.backtest(prices)
            lstm_metrics = compute_metrics(lstm_actual[-60:], lstm_preds[-60:])

            st.markdown("### 📊 Model Comparison (60-day Backtest)")
            df_data = {
                "Metric": ["MAE", "RMSE", "MAPE (%)", "Directional Acc. (%)"],
                "ARIMA(3,1,2)": [arima_metrics["MAE"], arima_metrics["RMSE"],
                                  arima_metrics["MAPE"], arima_metrics["DirectionalAccuracy"]],
                "LSTM(32)": [lstm_metrics["MAE"], lstm_metrics["RMSE"],
                              lstm_metrics["MAPE"], lstm_metrics["DirectionalAccuracy"]],
            }

            c1, c2 = st.columns(2)
            with c1:
                for k, v in zip(df_data["Metric"], df_data["ARIMA(3,1,2)"]):
                    st.metric(f"ARIMA — {k}", v)
            with c2:
                for k, v in zip(df_data["Metric"], df_data["LSTM(32)"]):
                    st.metric(f"LSTM — {k}", v)

            # Comparison chart
            dates60 = data["dates"][-60:]
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=dates60, y=arima_actual.tolist(), name="Actual",
                                      line=dict(color="#00d2ff", width=2)))
            fig4.add_trace(go.Scatter(x=dates60, y=arima_preds.tolist(), name="ARIMA",
                                      line=dict(color="#ff9900", width=1.5, dash="dash")))
            fig4.add_trace(go.Scatter(x=dates60, y=lstm_preds[-60:].tolist(), name="LSTM",
                                      line=dict(color="#00ff88", width=1.5, dash="dot")))
            fig4.update_layout(template="plotly_dark", paper_bgcolor="#0f1117",
                               plot_bgcolor="#0f1117", height=400,
                               title="Backtest: ARIMA vs LSTM vs Actual")
            st.plotly_chart(fig4, use_container_width=True)

        except Exception as e:
            st.error(f"Comparison failed: {e}")
