"""
Pure-numpy ARIMA(p,d,q) implementation for stock price forecasting.
Supports differencing (d), autoregressive (p), and moving-average (q) terms.
"""
import numpy as np


class ARIMA:
    """
    ARIMA(p, d, q) model.
    - p: autoregressive order
    - d: differencing order
    - q: moving average order
    """

    def __init__(self, p=2, d=1, q=2):
        self.p = p
        self.d = d
        self.q = q
        self.ar_params = None
        self.ma_params = None
        self.intercept = 0.0
        self.residuals = None
        self.is_fitted = False
        self.orig_series = None
        self.diff_series = None

    def _difference(self, series, order):
        result = series.copy()
        for _ in range(order):
            result = np.diff(result)
        return result

    def _undifference(self, diffed, orig, order):
        result = diffed.copy()
        for i in range(order - 1, -1, -1):
            last_val = orig[i]
            undiffed = np.zeros(len(result) + 1)
            undiffed[0] = last_val
            for j in range(len(result)):
                undiffed[j + 1] = undiffed[j] + result[j]
            result = undiffed[1:]
        return result

    def _build_design_matrix(self, series, residuals=None):
        n = len(series)
        max_lag = max(self.p, self.q if residuals is not None else 0)
        rows = []

        for t in range(max_lag, n):
            row = [1.0]
            for lag in range(1, self.p + 1):
                row.append(series[t - lag])
            if residuals is not None:
                for lag in range(1, self.q + 1):
                    if t - lag >= 0 and t - lag < len(residuals):
                        row.append(residuals[t - lag])
                    else:
                        row.append(0.0)
            rows.append(row)
        return np.array(rows)

    def fit(self, series):
        self.orig_series = np.array(series, dtype=float)

        # Differencing
        if self.d > 0:
            self.diff_series = self._difference(self.orig_series, self.d)
        else:
            self.diff_series = self.orig_series.copy()

        ds = self.diff_series
        n = len(ds)
        max_lag = max(self.p, self.q)

        if n - max_lag < 5:
            raise ValueError("Time series too short for given ARIMA order.")

        # Step 1: Fit AR part via OLS
        if self.p > 0:
            X_ar = self._build_design_matrix(ds)
            y_ar = ds[max_lag:]
            try:
                coeffs, _, _, _ = np.linalg.lstsq(X_ar, y_ar, rcond=None)
            except Exception:
                coeffs = np.zeros(X_ar.shape[1])

            self.intercept = coeffs[0]
            self.ar_params = coeffs[1:self.p + 1]
        else:
            self.intercept = np.mean(ds)
            self.ar_params = np.array([])

        # Compute residuals from AR fit
        ar_preds = np.zeros(n)
        for t in range(max_lag, n):
            val = self.intercept
            for lag in range(self.p):
                val += self.ar_params[lag] * ds[t - 1 - lag]
            ar_preds[t] = val

        self.residuals = ds.copy()
        self.residuals[max_lag:] = ds[max_lag:] - ar_preds[max_lag:]

        # Step 2: Fit MA part
        if self.q > 0:
            X_ma = np.ones((n - max_lag, 1 + self.q))
            for i, t in enumerate(range(max_lag, n)):
                for lag in range(1, self.q + 1):
                    idx = t - lag
                    if idx >= 0:
                        X_ma[i, lag] = self.residuals[idx]

            y_ma = self.residuals[max_lag:]
            try:
                ma_coeffs, _, _, _ = np.linalg.lstsq(X_ma, y_ma, rcond=None)
                self.ma_params = ma_coeffs[1:]
            except Exception:
                self.ma_params = np.zeros(self.q)
        else:
            self.ma_params = np.array([])

        self.is_fitted = True
        return self

    def predict(self, n_forecast=30):
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        ds = self.diff_series.copy()
        residuals = self.residuals.copy()
        forecasts_diff = []

        for step in range(n_forecast):
            val = self.intercept

            # AR component
            for lag in range(self.p):
                idx = len(ds) - 1 - lag
                if idx >= 0:
                    val += self.ar_params[lag] * ds[idx]

            # MA component
            for lag in range(self.q):
                idx = len(residuals) - 1 - lag
                if idx >= 0:
                    val += self.ma_params[lag] * residuals[idx]

            forecasts_diff.append(val)
            ds = np.append(ds, val)
            residuals = np.append(residuals, 0.0)

        forecasts_diff = np.array(forecasts_diff)

        # Undifference
        if self.d > 0:
            # Build back using last d values from original series
            last_vals = self.orig_series[-(self.d):]
            result = forecasts_diff.copy()
            for order_i in range(self.d):
                undiffed = np.zeros(len(result) + 1)
                undiffed[0] = last_vals[-(order_i + 1)]
                for j in range(len(result)):
                    undiffed[j + 1] = undiffed[j] + result[j]
                result = undiffed[1:]
            return result
        else:
            return forecasts_diff

    def backtest(self, series, test_size=30):
        """Walk-forward backtest."""
        series = np.array(series, dtype=float)
        train = series[:-test_size]
        test = series[-test_size:]
        self.fit(train)
        preds = self.predict(test_size)
        return preds, test

    def metrics(self, actual, predicted):
        actual = np.array(actual)
        predicted = np.array(predicted)
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        mape = np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100
        return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 4)}
