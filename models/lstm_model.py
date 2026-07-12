"""
Numpy-based LSTM implementation for stock price prediction.
No external ML frameworks required.
"""
import numpy as np


class LSTMCell:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        scale = np.sqrt(2.0 / (input_size + hidden_size))

        # Gate weights: [input_gate, forget_gate, output_gate, cell_gate]
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size) * scale
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size) * scale
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size) * scale
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size) * scale

        self.bf = np.ones((hidden_size, 1))   # bias forget gate = 1 (good init)
        self.bi = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))
        self.bc = np.zeros((hidden_size, 1))

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def tanh(self, x):
        return np.tanh(np.clip(x, -500, 500))

    def forward(self, x, h_prev, c_prev):
        combined = np.vstack([x, h_prev])
        f = self.sigmoid(self.Wf @ combined + self.bf)
        i = self.sigmoid(self.Wi @ combined + self.bi)
        o = self.sigmoid(self.Wo @ combined + self.bo)
        c_tilde = self.tanh(self.Wc @ combined + self.bc)
        c = f * c_prev + i * c_tilde
        h = o * self.tanh(c)
        return h, c


class LSTMPredictor:
    def __init__(self, input_size=1, hidden_size=32, output_size=1, seq_len=20):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.seq_len = seq_len
        self.is_trained = False
        self.train_history = []

        np.random.seed(42)
        self.lstm = LSTMCell(input_size, hidden_size)
        # Output layer
        self.Wy = np.random.randn(output_size, hidden_size) * 0.01
        self.by = np.zeros((output_size, 1))

        self.mean = 0.0
        self.std = 1.0

    def _normalize(self, data):
        self.mean = np.mean(data)
        self.std = np.std(data) + 1e-8
        return (data - self.mean) / self.std

    def _denormalize(self, data):
        return data * self.std + self.mean

    def _create_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.seq_len):
            X.append(data[i:i + self.seq_len])
            y.append(data[i + self.seq_len])
        return np.array(X), np.array(y)

    def _forward_pass(self, sequence):
        h = np.zeros((self.hidden_size, 1))
        c = np.zeros((self.hidden_size, 1))
        for t in range(len(sequence)):
            x = np.array([[sequence[t]]])
            h, c = self.lstm.forward(x, h, c)
        y_pred = self.Wy @ h + self.by
        return y_pred[0][0], h

    def train(self, prices, epochs=100, lr=0.001):
        norm_data = self._normalize(prices)
        X, y = self._create_sequences(norm_data)
        self.train_history = []

        for epoch in range(epochs):
            total_loss = 0.0
            indices = np.random.permutation(len(X))

            for idx in indices[:min(50, len(indices))]:  # mini-batch
                pred, _ = self._forward_pass(X[idx])
                loss = (pred - y[idx]) ** 2
                total_loss += loss

                # Gradient via finite differences (simple but works)
                eps = 1e-4
                grad_Wy = np.zeros_like(self.Wy)
                for i in range(self.Wy.shape[0]):
                    for j in range(self.Wy.shape[1]):
                        self.Wy[i, j] += eps
                        p_plus, _ = self._forward_pass(X[idx])
                        self.Wy[i, j] -= 2 * eps
                        p_minus, _ = self._forward_pass(X[idx])
                        self.Wy[i, j] += eps
                        grad_Wy[i, j] = (p_plus - p_minus) / (2 * eps)

                self.Wy -= lr * grad_Wy * 2 * (pred - y[idx])

            avg_loss = total_loss / min(50, len(indices))
            self.train_history.append(float(avg_loss))

            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f}")

        self.is_trained = True
        return self.train_history

    def predict(self, prices, n_future=30):
        norm_data = self._normalize(prices)
        preds_norm = []
        window = list(norm_data[-self.seq_len:])

        for _ in range(n_future):
            pred, _ = self._forward_pass(np.array(window))
            preds_norm.append(pred)
            window.append(pred)
            window.pop(0)

        return self._denormalize(np.array(preds_norm))

    def backtest(self, prices):
        """Generate in-sample predictions for evaluation."""
        norm_data = self._normalize(prices)
        X, y_true = self._create_sequences(norm_data)
        preds = []

        for i in range(len(X)):
            pred, _ = self._forward_pass(X[i])
            preds.append(pred)

        preds_denorm = self._denormalize(np.array(preds))
        y_true_denorm = self._denormalize(y_true)
        return preds_denorm, y_true_denorm
