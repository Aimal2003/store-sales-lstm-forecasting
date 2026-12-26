"""
Pure-NumPy Long Short-Term Memory (LSTM) Network for Time-Series Forecasting.
Implements exact 4-gate LSTM cells (forget, input, candidate, output),
optional 2-layer stacking with dropout, Backpropagation Through Time (BPTT),
gradient clipping, Adam optimizer, and a leak-free MinMaxScaler.
"""
import numpy as np


class TrainOnlyMinMaxScaler:
    """Scales values to [0, 1] using min/max fitted strictly on training data."""

    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit(self, arr: np.ndarray):
        arr = np.asarray(arr, dtype=np.float64)
        self.min_ = float(np.min(arr))
        self.max_ = float(np.max(arr))
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float64)
        denom = (self.max_ - self.min_) if (self.max_ - self.min_) > 1e-12 else 1.0
        return (arr - self.min_) / denom

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float64)
        denom = (self.max_ - self.min_) if (self.max_ - self.min_) > 1e-12 else 1.0
        return arr * denom + self.min_


def _sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


class LSTMLayer:
    """Single LSTM layer supporting forward pass and full BPTT."""

    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        concat_dim = input_dim + hidden_dim
        scale = np.sqrt(2.0 / (concat_dim + hidden_dim))
        # Combined gate weights [f, i, g, o] of shape (4*H, D+H)
        self.W = rng.normal(0.0, scale, size=(4 * hidden_dim, concat_dim))
        self.b = np.zeros((4 * hidden_dim, 1))
        # Initialize forget gate bias to +1.0 for better long-term memory flow
        self.b[:hidden_dim] = 1.0

    def forward(self, x_seq: np.ndarray):
        """
        x_seq: shape (B, T, D)
        Returns h_seq: (B, T, H) and cache for BPTT.
        """
        B, T, _ = x_seq.shape
        H = self.hidden_dim
        h_prev = np.zeros((B, H))
        c_prev = np.zeros((B, H))
        h_list = []
        cache = []

        for t in range(T):
            x_t = x_seq[:, t, :]                     # (B, D)
            z_t = np.concatenate([x_t, h_prev], axis=1)  # (B, D+H)
            gates = z_t @ self.W.T + self.b.T        # (B, 4H)
            f_t = _sigmoid(gates[:, 0:H])
            i_t = _sigmoid(gates[:, H:2*H])
            g_t = np.tanh(gates[:, 2*H:3*H])
            o_t = _sigmoid(gates[:, 3*H:4*H])

            c_t = f_t * c_prev + i_t * g_t
            tanh_c = np.tanh(c_t)
            h_t = o_t * tanh_c

            h_list.append(h_t)
            cache.append((z_t, f_t, i_t, g_t, o_t, c_prev, c_t, tanh_c))
            h_prev, c_prev = h_t, c_t

        h_seq = np.stack(h_list, axis=1)  # (B, T, H)
        return h_seq, cache

    def backward(self, dh_seq: np.ndarray, cache):
        """
        dh_seq: gradient wrt h_seq, shape (B, T, H)
        Returns dx_seq: (B, T, D), dW, db.
        """
        B, T, H = dh_seq.shape
        D = self.input_dim
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dx_seq = np.zeros((B, T, D))

        dh_next = np.zeros((B, H))
        dc_next = np.zeros((B, H))

        for t in reversed(range(T)):
            z_t, f_t, i_t, g_t, o_t, c_prev, c_t, tanh_c = cache[t]
            dh = dh_seq[:, t, :] + dh_next

            do = dh * tanh_c
            dc = dh * o_t * (1.0 - tanh_c ** 2) + dc_next
            df = dc * c_prev
            di = dc * g_t
            dg = dc * i_t

            df_raw = df * f_t * (1.0 - f_t)
            di_raw = di * i_t * (1.0 - i_t)
            dg_raw = dg * (1.0 - g_t ** 2)
            do_raw = do * o_t * (1.0 - o_t)

            dgates = np.concatenate([df_raw, di_raw, dg_raw, do_raw], axis=1)  # (B, 4H)
            dW += dgates.T @ z_t
            db += np.sum(dgates, axis=0, keepdims=True).T

            dz = dgates @ self.W  # (B, D+H)
            dx_seq[:, t, :] = dz[:, :D]
            dh_next = dz[:, D:]
            dc_next = dc * f_t

        return dx_seq, dW, db


class LSTMForecaster:
    """1-layer or 2-layer stacked LSTM forecaster with Adam + dropout."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.0, seed: int = 42):
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.dropout = float(dropout)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)

        self.layers: list[LSTMLayer] = []
        in_d = input_dim
        for h_d in self.hidden_dims:
            self.layers.append(LSTMLayer(in_d, h_d, self.rng))
            in_d = h_d

        # Dense output head: (1, last_H)
        self.Wy = self.rng.normal(0.0, np.sqrt(1.0 / in_d), size=(1, in_d))
        self.by = np.zeros((1, 1))

    def _params(self):
        params = []
        for idx, layer in enumerate(self.layers):
            params.append((f"W{idx}", layer.W))
            params.append((f"b{idx}", layer.b))
        params.append(("Wy", self.Wy))
        params.append(("by", self.by))
        return params

    def forward(self, X: np.ndarray, training: bool = False):
        """
        X: (B, T, D)
        Returns y_pred: (B, 1) and caches.
        """
        h = X
        layer_caches = []
        drop_masks = []
        for i, layer in enumerate(self.layers):
            h, cache = layer.forward(h)
            layer_caches.append(cache)
            if training and self.dropout > 0.0 and i < len(self.layers) - 1:
                mask = (self.rng.random(h.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
                h = h * mask
                drop_masks.append(mask)
            else:
                drop_masks.append(None)

        last_h = h[:, -1, :]  # (B, last_H)
        if training and self.dropout > 0.0 and len(self.layers) == 1:
            last_mask = (self.rng.random(last_h.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
            last_h_used = last_h * last_mask
        else:
            last_mask = None
            last_h_used = last_h

        y_pred = last_h_used @ self.Wy.T + self.by.T  # (B, 1)
        return y_pred, (layer_caches, drop_masks, last_h_used, last_mask, h.shape)

    def predict(self, X: np.ndarray) -> np.ndarray:
        y_pred, _ = self.forward(X, training=False)
        return y_pred.ravel()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 120,
        batch_size: int = 16,
        lr: float = 0.005,
        clip_norm: float = 5.0,
    ):
        y_train = y_train.reshape(-1, 1)
        y_val = y_val.reshape(-1, 1)
        n = len(X_train)

        # Adam state
        m = {name: np.zeros_like(p) for name, p in self._params()}
        v = {name: np.zeros_like(p) for name, p in self._params()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        history = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_weights = None

        for epoch in range(1, epochs + 1):
            # Shuffle training sequences (chronological split already fixed before fit)
            perm = self.rng.permutation(n)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            for start in range(0, n, batch_size):
                xb = X_shuf[start:start + batch_size]
                yb = y_shuf[start:start + batch_size]
                B = len(xb)

                y_pred, (layer_caches, drop_masks, last_h_used, last_mask, h_shape) = self.forward(xb, training=True)
                dy = (2.0 / B) * (y_pred - yb)  # MSE gradient (B, 1)

                dWy = dy.T @ last_h_used
                dby = np.sum(dy, axis=0, keepdims=True).T

                dlast_h = dy @ self.Wy  # (B, last_H)
                if last_mask is not None:
                    dlast_h = dlast_h * last_mask

                dh_seq = np.zeros(h_shape)
                dh_seq[:, -1, :] = dlast_h

                grads = {}
                for idx in reversed(range(len(self.layers))):
                    if drop_masks[idx] is not None:
                        dh_seq = dh_seq * drop_masks[idx]
                    dh_seq, dW, db = self.layers[idx].backward(dh_seq, layer_caches[idx])
                    grads[f"W{idx}"] = dW
                    grads[f"b{idx}"] = db
                grads["Wy"] = dWy
                grads["by"] = dby

                # Global norm gradient clipping
                total_norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
                if total_norm > clip_norm:
                    scale = clip_norm / (total_norm + 1e-8)
                    for k in grads:
                        grads[k] *= scale

                step += 1
                for name, p in self._params():
                    g = grads[name]
                    m[name] = beta1 * m[name] + (1.0 - beta1) * g
                    v[name] = beta2 * v[name] + (1.0 - beta2) * (g ** 2)
                    m_hat = m[name] / (1.0 - beta1 ** step)
                    v_hat = v[name] / (1.0 - beta2 ** step)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            tr_pred = self.predict(X_train).reshape(-1, 1)
            va_pred = self.predict(X_val).reshape(-1, 1)
            tr_loss = float(np.mean((tr_pred - y_train) ** 2))
            va_loss = float(np.mean((va_pred - y_val) ** 2))
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)

            if va_loss < best_val:
                best_val = va_loss
                best_weights = {name: p.copy() for name, p in self._params()}

        # Restore best validation checkpoint
        if best_weights is not None:
            for name, p in self._params():
                p[...] = best_weights[name]

        return history

    def save(self, path: str, scaler: TrainOnlyMinMaxScaler, window_size: int, extra: dict | None = None):
        payload = {
            "input_dim": np.array([self.input_dim]),
            "hidden_dims": np.array(self.hidden_dims),
            "dropout": np.array([self.dropout]),
            "window_size": np.array([window_size]),
            "scaler_min": np.array([scaler.min_]),
            "scaler_max": np.array([scaler.max_]),
        }
        for name, p in self._params():
            payload[name] = p
        if extra:
            for k, v in extra.items():
                payload[k] = np.array(v)
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str):
        data = np.load(path, allow_pickle=False)
        input_dim = int(data["input_dim"][0])
        hidden_dims = [int(x) for x in data["hidden_dims"]]
        dropout = float(data["dropout"][0])
        window_size = int(data["window_size"][0])
        model = cls(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
        for name, p in model._params():
            p[...] = data[name]
        scaler = TrainOnlyMinMaxScaler()
        scaler.min_ = float(data["scaler_min"][0])
        scaler.max_ = float(data["scaler_max"][0])
        return model, scaler, window_size
