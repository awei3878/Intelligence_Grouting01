"""Synthetic-data demo for the Intelligence Grouting showcase repository.

Generates a synthetic multivariate sequence (trend + seasonal components +
noise), builds sliding-window samples, trains a small GRU regressor, and
reports RMSE / MAE on a held-out split.

This illustrates the data pipeline and modelling interface only. It is NOT
the research model and uses NO real grouting data.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

SEED = 42
SEQ_LEN = 1000
WINDOW = 24
N_FEATURES = 4


def make_synthetic_sequence(n: int = SEQ_LEN, seed: int = SEED):
    """Return (features, target) with shapes (n, N_FEATURES) and (n,)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 0.002 * t
    seasonal = np.sin(2 * np.pi * t / 50) + 0.5 * np.sin(2 * np.pi * t / 13)
    covariates = rng.normal(size=(n, N_FEATURES - 1))
    target = (
        2.0
        + trend
        + 0.8 * seasonal
        + 0.6 * covariates[:, 0]
        - 0.4 * covariates[:, 1]
        + rng.normal(scale=0.15, size=n)
    )
    features = np.column_stack([seasonal, covariates]).astype(np.float32)
    return features, target.astype(np.float32)


def sliding_windows(features: np.ndarray, target: np.ndarray, window: int):
    xs, ys = [], []
    for i in range(len(target) - window):
        xs.append(features[i : i + window])
        ys.append(target[i + window])
    return np.stack(xs), np.array(ys)


class GRURegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


def main() -> None:
    torch.manual_seed(SEED)
    features, target = make_synthetic_sequence()

    # Standardise using training statistics only.
    split = int(0.8 * len(target))
    mu, sd = features[:split].mean(0), features[:split].std(0) + 1e-8
    features = (features - mu) / sd

    x, y = sliding_windows(features, target, WINDOW)
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    model = GRURegressor(N_FEATURES)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    x_train_t = torch.from_numpy(x_train)
    y_train_t = torch.from_numpy(y_train)
    for epoch in range(60):
        model.train()
        optimiser.zero_grad()
        loss = loss_fn(model(x_train_t), y_train_t)
        loss.backward()
        optimiser.step()
        if (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1:3d}  train MSE {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x_test)).numpy()
    rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
    mae = float(np.mean(np.abs(pred - y_test)))
    # Persistence baseline: predict the last observed target value.
    base = y_test[:-1]
    base_rmse = float(np.sqrt(np.mean((base - y_test[1:]) ** 2)))
    print(f"test RMSE {rmse:.4f}  MAE {mae:.4f}  (persistence RMSE {base_rmse:.4f})")


if __name__ == "__main__":
    main()
