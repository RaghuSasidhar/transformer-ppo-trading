"""
Phase 1 -- Supervised Pretraining (paper Sec. IV-D):
Trains the Transformer encoder + a throwaway forecast head on next-step price
direction prediction (binary cross-entropy), grounding representations in
meaningful market features before RL begins. The forecast head is discarded
after this phase; only the encoder weights carry over into Phase 2.
"""
import numpy as np
import torch
import torch.nn as nn


def build_supervised_windows(feature_matrix: np.ndarray, close_prices: np.ndarray, lookback: int = 30):
    """
    Slides a lookback-window over the series. Label = 1 if price goes up the
    following day, else 0. Returns (X, y) as numpy arrays.
    """
    X, y = [], []
    n = len(feature_matrix)
    for t in range(lookback, n - 1):
        X.append(feature_matrix[t - lookback: t])
        y.append(1.0 if close_prices[t + 1] > close_prices[t] else 0.0)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def pretrain_encoder(encoder, forecast_head, X_train, y_train, X_val, y_val,
                      epochs=50, batch_size=64, lr=3e-4, device="cpu", verbose=True):
    encoder.to(device)
    forecast_head.to(device)
    params = list(encoder.parameters()) + list(forecast_head.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    X_train_t = torch.tensor(X_train, device=device)
    y_train_t = torch.tensor(y_train, device=device)
    X_val_t = torch.tensor(X_val, device=device)
    y_val_t = torch.tensor(y_val, device=device)

    n = len(X_train_t)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        encoder.train()
        forecast_head.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i: i + batch_size]
            xb, yb = X_train_t[idx], y_train_t[idx]
            optimizer.zero_grad()
            context = encoder(xb)
            logits = forecast_head(context)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n

        encoder.eval()
        forecast_head.eval()
        with torch.no_grad():
            val_context = encoder(X_val_t)
            val_logits = forecast_head(val_context)
            val_loss = loss_fn(val_logits, y_val_t).item()
            val_acc = ((torch.sigmoid(val_logits) > 0.5).float() == y_val_t).float().mean().item()

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            print(f"[pretrain] epoch {epoch+1:3d}/{epochs}  train_loss={epoch_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")

    return history
