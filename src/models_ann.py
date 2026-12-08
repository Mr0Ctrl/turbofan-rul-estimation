"""Deep learning architectures in PyTorch for turbofan RUL estimation.

Implements:
- CNN1DRegressor: Temporal 1D Convolutional Neural Network.
- BiLSTMRegressor: 2-layer Bidirectional LSTM with dropout.
- NASAAsymmetricLoss: Smooth asymmetric penalty loss for late predictions.
- train_torch_model: Training loop with early stopping and LR scheduling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CNN1DRegressor(nn.Module):
    """Temporal 1D-CNN for sequence-to-point RUL regression."""

    def __init__(self, n_features: int = 14, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=n_features, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=64, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Window, Features) -> Conv1d expects (Batch, Features, Window)
        x = x.transpose(1, 2)
        h = self.features(x)
        return self.head(h).squeeze(-1)


class BiLSTMRegressor(nn.Module):
    """2-layer Bidirectional LSTM for long-range degradation modeling."""

    def __init__(
        self,
        n_features: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Window, Features)
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return self.head(last_step).squeeze(-1)


class NASAAsymmetricLoss(nn.Module):
    """Differentiable NASA asymmetric scoring loss.

    Penalizes late predictions (y_pred > y_true) more heavily than early ones,
    with exponent clamping to keep early-epoch gradients numerically stable.
    """

    def __init__(self, clamp_exp: float = 5.0) -> None:
        super().__init__()
        self.clamp_exp = clamp_exp

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        diff = y_pred - y_true
        early_loss = torch.exp(torch.clamp(-diff / 13.0, max=self.clamp_exp)) - 1.0
        late_loss = torch.exp(torch.clamp(diff / 10.0, max=self.clamp_exp)) - 1.0
        loss = torch.where(diff < 0.0, early_loss, late_loss)
        return loss.mean()


@dataclass
class TorchTrainResult:
    """Container for a trained PyTorch model and training history."""

    name: str
    model: nn.Module
    train_seconds: float
    best_val_loss: float
    epochs_ran: int
    history: dict[str, list[float]]


def count_trainable_params(model: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_torch_model(
    name: str,
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    criterion: nn.Module,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 15,
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
    seed: int = 42,
) -> TorchTrainResult:
    """Train a PyTorch regression model with early stopping on validation loss."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.item() * len(xb)

        train_loss = train_loss_sum / len(X_train)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                val_loss_sum += criterion(preds, yb).item() * len(xb)

        val_loss = val_loss_sum / len(X_val)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    elapsed = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)

    return TorchTrainResult(
        name=name,
        model=model,
        train_seconds=elapsed,
        best_val_loss=best_val_loss,
        epochs_ran=len(history["train_loss"]),
        history=history,
    )


@torch.no_grad()
def predict_torch_model(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int = 256,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run batched inference on 3D numpy windows and return 1D float32 predictions."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=False)
    preds = [model(xb.to(device)).cpu().numpy() for (xb,) in loader]
    return np.concatenate(preds, axis=0).astype(np.float32)
