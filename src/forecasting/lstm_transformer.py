"""
Bidirectional LSTM-Transformer Temporal Layer
=============================================
Captures "short burst" momentum patterns in NEPSE sectors
(Hydropower, Banking). Combines BiLSTM sequential encoding
with Transformer self-attention for long-range dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader, Dataset


# ═══════════════════════════════════════════════════════════
# Model Architecture
# ═══════════════════════════════════════════════════════════


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for the Transformer branch."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class BiLSTMTransformer(nn.Module):
    """
    Hybrid architecture:
    - BiLSTM encodes local sequential patterns
    - Transformer captures global attention patterns
    - Fusion head outputs directional probability + magnitude
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        nhead: int = 4,
        num_lstm_layers: int = 2,
        num_transformer_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        # ── BiLSTM Branch ────────────────────────────────
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )

        lstm_output_dim = hidden_dim * 2  # bidirectional

        # ── Transformer Branch ───────────────────────────
        self.pos_encoder = PositionalEncoding(lstm_output_dim, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=lstm_output_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )

        # ── Layer Normalization ──────────────────────────
        self.layer_norm = nn.LayerNorm(lstm_output_dim)

        # ── Fusion Head ──────────────────────────────────
        self.direction_head = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # Output: probability of UP direction
        )

        self.magnitude_head = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            direction: (batch, 1) — probability of price going UP
            magnitude: (batch, 1) — predicted return magnitude
        """
        # BiLSTM encoding
        lstm_out, _ = self.bilstm(x)  # (batch, seq, hidden*2)

        # Transformer encoding on LSTM output
        encoded = self.pos_encoder(lstm_out)
        transformer_out = self.transformer(encoded)  # (batch, seq, hidden*2)

        # Layer norm + residual connection
        fused = self.layer_norm(lstm_out + transformer_out)

        # Take the last time step's representation
        last_hidden = fused[:, -1, :]  # (batch, hidden*2)

        direction = self.direction_head(last_hidden)
        magnitude = self.magnitude_head(last_hidden)

        return direction, magnitude


# ═══════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════


class OHLCVDataset(Dataset):
    """
    Sliding window dataset for OHLCV time series.

    Features per timestep: [open, high, low, close, volume, returns, volatility]
    Target: (direction, magnitude) for the next N periods
    """

    def __init__(
        self,
        data: np.ndarray,
        window_size: int = 60,
        forecast_horizon: int = 5,
    ):
        self.data = torch.FloatTensor(data)
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon

    def __len__(self) -> int:
        return len(self.data) - self.window_size - self.forecast_horizon

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Input window
        x = self.data[idx : idx + self.window_size]

        # Target: future close price change
        current_close = self.data[idx + self.window_size - 1, 3]  # close col
        future_close = self.data[idx + self.window_size + self.forecast_horizon - 1, 3]

        returns = (future_close - current_close) / current_close
        direction = torch.FloatTensor([1.0 if returns > 0 else 0.0])
        magnitude = torch.FloatTensor([returns])

        return x, direction, magnitude


# ═══════════════════════════════════════════════════════════
# Training & Prediction Interface
# ═══════════════════════════════════════════════════════════


@dataclass
class LSTMTransformerPrediction:
    """Output of the BiLSTM-Transformer model."""

    direction: float       # 0.0-1.0 probability of UP
    magnitude: float       # Predicted return magnitude
    confidence: float      # Model confidence
    sector: str = ""


class LSTMTransformerPredictor:
    """
    Training and prediction wrapper for the BiLSTM-Transformer.
    Supports sector-specific models for Hydropower and Banking.
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 128,
        window_size: int = 60,
        forecast_horizon: int = 5,
        device: str | None = None,
    ):
        self.input_dim = input_dim
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = BiLSTMTransformer(
            input_dim=input_dim, hidden_dim=hidden_dim
        ).to(self.device)

        self._trained = False
        logger.info(f"🧠 Model initialized on {self.device}")

    # ── Training ─────────────────────────────────────────────

    def train(
        self,
        data: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 1e-3,
        val_split: float = 0.2,
    ) -> dict[str, list[float]]:
        """
        Train the model on OHLCV data.

        Args:
            data: numpy array of shape (T, input_dim)
            epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
            val_split: Validation split ratio

        Returns:
            Dict with "train_loss" and "val_loss" lists
        """
        # Split into train/val
        split_idx = int(len(data) * (1 - val_split))
        train_data = data[:split_idx]
        val_data = data[split_idx:]

        train_ds = OHLCVDataset(train_data, self.window_size, self.forecast_horizon)
        val_ds = OHLCVDataset(val_data, self.window_size, self.forecast_horizon)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        # Optimizer & scheduler
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader)
        )

        dir_criterion = nn.BCELoss()
        mag_criterion = nn.MSELoss()

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        patience_counter = 0
        patience = 10

        for epoch in range(epochs):
            # ── Training ─────────────────────────────────
            self.model.train()
            train_loss = 0.0
            for x, dir_target, mag_target in train_loader:
                x = x.to(self.device)
                dir_target = dir_target.to(self.device)
                mag_target = mag_target.to(self.device)

                optimizer.zero_grad()
                dir_pred, mag_pred = self.model(x)

                loss = dir_criterion(dir_pred, dir_target) + mag_criterion(
                    mag_pred, mag_target
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                train_loss += loss.item()

            avg_train = train_loss / max(len(train_loader), 1)
            history["train_loss"].append(avg_train)

            # ── Validation ───────────────────────────────
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x, dir_target, mag_target in val_loader:
                    x = x.to(self.device)
                    dir_target = dir_target.to(self.device)
                    mag_target = mag_target.to(self.device)

                    dir_pred, mag_pred = self.model(x)
                    loss = dir_criterion(dir_pred, dir_target) + mag_criterion(
                        mag_pred, mag_target
                    )
                    val_loss += loss.item()

            avg_val = val_loss / max(len(val_loader), 1)
            history["val_loss"].append(avg_val)

            if (epoch + 1) % 5 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Train: {avg_train:.4f} | Val: {avg_val:.4f}"
                )

            # Early stopping
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

        self._trained = True
        return history

    # ── Prediction ───────────────────────────────────────────

    def predict(self, window: np.ndarray) -> LSTMTransformerPrediction:
        """
        Predict direction and magnitude from a single window.

        Args:
            window: numpy array of shape (window_size, input_dim)

        Returns:
            LSTMTransformerPrediction
        """
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(window).unsqueeze(0).to(self.device)
            direction, magnitude = self.model(x)

            dir_val = direction.item()
            mag_val = magnitude.item()

            # Confidence: how far from 0.5 the direction prediction is
            confidence = abs(dir_val - 0.5) * 2

            return LSTMTransformerPrediction(
                direction=dir_val,
                magnitude=mag_val,
                confidence=confidence,
            )

    # ── Persistence ──────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Save model weights."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"💾 Model saved to {path}")

    def load(self, path: str | Path) -> None:
        """Load model weights."""
        self.model.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self._trained = True
        logger.info(f"📂 Model loaded from {path}")


# ── CLI Test ─────────────────────────────────────────────────


def _test() -> None:
    """Test with synthetic OHLCV data."""
    np.random.seed(42)
    T = 500  # time steps
    input_dim = 7

    # Simulate OHLCV + returns + volatility
    data = np.random.randn(T, input_dim).astype(np.float32)
    # Make close column trend-like
    data[:, 3] = np.cumsum(np.random.randn(T) * 0.02) + 100

    predictor = LSTMTransformerPredictor(input_dim=input_dim)
    history = predictor.train(data, epochs=10, batch_size=16)

    logger.info(f"Final train loss: {history['train_loss'][-1]:.4f}")
    logger.info(f"Final val loss: {history['val_loss'][-1]:.4f}")

    # Predict on last window
    window = data[-60:]
    pred = predictor.predict(window)
    logger.info(
        f"Prediction: dir={pred.direction:.3f} "
        f"mag={pred.magnitude:.4f} "
        f"conf={pred.confidence:.3f}"
    )


if __name__ == "__main__":
    _test()
