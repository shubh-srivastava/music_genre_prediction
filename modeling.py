"""Shared model and preprocessing classes for training and inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from utils import set_seed


class ModalityBlockPreprocessor:
    """Fits an independent StandardScaler per modality block, then L2-normalizes each block."""

    def __init__(self, modalities: list[str]) -> None:
        self.modalities = list(modalities)
        self.scalers: dict[str, StandardScaler] = {}

    def fit(self, blocks: dict[str, np.ndarray], indices: np.ndarray | None = None) -> "ModalityBlockPreprocessor":
        self.scalers = {}
        for name in self.modalities:
            arr = blocks[name] if indices is None else blocks[name][indices]
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            scaler = StandardScaler()
            scaler.fit(arr)
            self.scalers[name] = scaler
        return self

    def transform(self, blocks: dict[str, np.ndarray], indices: np.ndarray | None = None) -> np.ndarray:
        parts: list[np.ndarray] = []
        for name in self.modalities:
            arr = blocks[name] if indices is None else blocks[name][indices]
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            scaled = self.scalers[name].transform(arr).astype(np.float32)
            norms = np.linalg.norm(scaled, axis=1, keepdims=True) + 1e-8
            parts.append(scaled / norms)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def fit_transform(self, blocks: dict[str, np.ndarray], indices: np.ndarray | None = None) -> np.ndarray:
        return self.fit(blocks, indices).transform(blocks, indices)


class _MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchMLPClassifier:
    """Small regularized MLP with class-weighted label-smoothed CrossEntropy and CosineAnnealingLR."""

    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.4,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 80,
        batch_size: int = 64,
        label_smoothing: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.label_smoothing = label_smoothing
        self.seed = seed
        self.classes_: np.ndarray | None = None
        self.in_dim_: int = 0
        self.state_dict_: dict[str, Any] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPClassifier":
        set_seed(self.seed)
        classes, y_idx = np.unique(y, return_inverse=True)
        self.classes_ = classes
        self.in_dim_ = int(X.shape[1])
        num_classes = len(classes)

        counts = np.bincount(y_idx, minlength=num_classes).astype(np.float32)
        weights = (counts.sum() / (num_classes * np.maximum(counts, 1.0))).astype(np.float32)

        model = _MLPNet(self.in_dim_, self.hidden_dim, num_classes, dropout=self.dropout)
        criterion = nn.CrossEntropyLoss(
            weight=torch.from_numpy(weights),
            label_smoothing=self.label_smoothing,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        X_t = torch.from_numpy(X.astype(np.float32))
        y_t = torch.from_numpy(y_idx.astype(np.int64))
        n = len(X_t)
        gen = torch.Generator().manual_seed(self.seed)

        model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                if len(idx) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                logits = model(X_t[idx])
                loss = criterion(logits, y_t[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        self.state_dict_ = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None and self.state_dict_ is not None
        model = _MLPNet(self.in_dim_, self.hidden_dim, len(self.classes_), dropout=self.dropout)
        model.load_state_dict(self.state_dict_)
        model.eval()
        with torch.inference_mode():
            logits = model(torch.from_numpy(X.astype(np.float32)))
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]
