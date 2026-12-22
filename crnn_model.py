"""Audio-native CRNN (2D CNN + Frequency CoordConv + BiGRU + Gated Attention Pooling).

Specifically designed to fix every failure mode of the legacy ImageNet ResNet-18 CNN:
  1. Float32 3-channel audio input: [Full Log-Mel, Harmonic Log-Mel, Percussive Log-Mel]
     (no 8-bit PNG quantization, no ImageNet RGB mean/std distortion).
  2. Explicit 4th Frequency Coordinate channel (CoordConv along frequency axis [-1, +1])
     so 2D conv filters know exact pitch/frequency bands (bass vs vocals vs hi-hats).
  3. Native aspect ratio (128 mels x T frames) — no 224x224 temporal squishing.
  4. Compact ~1.6M parameters (vs ResNet-18's 11.2M) to resist overfitting on ~1,100 songs.
  5. BiGRU + Gated Attention Pooling along time to capture multi-second rhythm & phrasing.
  6. Multi-task hierarchical heads: predicts both Level-1 strict macro-genres (6)
     and Leaf sub-genres (10) jointly.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_size: tuple[int, int] = (2, 2),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=pool_size),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GatedAttentionPool(nn.Module):
    """Learns per-frame attention weights over time (ignores transitions/intros)."""

    def __init__(self, in_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.v = nn.Linear(in_dim, attn_dim)
        self.u = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        scores = self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x)))  # [B, T, 1]
        weights = torch.softmax(scores, dim=1)
        return torch.sum(weights * x, dim=1)  # [B, D]


class AudioCRNN(nn.Module):
    """Frequency-aware 2D CNN + BiGRU + Gated Attention Pooling with hierarchical heads."""

    def __init__(
        self,
        num_level1_classes: int,
        num_leaf_classes: int,
        in_channels: int = 3,
        gru_hidden: int = 128,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        # +1 channel for frequency coordinate map [-1, +1]
        self.cnn = nn.Sequential(
            ConvBlock2d(in_channels + 1, 32, pool_size=(2, 2), dropout=0.10),  # F: 128->64, T: T/2
            ConvBlock2d(32, 64, pool_size=(2, 2), dropout=0.15),               # F: 64->32,  T: T/4
            ConvBlock2d(64, 128, pool_size=(2, 2), dropout=0.15),              # F: 32->16,  T: T/8
            ConvBlock2d(128, 192, pool_size=(4, 1), dropout=0.20),             # F: 16->4,   T: T/8 (preserves time)
        )
        # Collapse remaining 4 freq bins via concat(mean, max) -> 192 * 2 = 384 features per time step
        self.freq_proj = nn.Sequential(
            nn.Linear(192 * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        temporal_dim = gru_hidden * 2  # 256
        self.attn_pool = GatedAttentionPool(temporal_dim, attn_dim=128)
        # Combine attention-pooled + std-pooled temporal summary -> 512d
        self.shared_head = nn.Sequential(
            nn.LayerNorm(temporal_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(temporal_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
        )
        self.level1_head = nn.Linear(256, num_level1_classes)
        self.leaf_head = nn.Linear(256, num_leaf_classes)

    def _append_freq_coords(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, T]
        b, _, f, t = x.shape
        coords = torch.linspace(-1.0, 1.0, steps=f, device=x.device, dtype=x.dtype)
        coords = coords.view(1, 1, f, 1).expand(b, 1, f, t)
        return torch.cat([x, coords], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 3, 128, T]
        x = self._append_freq_coords(x)
        feat = self.cnn(x)  # [B, 192, F', T']
        f_mean = feat.mean(dim=2)          # [B, 192, T']
        f_max = feat.amax(dim=2)           # [B, 192, T']
        seq = torch.cat([f_mean, f_max], dim=1).transpose(1, 2)  # [B, T', 384]
        seq = self.freq_proj(seq)          # [B, T', 256]
        seq, _ = self.gru(seq)             # [B, T', 256]

        attn_vec = self.attn_pool(seq)     # [B, 256]
        std_vec = seq.std(dim=1)           # [B, 256]
        emb = self.shared_head(torch.cat([attn_vec, std_vec], dim=1))
        return self.level1_head(emb), self.leaf_head(emb)
