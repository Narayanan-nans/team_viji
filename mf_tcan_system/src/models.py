"""Deep Learning Architectures: Conventional 1D CNN, Ablation Baselines, and Proposed MF-TCAN."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDilatedTCNBlock(nn.Module):
    """Residual 1D Dilated Temporal Convolutional Block with causal/same padding."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.dropout(h)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.skip(x))


class ChannelAttentionSE(nn.Module):
    """Squeeze-and-Excitation Channel Attention for prioritizing informative sensor channels."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T)
        s = x.mean(dim=-1)  # Global average pool over time -> (B, C)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))  # (B, C)
        return x * w.unsqueeze(-1), w


class TemporalAttentionPool(nn.Module):
    """Additive Temporal Attention pooling to weight key exercise phases (concentric, peak, eccentric)."""

    def __init__(self, channels: int, attn_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(channels, attn_dim)
        self.score = nn.Linear(attn_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T) -> transpose to (B, T, C)
        xt = x.transpose(1, 2)
        e = self.score(torch.tanh(self.proj(xt))).squeeze(-1)  # (B, T)
        alpha = F.softmax(e, dim=-1)  # (B, T)
        context = torch.bmm(alpha.unsqueeze(1), xt).squeeze(1)  # (B, C)
        return context, alpha


class AdaptiveGatedFusion(nn.Module):
    """Adaptive Gated Multimodal Feature Fusion combining motion (h_m) and force (h_f) embeddings."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h_m: torch.Tensor, h_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate(torch.cat([h_m, h_f], dim=-1)))  # (B, D)
        h_fused = self.norm(g * h_m + (1.0 - g) * h_f)
        return h_fused, g


class MFTCAN(nn.Module):
    """Proposed Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN).

    Inputs:
      x_motion: (B, T, 6) -> [ax, ay, az, gx, gy, gz]
      x_force:  (B, T, 2) -> [force_n, force_rate]
    """

    def __init__(
        self,
        motion_channels: int = 6,
        force_channels: int = 2,
        num_classes: int = 4,
        motion_dim: int = 48,
        force_dim: int = 24,
        fused_dim: int = 48,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        # Branch 1: 6-axis MPU6050 Motion Branch (Residual Dilated TCN + Channel Attention)
        self.motion_b1 = ResidualDilatedTCNBlock(motion_channels, 32, kernel_size=5, dilation=1, dropout=0.15)
        self.motion_b2 = ResidualDilatedTCNBlock(32, motion_dim, kernel_size=5, dilation=2, dropout=0.15)
        self.motion_b3 = ResidualDilatedTCNBlock(motion_dim, motion_dim, kernel_size=5, dilation=4, dropout=0.15)
        self.motion_ca = ChannelAttentionSE(motion_dim, reduction=4)
        self.motion_ta = TemporalAttentionPool(motion_dim, attn_dim=32)

        # Branch 2: Load-Cell Force Branch (Lightweight TCN + Channel & Temporal Attention)
        self.force_conv1 = nn.Sequential(
            nn.Conv1d(force_channels, 16, kernel_size=5, padding=2, dilation=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.force_conv2 = nn.Sequential(
            nn.Conv1d(16, force_dim, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(force_dim),
            nn.ReLU(),
        )
        self.force_ca = ChannelAttentionSE(force_dim, reduction=4)
        self.force_ta = TemporalAttentionPool(force_dim, attn_dim=16)

        # Projection to shared fusion space + Adaptive Gated Fusion
        self.motion_proj = nn.Linear(motion_dim, fused_dim)
        self.force_proj = nn.Linear(force_dim, fused_dim)
        self.fusion = AdaptiveGatedFusion(fused_dim)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(
        self, x_motion: torch.Tensor, x_force: torch.Tensor, return_interpretability: bool = False
    ):
        # Convert (B, T, C) -> (B, C, T)
        xm = x_motion.transpose(1, 2)
        xf = x_force.transpose(1, 2)

        # Motion branch
        hm = self.motion_b1(xm)
        hm = self.motion_b2(hm)
        hm = self.motion_b3(hm)
        hm, motion_ch_w = self.motion_ca(hm)
        hm_ctx, motion_temp_w = self.motion_ta(hm)
        hm_emb = F.relu(self.motion_proj(hm_ctx))

        # Force branch
        hf = self.force_conv1(xf)
        hf = self.force_conv2(hf)
        hf, force_ch_w = self.force_ca(hf)
        hf_ctx, force_temp_w = self.force_ta(hf)
        hf_emb = F.relu(self.force_proj(hf_ctx))

        # Adaptive Gated Fusion
        h_fused, gate_w = self.fusion(hm_emb, hf_emb)
        logits = self.classifier(h_fused)

        if return_interpretability:
            return logits, {
                "motion_temporal_attn": motion_temp_w,
                "force_temporal_attn": force_temp_w,
                "motion_channel_attn": motion_ch_w,
                "force_channel_attn": force_ch_w,
                "fusion_gate": gate_w,
            }
        return logits


class Conventional1DCNN(nn.Module):
    """Baseline Conventional 1D CNN processing concatenated motion + force time-series."""

    def __init__(self, in_channels: int = 8, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x_motion: torch.Tensor, x_force: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_motion, x_force], dim=-1).transpose(1, 2)
        return self.classifier(self.features(x))


class BasicTCN(nn.Module):
    """Ablation Baseline: Single-branch Residual Dilated TCN (no attention, no dual-branch fusion)."""

    def __init__(self, in_channels: int = 8, num_classes: int = 4) -> None:
        super().__init__()
        self.b1 = ResidualDilatedTCNBlock(in_channels, 32, kernel_size=5, dilation=1, dropout=0.15)
        self.b2 = ResidualDilatedTCNBlock(32, 48, kernel_size=5, dilation=2, dropout=0.15)
        self.b3 = ResidualDilatedTCNBlock(48, 48, kernel_size=5, dilation=4, dropout=0.15)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, num_classes))

    def forward(self, x_motion: torch.Tensor, x_force: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_motion, x_force], dim=-1).transpose(1, 2)
        h = self.b3(self.b2(self.b1(x))).mean(dim=-1)
        return self.head(h)


class TCNTemporalAttention(nn.Module):
    """Ablation Baseline: Single-branch Dilated TCN + Temporal Attention."""

    def __init__(self, in_channels: int = 8, num_classes: int = 4) -> None:
        super().__init__()
        self.b1 = ResidualDilatedTCNBlock(in_channels, 32, kernel_size=5, dilation=1, dropout=0.15)
        self.b2 = ResidualDilatedTCNBlock(32, 48, kernel_size=5, dilation=2, dropout=0.15)
        self.b3 = ResidualDilatedTCNBlock(48, 48, kernel_size=5, dilation=4, dropout=0.15)
        self.ta = TemporalAttentionPool(48, attn_dim=32)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, num_classes))

    def forward(self, x_motion: torch.Tensor, x_force: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_motion, x_force], dim=-1).transpose(1, 2)
        h, _ = self.ta(self.b3(self.b2(self.b1(x))))
        return self.head(h)


class TCNMultimodalFusion(nn.Module):
    """Ablation Baseline: Dual-branch Motion + Force TCN with Adaptive Gated Fusion (no attention)."""

    def __init__(self, motion_channels: int = 6, force_channels: int = 2, num_classes: int = 4) -> None:
        super().__init__()
        self.mb1 = ResidualDilatedTCNBlock(motion_channels, 32, kernel_size=5, dilation=1)
        self.mb2 = ResidualDilatedTCNBlock(32, 48, kernel_size=5, dilation=2)
        self.mb3 = ResidualDilatedTCNBlock(48, 48, kernel_size=5, dilation=4)
        self.fc1 = nn.Sequential(nn.Conv1d(force_channels, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU())
        self.fc2 = nn.Sequential(nn.Conv1d(16, 24, 5, padding=4, dilation=2), nn.BatchNorm1d(24), nn.ReLU())
        self.mp = nn.Linear(48, 48)
        self.fp = nn.Linear(24, 48)
        self.fusion = AdaptiveGatedFusion(48)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, num_classes))

    def forward(self, x_motion: torch.Tensor, x_force: torch.Tensor) -> torch.Tensor:
        hm = F.relu(self.mp(self.mb3(self.mb2(self.mb1(x_motion.transpose(1, 2)))).mean(dim=-1)))
        hf = F.relu(self.fp(self.fc2(self.fc1(x_force.transpose(1, 2))).mean(dim=-1)))
        fused, _ = self.fusion(hm, hf)
        return self.head(fused)


class MFTCANModalityOnly(nn.Module):
    """Modality ablation wrapper: uses either MPU6050-only or Load-Cell-only."""

    def __init__(self, mode: str = "motion_only", num_classes: int = 4) -> None:
        super().__init__()
        self.mode = mode
        in_ch = 6 if mode == "motion_only" else 2
        dim = 48 if mode == "motion_only" else 24
        self.b1 = ResidualDilatedTCNBlock(in_ch, 24, kernel_size=5, dilation=1)
        self.b2 = ResidualDilatedTCNBlock(24, dim, kernel_size=5, dilation=2)
        self.ca = ChannelAttentionSE(dim, reduction=4)
        self.ta = TemporalAttentionPool(dim, attn_dim=16)
        self.head = nn.Sequential(nn.Linear(dim, 24), nn.ReLU(), nn.Dropout(0.25), nn.Linear(24, num_classes))

    def forward(self, x_motion: torch.Tensor, x_force: torch.Tensor) -> torch.Tensor:
        x = (x_motion if self.mode == "motion_only" else x_force).transpose(1, 2)
        h = self.b2(self.b1(x))
        h, _ = self.ca(h)
        ctx, _ = self.ta(h)
        return self.head(ctx)


class MFTCANTiny(MFTCAN):
    """Lightweight ESP32-targeted MF-TCAN variant with reduced channels & attention dimensions."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__(
            motion_channels=6,
            force_channels=2,
            num_classes=num_classes,
            motion_dim=16,
            force_dim=8,
            fused_dim=16,
            dropout=0.15,
        )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_macs(model: nn.Module, seq_len: int = 150) -> int:
    """Estimate Multiply-Accumulate operations (MACs) for a single forward pass."""
    macs = 0

    def _hook(module: nn.Module, inp, out) -> None:
        nonlocal macs
        if isinstance(module, nn.Conv1d):
            out_len = out.shape[-1]
            macs += module.in_channels * module.out_channels * module.kernel_size[0] * out_len // module.groups
        elif isinstance(module, nn.Linear):
            batch_prod = out.numel() // module.out_features
            macs += batch_prod * module.in_channels if hasattr(module, "in_channels") else batch_prod * module.in_features * module.out_features

    handles = [m.register_forward_hook(_hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        dm = torch.zeros(1, seq_len, 6)
        df = torch.zeros(1, seq_len, 2)
        model(dm, df)
    for h in handles:
        h.remove()
    return int(macs)
