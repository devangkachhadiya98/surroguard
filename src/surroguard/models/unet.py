"""Compact 2D U-Net surrogate, 3-member Deep Ensemble, and differentiable PDE residual."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm and SiLU activation."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = 4 if out_ch < 32 else 8
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet2D(nn.Module):
    """Compact 2D U-Net (~487k params at base_channels=16) with in-graph normalization."""

    def __init__(self, in_channels: int = 6, base_channels: int = 16) -> None:
        super().__init__()
        c = base_channels
        self.register_buffer("in_mean", torch.zeros(1, in_channels, 1, 1))
        self.register_buffer("in_std", torch.ones(1, in_channels, 1, 1))
        self.register_buffer("out_mean", torch.zeros(1, 1, 1, 1))
        self.register_buffer("out_std", torch.ones(1, 1, 1, 1))

        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, 2 * c)
        self.enc3 = ConvBlock(2 * c, 4 * c)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock(4 * c, 8 * c)

        self.dec3 = ConvBlock(8 * c + 4 * c, 4 * c)
        self.dec2 = ConvBlock(4 * c + 2 * c, 2 * c)
        self.dec1 = ConvBlock(2 * c + c, c)
        self.head = nn.Conv2d(c, 1, kernel_size=1)

    def set_normalization(
        self,
        in_mean: np.ndarray,
        in_std: np.ndarray,
        out_mean: np.ndarray,
        out_std: np.ndarray,
    ) -> None:
        device = self.in_mean.device
        self.in_mean.copy_(torch.as_tensor(in_mean, dtype=torch.float32, device=device))
        self.in_std.copy_(torch.as_tensor(in_std, dtype=torch.float32, device=device))
        self.out_mean.copy_(torch.as_tensor(out_mean, dtype=torch.float32, device=device))
        self.out_std.copy_(torch.as_tensor(out_std, dtype=torch.float32, device=device))

    def forward_normalized(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Predict normalized field u_norm from raw 6-channel physics inputs."""
        x = (x_raw - self.in_mean) / self.in_std

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Predict physical field u_hat with exact hard Dirichlet boundary enforcement."""
        u_raw = self.forward_normalized(x_raw) * self.out_std + self.out_mean
        bc_mask = x_raw[:, 2:3]
        bc_vals = x_raw[:, 3:4]
        return bc_mask * bc_vals + (1.0 - bc_mask) * u_raw


class EnsembleUNet(nn.Module):
    """ONNX-exportable ensemble returning (mean_field, std_field)."""

    def __init__(self, members: list[UNet2D]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        preds = torch.stack([m(x_raw) for m in self.members], dim=0)
        mean_field = preds.mean(dim=0)
        std_field = preds.std(dim=0, unbiased=False)
        return mean_field, std_field


def differentiable_pde_residual_loss(u_pred: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
    """Vectorized PyTorch harmonic 5-point PDE residual + Dirichlet boundary loss."""
    K = torch.exp(torch.clamp(x_raw[:, 0:1], min=-12.0, max=12.0))
    f = x_raw[:, 1:2]
    bc_mask = x_raw[:, 2:3]
    bc_vals = x_raw[:, 3:4]

    n = u_pred.shape[-1]
    h = 1.0 / float(n - 1)
    inv_h2 = 1.0 / (h * h)

    K_c = K[:, :, 1:-1, 1:-1]
    K_e = 2.0 * K_c * K[:, :, 1:-1, 2:] / (K_c + K[:, :, 1:-1, 2:] + 1e-12)
    K_w = 2.0 * K_c * K[:, :, 1:-1, :-2] / (K_c + K[:, :, 1:-1, :-2] + 1e-12)
    K_n = 2.0 * K_c * K[:, :, 2:, 1:-1] / (K_c + K[:, :, 2:, 1:-1] + 1e-12)
    K_s = 2.0 * K_c * K[:, :, :-2, 1:-1] / (K_c + K[:, :, :-2, 1:-1] + 1e-12)

    u_c = u_pred[:, :, 1:-1, 1:-1]
    u_e = u_pred[:, :, 1:-1, 2:]
    u_w = u_pred[:, :, 1:-1, :-2]
    u_n = u_pred[:, :, 2:, 1:-1]
    u_s = u_pred[:, :, :-2, 1:-1]

    lhs = ((K_e + K_w + K_n + K_s) * u_c - K_e * u_e - K_w * u_w - K_n * u_n - K_s * u_s) * inv_h2
    res_int = lhs - f[:, :, 1:-1, 1:-1]

    f_norm = torch.sqrt(torch.sum(f[:, :, 1:-1, 1:-1] ** 2, dim=(1, 2, 3)) + 1.0)
    int_rel = torch.sqrt(torch.sum(res_int**2, dim=(1, 2, 3)) + 1e-12) / f_norm
    bc_err = torch.sum(((u_pred - bc_vals) * bc_mask) ** 2, dim=(1, 2, 3)) / (
        torch.sum(bc_mask, dim=(1, 2, 3)) + 1e-6
    )
    return torch.mean(int_rel + bc_err)
