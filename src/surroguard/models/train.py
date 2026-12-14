"""Hardware-adaptive PyTorch training loop for the 3-member U-Net ensemble."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from surroguard.core.config import SurroGuardConfig, resolve_repo_root
from surroguard.data.dataset import DarcyDataset
from surroguard.models.unet import EnsembleUNet, UNet2D, differentiable_pde_residual_loss


def _select_device_and_batch(requested_batch: int) -> tuple[torch.device, int, dict[str, Any]]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024.0**3)
        batch = min(requested_batch, 32 if vram_gb >= 3.5 else 16)
        info = {
            "device": "cuda:0",
            "gpu_name": props.name,
            "vram_gb": round(vram_gb, 2),
            "batch_size": batch,
        }
        return torch.device("cuda:0"), batch, info
    batch = min(requested_batch, 16)
    return (
        torch.device("cpu"),
        batch,
        {"device": "cpu", "gpu_name": None, "vram_gb": 0.0, "batch_size": batch},
    )


def _relative_l2_batch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    num = torch.sqrt(torch.sum((pred - target) ** 2, dim=(1, 2, 3)) + 1e-12)
    den = torch.sqrt(torch.sum(target**2, dim=(1, 2, 3)) + 1e-8)
    return num / den


def _evaluate_val(
    model: UNet2D, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    rel_l2_vals: list[float] = []
    mse_vals: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            rel_l2_vals.extend(_relative_l2_batch(pred, y).cpu().tolist())
            mse_vals.append(float(nn.functional.mse_loss(pred, y).item()))
    return float(np.mean(rel_l2_vals)), float(np.mean(mse_vals))


def _train_single_member(
    member_idx: int,
    seed: int,
    train_ds: DarcyDataset,
    val_ds: DarcyDataset,
    norm_stats: dict[str, np.ndarray],
    cfg: SurroGuardConfig,
    device: torch.device,
    batch_size: int,
    model_dir: Path,
) -> tuple[UNet2D, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = UNet2D(in_channels=6, base_channels=cfg.model.base_channels).to(device)
    model.set_normalization(
        norm_stats["in_mean"],
        norm_stats["in_std"],
        norm_stats["out_mean"],
        norm_stats["out_std"],
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.model.lr, weight_decay=cfg.model.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.model.epochs, eta_min=cfg.model.lr * 0.02
    )

    best_val_rel = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history_epochs: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, cfg.model.epochs + 1):
        model.train()
        train_losses: list[float] = []
        train_rel_l2: list[float] = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)

            u_norm_pred = model.forward_normalized(x)
            y_norm = (y - model.out_mean) / model.out_std
            mse_norm = nn.functional.mse_loss(u_norm_pred, y_norm)

            u_phys_pred = u_norm_pred * model.out_std + model.out_mean
            rel_l2 = torch.mean(_relative_l2_batch(u_phys_pred, y))
            pde_res = differentiable_pde_residual_loss(u_phys_pred, x)

            loss = (
                mse_norm
                + cfg.model.lambda_rel_l2 * rel_l2
                + cfg.model.lambda_pde * pde_res
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(float(loss.item()))
            train_rel_l2.append(float(rel_l2.item()))

        scheduler.step()
        val_rel, val_mse = _evaluate_val(model, val_loader, device)
        tr_loss = float(np.mean(train_losses))
        tr_rel = float(np.mean(train_rel_l2))

        history_epochs.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_rel_l2": tr_rel,
                "val_rel_l2": val_rel,
                "val_mse": val_mse,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_rel < best_val_rel:
            best_val_rel = val_rel
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.model.epochs:
            print(
                f"[Member {member_idx}] Epoch {epoch:02d}/{cfg.model.epochs:02d} | "
                f"train_loss={tr_loss:.4f} train_relL2={tr_rel:.4f} "
                f"val_relL2={val_rel:.4f} (best={best_val_rel:.4f}@{best_epoch})"
            )

    train_time_s = time.perf_counter() - t_start
    assert best_state is not None
    model_cpu = UNet2D(in_channels=6, base_channels=cfg.model.base_channels)
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()

    ckpt_path = model_dir / f"member_{member_idx}.pt"
    torch.save(
        {
            "member_idx": member_idx,
            "seed": seed,
            "base_channels": cfg.model.base_channels,
            "best_epoch": best_epoch,
            "best_val_rel_l2": best_val_rel,
            "state_dict": best_state,
        },
        ckpt_path,
    )

    param_count = sum(p.numel() for p in model_cpu.parameters())
    summary = {
        "member_idx": member_idx,
        "seed": seed,
        "param_count": int(param_count),
        "best_epoch": best_epoch,
        "best_val_rel_l2": best_val_rel,
        "train_time_s": round(train_time_s, 2),
        "history": history_epochs,
    }
    return model_cpu, summary


def train_ensemble(cfg: SurroGuardConfig) -> dict[str, Any]:
    """Train the 3-member U-Net ensemble, save checkpoints and learning curves."""
    root = resolve_repo_root()
    data_dir = Path(cfg.dataset.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    model_dir = Path(cfg.model.model_dir)
    if not model_dir.is_absolute():
        model_dir = root / model_dir
    reports_dir = Path(cfg.benchmark.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = root / reports_dir

    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_ds = DarcyDataset(data_dir / "train.npz", split_name="train")
    val_ds = DarcyDataset(data_dir / "val.npz", split_name="val")
    norm_stats = train_ds.compute_normalization_stats()

    device, batch_size, hw_info = _select_device_and_batch(cfg.model.batch_size)
    print(f"Training hardware: {hw_info}")

    members: list[UNet2D] = []
    member_summaries: list[dict[str, Any]] = []
    t_total_start = time.perf_counter()

    for m_idx in range(cfg.model.ensemble_size):
        seed = cfg.experiment.seed + (m_idx + 1) * 101
        try:
            m_cpu, summary = _train_single_member(
                m_idx, seed, train_ds, val_ds, norm_stats, cfg, device, batch_size, model_dir
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size = max(8, batch_size // 2)
            print(f"CUDA OOM encountered; retrying member {m_idx} with batch_size={batch_size}.")
            m_cpu, summary = _train_single_member(
                m_idx, seed, train_ds, val_ds, norm_stats, cfg, device, batch_size, model_dir
            )
        members.append(m_cpu)
        member_summaries.append(summary)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ensemble = EnsembleUNet(members).eval()
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    ens_rel_l2: list[float] = []
    ens_uq_mean: list[float] = []
    with torch.no_grad():
        for x, y in val_loader:
            mean_f, std_f = ensemble(x)
            ens_rel_l2.extend(_relative_l2_batch(mean_f, y).tolist())
            ens_uq_mean.extend(std_f.mean(dim=(1, 2, 3)).tolist())

    total_time_s = round(time.perf_counter() - t_total_start, 2)
    ensemble_ckpt = model_dir / "ensemble.pt"
    torch.save(
        {
            "model_version": cfg.model.model_version,
            "base_channels": cfg.model.base_channels,
            "ensemble_size": cfg.model.ensemble_size,
            "state_dict": ensemble.state_dict(),
        },
        ensemble_ckpt,
    )

    history_payload = {
        "model_version": cfg.model.model_version,
        "hardware": hw_info,
        "total_train_time_s": total_time_s,
        "ensemble_val_rel_l2_mean": float(np.mean(ens_rel_l2)),
        "ensemble_val_rel_l2_median": float(np.median(ens_rel_l2)),
        "ensemble_val_uq_mean": float(np.mean(ens_uq_mean)),
        "members": member_summaries,
    }
    (model_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    return history_payload
