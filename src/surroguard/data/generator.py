"""Deterministic parametric dataset generator for ID, Near-OOD, and Far-OOD regimes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from surroguard.core.config import SurroGuardConfig, resolve_repo_root
from surroguard.core.types import PhysicsInput
from surroguard.physics.darcy_heat_2d import DarcySparseSolver, make_grid


def _smooth_grf(
    X: np.ndarray,
    Y: np.ndarray,
    rng: np.random.Generator,
    max_mode: int,
    min_mode: int = 1,
) -> np.ndarray:
    """Sample a smooth zero-mean unit-variance truncated spectral random field."""
    field = np.zeros_like(X, dtype=np.float64)
    for kx in range(min_mode, max_mode + 1):
        for ky in range(min_mode, max_mode + 1):
            weight = 1.0 / (kx * kx + ky * ky)
            a_cos = rng.normal(0.0, weight)
            a_sin = rng.normal(0.0, weight)
            phase_x = rng.uniform(0.0, 2.0 * math.pi)
            phase_y = rng.uniform(0.0, 2.0 * math.pi)
            field += a_cos * np.cos(math.pi * kx * X + phase_x) * np.cos(
                math.pi * ky * Y + phase_y
            )
            field += a_sin * np.sin(math.pi * kx * X + phase_x) * np.sin(
                math.pi * ky * Y + phase_y
            )
    std = float(np.std(field))
    if std > 1e-12:
        field = (field - float(np.mean(field))) / std
    return field


def _scale_to_contrast(raw_field: np.ndarray, target_contrast: float, k_base: float) -> np.ndarray:
    """Scale an arbitrary field into positive conductivity K with exact max/min contrast."""
    span = float(np.max(raw_field) - np.min(raw_field))
    if span < 1e-12:
        return np.full_like(raw_field, k_base, dtype=np.float64)
    normed = (raw_field - float(np.min(raw_field))) / span  # in [0, 1]
    log_k = math.log(k_base) + (normed - 0.5) * math.log(target_contrast)
    return np.exp(log_k)


def _apply_geometric_inclusions(
    K: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    rng: np.random.Generator,
    inclusion_type: str,
    strength: float,
    k_base: float = 1.0,
) -> np.ndarray:
    """Insert sharp discontinuous geometric inclusions into K with bounded contrast."""
    out = K.copy()
    if inclusion_type == "auto":
        inclusion_type = str(rng.choice(["circle", "channel", "barrier", "mixed"]))

    low_val = max(0.02, k_base / math.sqrt(strength))
    high_val = min(200.0, k_base * math.sqrt(strength))

    if inclusion_type in ("circle", "mixed"):
        n_circles = int(rng.integers(2, 5))
        for _ in range(n_circles):
            cx = float(rng.uniform(0.2, 0.8))
            cy = float(rng.uniform(0.2, 0.8))
            r = float(rng.uniform(0.07, 0.17))
            mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r**2
            out[mask] = high_val if rng.random() < 0.5 else low_val

    if inclusion_type in ("channel", "mixed"):
        y0 = float(rng.uniform(0.2, 0.7))
        width = float(rng.uniform(0.06, 0.14))
        angle_slope = float(rng.uniform(-0.35, 0.35))
        y_center = y0 + angle_slope * (X - 0.5)
        mask = np.abs(Y - y_center) <= width * 0.5
        out[mask] = high_val

    if inclusion_type == "barrier":
        x0 = float(rng.uniform(0.25, 0.75))
        thick = float(rng.uniform(0.04, 0.10))
        y_low = float(rng.uniform(0.1, 0.35))
        y_high = float(rng.uniform(0.65, 0.9))
        mask = (np.abs(X - x0) <= thick * 0.5) & (Y >= y_low) & (Y <= y_high)
        out[mask] = low_val

    return np.clip(out, 0.01, 300.0)


def sample_parametric_input(
    regime: str,
    grid_size: int,
    rng: np.random.Generator,
    sample_id: str = "",
    contrast_ratio: float | None = None,
    inclusion_type: str = "none",
    inclusion_strength: float | None = None,
    forcing_freq: float | None = None,
    bc_gradient: float | None = None,
) -> PhysicsInput:
    """Sample a single PhysicsInput from 'id', 'near_ood', 'far_ood', or 'custom'."""
    X, Y, _ = make_grid(grid_size)
    regime_norm = regime.lower()

    if regime_norm == "id":
        target_contrast = contrast_ratio or float(rng.uniform(2.0, 20.0))
        k_base = float(rng.uniform(0.5, 2.0))
        raw = _smooth_grf(X, Y, rng, max_mode=3, min_mode=1)
        K = _scale_to_contrast(raw, target_contrast, k_base)

        freq = forcing_freq or float(rng.integers(1, 4))
        f = np.zeros_like(X)
        for _ in range(int(rng.integers(2, 4))):
            kx = float(rng.uniform(1.0, freq))
            ky = float(rng.uniform(1.0, freq))
            amp = float(rng.uniform(-3.0, 3.0))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            f += amp * np.sin(math.pi * kx * X + ph) * np.sin(math.pi * ky * Y)

        bc_amp = bc_gradient if bc_gradient is not None else 0.5
        bc = (
            float(rng.uniform(-bc_amp, bc_amp))
            + float(rng.uniform(-bc_amp, bc_amp)) * np.sin(math.pi * X)
            + float(rng.uniform(-bc_amp, bc_amp)) * np.cos(math.pi * Y)
            + float(rng.uniform(-0.3 * bc_amp, 0.3 * bc_amp)) * (X - 0.5) * (Y - 0.5)
        )

    elif regime_norm == "near_ood":
        target_contrast = contrast_ratio or float(rng.uniform(30.0, 100.0))
        k_base = float(rng.uniform(0.5, 2.5))
        raw = _smooth_grf(X, Y, rng, max_mode=5, min_mode=1)
        K = _scale_to_contrast(raw, target_contrast, k_base)

        freq = forcing_freq or float(rng.integers(3, 7))
        f = np.zeros_like(X)
        for _ in range(int(rng.integers(3, 5))):
            kx = float(rng.uniform(2.5, freq))
            ky = float(rng.uniform(2.5, freq))
            amp = float(rng.uniform(-5.0, 5.0))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            f += amp * np.sin(math.pi * kx * X + ph) * np.cos(math.pi * ky * Y)

        bc_amp = bc_gradient if bc_gradient is not None else 1.2
        bc = (
            float(rng.uniform(-bc_amp, bc_amp)) * np.sin(2.0 * math.pi * X)
            + float(rng.uniform(-bc_amp, bc_amp)) * np.cos(3.0 * math.pi * Y)
        )

    elif regime_norm == "far_ood":
        base_contrast = float(rng.uniform(2.0, 6.0))
        k_base = float(rng.uniform(0.8, 1.5))
        raw = _smooth_grf(X, Y, rng, max_mode=2, min_mode=1)
        K = _scale_to_contrast(raw, base_contrast, k_base)

        inc_mode = "auto" if inclusion_type == "none" else inclusion_type
        strength = inclusion_strength or float(rng.uniform(50.0, 280.0))
        K = _apply_geometric_inclusions(K, X, Y, rng, inc_mode, strength, k_base=k_base)
        if contrast_ratio is not None and contrast_ratio > 1.0:
            K = _scale_to_contrast(np.log(K), contrast_ratio, k_base)

        freq = forcing_freq or 6.0
        f = np.zeros_like(X)
        for _ in range(int(rng.integers(2, 4))):
            cx = float(rng.uniform(0.2, 0.8))
            cy = float(rng.uniform(0.2, 0.8))
            sigma = float(rng.uniform(0.04, 0.09))
            amp = float(rng.uniform(-8.0, 8.0))
            f += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma**2))
        f += 2.5 * np.sin(math.pi * freq * X) * np.sin(math.pi * freq * Y)

        bc_amp = bc_gradient if bc_gradient is not None else float(rng.uniform(1.5, 3.0))
        step_center = float(rng.uniform(0.3, 0.7))
        bc = bc_amp * np.tanh(18.0 * (X - step_center)) + 0.5 * bc_amp * np.tanh(
            18.0 * (Y - (1.0 - step_center))
        )

    elif regime_norm == "custom":
        target_contrast = contrast_ratio or 10.0
        raw = _smooth_grf(X, Y, rng, max_mode=3, min_mode=1)
        K = _scale_to_contrast(raw, target_contrast, 1.0)
        if inclusion_type != "none":
            strength = inclusion_strength or max(5.0, math.sqrt(target_contrast))
            K = _apply_geometric_inclusions(K, X, Y, rng, inclusion_type, strength)

        freq = forcing_freq or 2.0
        f = 3.0 * np.sin(math.pi * freq * X) * np.sin(math.pi * freq * Y)
        bc_amp = bc_gradient if bc_gradient is not None else 0.5
        bc = bc_amp * np.tanh(10.0 * (X - 0.5)) * np.cos(math.pi * Y)

    else:
        raise ValueError(f"Unsupported regime '{regime}'.")

    return PhysicsInput(
        K=K.astype(np.float64),
        f=f.astype(np.float64),
        bc_values=bc.astype(np.float64),
        sample_id=sample_id,
        regime=regime_norm,
        metadata={
            "contrast_ratio": float(np.max(K) / np.min(K)),
            "inclusion_type": inclusion_type,
        },
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_all_splits(config: SurroGuardConfig) -> dict[str, Any]:
    """Generate and solve all deterministic dataset splits and write manifest.json."""
    root = resolve_repo_root()
    data_dir = Path(config.dataset.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    grid_size = config.experiment.grid_size
    solver = DarcySparseSolver()

    split_specs = [
        ("train", "id", config.dataset.train, 1),
        ("val", "id", config.dataset.val, 2),
        ("cal", "id", config.dataset.cal, 3),
        ("test_id", "id", config.dataset.test_id, 4),
        ("test_near_ood", "near_ood", config.dataset.test_near_ood, 5),
        ("test_far_ood", "far_ood", config.dataset.test_far_ood, 6),
    ]

    master_ss = np.random.SeedSequence(config.experiment.seed)
    child_seeds = master_ss.spawn(len(split_specs))

    manifest_splits: dict[str, Any] = {}

    for (split_name, regime, count, _), seed_seq in zip(split_specs, child_seeds, strict=True):
        rng = np.random.default_rng(seed_seq)
        K_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        f_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        bc_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        u_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        contrast_arr = np.empty(count, dtype=np.float64)
        solve_ms_arr = np.empty(count, dtype=np.float64)
        res_arr = np.empty(count, dtype=np.float64)
        sample_ids: list[str] = []

        for idx in range(count):
            sid = f"{split_name}_{idx:05d}"
            inp = sample_parametric_input(
                regime=regime,
                grid_size=grid_size,
                rng=rng,
                sample_id=sid,
            )
            sol = solver.solve(inp)
            if not sol.converged:
                raise RuntimeError(
                    f"Exact solver failed to converge on {sid}: res={sol.residual_norm}"
                )
            K_arr[idx] = inp.K
            f_arr[idx] = inp.f
            bc_arr[idx] = inp.bc_values
            u_arr[idx] = sol.field
            contrast_arr[idx] = inp.contrast_ratio
            solve_ms_arr[idx] = sol.solve_time_ms
            res_arr[idx] = sol.residual_norm
            sample_ids.append(sid)

        out_path = data_dir / f"{split_name}.npz"
        np.savez_compressed(
            out_path,
            sample_ids=np.array(sample_ids, dtype="U32"),
            regime=np.array([regime] * count, dtype="U16"),
            K=K_arr,
            f=f_arr,
            bc_values=bc_arr,
            u_exact=u_arr,
            contrast_ratio=contrast_arr,
            solve_time_ms=solve_ms_arr,
        )

        file_str = (
            str(out_path.relative_to(root)).replace("\\", "/")
            if out_path.is_relative_to(root)
            else str(out_path).replace("\\", "/")
        )

        manifest_splits[split_name] = {
            "regime": regime,
            "count": int(count),
            "grid_size": int(grid_size),
            "file": file_str,
            "sha256": _sha256_file(out_path),
            "contrast_min": float(np.min(contrast_arr)),
            "contrast_median": float(np.median(contrast_arr)),
            "contrast_max": float(np.max(contrast_arr)),
            "solver_residual_max": float(np.max(res_arr)),
            "solve_ms_median": float(np.median(solve_ms_arr)),
        }

    manifest = {
        "experiment": config.experiment.name,
        "seed": config.experiment.seed,
        "grid_size": grid_size,
        "splits": manifest_splits,
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
