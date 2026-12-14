"""PyTorch Dataset and anti-leakage split verification utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from surroguard.core.types import PhysicsInput
from surroguard.physics.darcy_heat_2d import DarcyHeat2DProblem


class DarcyDataset(Dataset):
    """Dataset loading a single frozen .npz split and constructing 6-channel float32 inputs."""

    def __init__(self, npz_path: str | Path, split_name: str | None = None) -> None:
        self.npz_path = Path(npz_path)
        self.split_name = split_name or self.npz_path.stem

        with np.load(self.npz_path, allow_pickle=False) as data:
            self.sample_ids: list[str] = [str(s) for s in data["sample_ids"]]
            self.regimes: list[str] = [str(s) for s in data["regime"]]
            self.K = np.asarray(data["K"], dtype=np.float64)
            self.f = np.asarray(data["f"], dtype=np.float64)
            self.bc_values = np.asarray(data["bc_values"], dtype=np.float64)
            self.u_exact = np.asarray(data["u_exact"], dtype=np.float64)
            self.contrast_ratio = np.asarray(data["contrast_ratio"], dtype=np.float64)
            self.solve_time_ms = np.asarray(data["solve_time_ms"], dtype=np.float64)

        self.grid_size = int(self.K.shape[1])
        self._problem = DarcyHeat2DProblem(grid_size=self.grid_size)

        # Prebuild float32 feature & target arrays once for fast GPU/CPU dataloading
        n = len(self.sample_ids)
        self.features = np.empty((n, 6, self.grid_size, self.grid_size), dtype=np.float32)
        for i in range(n):
            inp = self.get_physics_input(i)
            self.features[i] = self._problem.build_features(inp)
        self.targets = self.u_exact[:, None, :, :].astype(np.float32)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.features[idx]), torch.from_numpy(self.targets[idx])

    def get_physics_input(self, idx: int) -> PhysicsInput:
        return PhysicsInput(
            K=self.K[idx],
            f=self.f[idx],
            bc_values=self.bc_values[idx],
            sample_id=self.sample_ids[idx],
            regime=self.regimes[idx],
            metadata={"contrast_ratio": float(self.contrast_ratio[idx])},
        )

    def compute_normalization_stats(
        self, allow_non_train: bool = False
    ) -> dict[str, np.ndarray]:
        """Compute per-channel feature and target mean/std strictly on train split."""
        if self.split_name != "train" and not allow_non_train:
            raise ValueError(
                f"Anti-leakage guard: cannot fit normalization stats on '{self.split_name}'."
            )
        in_mean = self.features.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        in_std = np.maximum(
            self.features.std(axis=(0, 2, 3), keepdims=True), 1e-6
        ).astype(np.float32)
        # Keep bc_mask (channel 2) unshifted/unscaled for clean physical meaning
        in_mean[0, 2, 0, 0] = 0.0
        in_std[0, 2, 0, 0] = 1.0

        out_mean = self.targets.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        out_std = np.maximum(
            self.targets.std(axis=(0, 2, 3), keepdims=True), 1e-6
        ).astype(np.float32)
        return {
            "in_mean": in_mean,
            "in_std": in_std,
            "out_mean": out_mean,
            "out_std": out_std,
        }


def hash_sample_ids(sample_ids: list[str]) -> str:
    h = hashlib.sha256()
    for sid in sample_ids:
        h.update(sid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def assert_disjoint_splits(
    data_dir: str | Path,
    split_names: tuple[str, ...] = (
        "train",
        "val",
        "cal",
        "test_id",
        "test_near_ood",
        "test_far_ood",
    ),
) -> None:
    """Assert zero sample ID or physical field overlap across all dataset splits."""
    base = Path(data_dir)
    seen_ids: dict[str, str] = {}
    seen_fields: dict[str, str] = {}

    for name in split_names:
        path = base / f"{name}.npz"
        with np.load(path, allow_pickle=False) as data:
            sids = [str(s) for s in data["sample_ids"]]
            K = data["K"]
            f = data["f"]
            for i, sid in enumerate(sids):
                if sid in seen_ids:
                    raise AssertionError(
                        f"Duplicate sample_id '{sid}' in '{name}' and '{seen_ids[sid]}'."
                    )
                seen_ids[sid] = name

                fp = hashlib.sha256(
                    K[i].tobytes() + f[i].tobytes()
                ).hexdigest()
                if fp in seen_fields:
                    raise AssertionError(
                        f"Duplicate field content in '{name}' ({sid}) and '{seen_fields[fp]}'."
                    )
                seen_fields[fp] = name
