"""Unit tests for dataset generator determinism, OOD shifts, and split isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surroguard.core.config import DatasetConfig, ExperimentConfig, SurroGuardConfig
from surroguard.data.dataset import DarcyDataset, assert_disjoint_splits
from surroguard.data.generator import generate_all_splits, sample_parametric_input


def test_parametric_regimes_contrast_ordering() -> None:
    rng_id = np.random.default_rng(1)
    rng_near = np.random.default_rng(2)
    rng_far = np.random.default_rng(3)

    id_contrasts = [sample_parametric_input("id", 32, rng_id).contrast_ratio for _ in range(10)]
    near_contrasts = [
        sample_parametric_input("near_ood", 32, rng_near).contrast_ratio for _ in range(10)
    ]
    far_contrasts = [
        sample_parametric_input("far_ood", 32, rng_far).contrast_ratio for _ in range(10)
    ]

    assert max(id_contrasts) <= 20.5
    assert min(near_contrasts) >= 29.5
    assert np.median(far_contrasts) > np.median(id_contrasts)


def test_tiny_dataset_generation_disjoint_and_anti_leakage(tmp_path: Path) -> None:
    cfg = SurroGuardConfig(
        experiment=ExperimentConfig(name="test_tiny", seed=99, grid_size=32),
        dataset=DatasetConfig(
            train=4,
            val=2,
            cal=2,
            test_id=2,
            test_near_ood=2,
            test_far_ood=2,
            data_dir=str(tmp_path),
        ),
    )
    manifest = generate_all_splits(cfg)
    assert len(manifest["splits"]) == 6
    assert_disjoint_splits(tmp_path)

    train_ds = DarcyDataset(tmp_path / "train.npz")
    stats = train_ds.compute_normalization_stats()
    assert stats["in_mean"].shape == (1, 6, 1, 1)
    assert stats["out_std"].shape == (1, 1, 1, 1)

    cal_ds = DarcyDataset(tmp_path / "cal.npz")
    with pytest.raises(ValueError, match="Anti-leakage guard"):
        cal_ds.compute_normalization_stats()
