"""Configuration loader for SurroGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import tomllib


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "darcy_v01"
    seed: int = 20260101
    grid_size: int = 64


@dataclass(frozen=True)
class DatasetConfig:
    train: int = 1200
    val: int = 250
    cal: int = 300
    test_id: int = 300
    test_near_ood: int = 200
    test_far_ood: int = 200
    data_dir: str = "artifacts/data"


@dataclass(frozen=True)
class ModelConfig:
    base_channels: int = 16
    ensemble_size: int = 3
    epochs: int = 60
    batch_size: int = 32
    lr: float = 0.0015
    weight_decay: float = 0.0001
    lambda_pde: float = 0.001
    lambda_rel_l2: float = 0.25
    model_dir: str = "artifacts/models"
    model_version: str = "darcy-unet-ens3-v0.1"


@dataclass(frozen=True)
class GateConfig:
    alpha: float = 0.05
    ridge_alpha: float = 1.0
    eps_0: float = 1e-6
    default_tolerance_eps: float = 0.05


@dataclass(frozen=True)
class BenchmarkConfig:
    tolerances: tuple[float, ...] = (0.02, 0.05, 0.10)
    warmup_runs: int = 10
    random_seeds: tuple[int, ...] = (11, 22, 33)
    reports_dir: str = "reports"


@dataclass(frozen=True)
class ServiceConfig:
    db_path: str = "artifacts/surroguard.db"
    max_batch_size: int = 32
    fallback_workers: int = 4


@dataclass(frozen=True)
class SurroGuardConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    service: ServiceConfig = field(default_factory=ServiceConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> SurroGuardConfig:
        cfg_path = Path(path)
        with cfg_path.open("rb") as f:
            raw = tomllib.load(f)

        exp = ExperimentConfig(**raw.get("experiment", {}))
        ds = DatasetConfig(**raw.get("dataset", {}))
        mdl = ModelConfig(**raw.get("model", {}))
        gate = GateConfig(**raw.get("gate", {}))

        bm_raw = dict(raw.get("benchmark", {}))
        if "tolerances" in bm_raw:
            bm_raw["tolerances"] = tuple(float(x) for x in bm_raw["tolerances"])
        if "random_seeds" in bm_raw:
            bm_raw["random_seeds"] = tuple(int(x) for x in bm_raw["random_seeds"])
        bm = BenchmarkConfig(**bm_raw)

        svc = ServiceConfig(**raw.get("service", {}))
        return cls(
            experiment=exp,
            dataset=ds,
            model=mdl,
            gate=gate,
            benchmark=bm,
            service=svc,
        )


def resolve_repo_root() -> Path:
    """Resolve the repository root relative to this module."""
    return Path(__file__).resolve().parents[3]


def load_config(path: str | Path | None = None) -> SurroGuardConfig:
    """Load SurroGuardConfig from a TOML path or default configs/darcy_v01.toml."""
    if path is None:
        path = resolve_repo_root() / "configs" / "darcy_v01.toml"
    return SurroGuardConfig.from_toml(path)
