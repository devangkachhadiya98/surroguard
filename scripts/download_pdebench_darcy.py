"""Download PDEBench 2D Darcy Flow (beta=1.0) K fields and solve consistent SurroGuard splits.

PDEBench stores cell-centered finite-volume solutions with zero Dirichlet ghost cells,
whereas SurroGuard's residual gate and fallback solver use a node-centered 5-point
harmonic finite-volume stencil on [0, 1]^2. To guarantee zero discretization mismatch
at inference time, this script downloads real PDEBench conductivity fields K(x, y)
and computes exact matching ground-truth solutions with DarcySparseSolver.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq

from surroguard.core.config import load_config, resolve_repo_root
from surroguard.core.types import PhysicsInput
from surroguard.data.dataset import DarcyDataset, assert_disjoint_splits
from surroguard.data.generator import sample_parametric_input
from surroguard.physics.darcy_heat_2d import DarcySparseSolver

HF_BASE = "https://huggingface.co/datasets/Nionio/PDEBench_2D_DarcyFlow_beta1.0/resolve/main/data"
PARQUET_FILES = (
    "train-00000-of-00003.parquet",
    "train-00001-of-00003.parquet",
    "train-00002-of-00003.parquet",
)
COL_K = "Base_2_2/Zone/CellData/diffusion_coefficient"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_parquet_shards(dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_paths: list[Path] = []
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        for fname in PARQUET_FILES:
            url = f"{HF_BASE}/{fname}"
            target = dest_dir / fname
            tmp_target = dest_dir / f"{fname}.part"

            head = client.head(url)
            head.raise_for_status()
            expected_bytes = int(head.headers.get("content-length", "0"))

            if target.is_file() and expected_bytes > 0 and target.stat().st_size == expected_bytes:
                print(f"[skip] {fname} already downloaded ({expected_bytes / 1e6:.2f} MB).")
                local_paths.append(target)
                continue

            print(f"[download] {fname} ({expected_bytes / 1e6:.2f} MB) -> {target}")
            for attempt in range(1, 5):
                downloaded = tmp_target.stat().st_size if tmp_target.is_file() else 0
                headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
                mode = "ab" if downloaded > 0 else "wb"
                next_report = downloaded + 25 * 1024 * 1024
                try:
                    with client.stream("GET", url, headers=headers) as resp:
                        if resp.status_code == 200 and downloaded > 0:
                            downloaded = 0
                            mode = "wb"
                        elif resp.status_code not in (200, 206):
                            resp.raise_for_status()
                        with tmp_target.open(mode) as out_f:
                            for chunk in resp.iter_bytes(chunk_size=1 << 20):
                                out_f.write(chunk)
                                downloaded += len(chunk)
                                if downloaded >= next_report:
                                    pct = (
                                        100.0 * downloaded / expected_bytes
                                        if expected_bytes > 0
                                        else 0.0
                                    )
                                    print(f"  ... {downloaded / 1e6:.1f} MB ({pct:.1f}%)")
                                    next_report += 25 * 1024 * 1024
                    break
                except (httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ConnectError) as exc:
                    print(f"  [retry {attempt}/4] transient error: {exc}")
                    if attempt == 4:
                        raise

            if expected_bytes > 0 and tmp_target.stat().st_size != expected_bytes:
                raise RuntimeError(
                    f"Size mismatch for {fname}: got {tmp_target.stat().st_size}, "
                    f"expected {expected_bytes}."
                )
            tmp_target.replace(target)
            print(f"  [done] {fname} ({target.stat().st_size / 1e6:.2f} MB)")
            local_paths.append(target)
    return local_paths


def _downsample_2x2(arr_2d: np.ndarray, target_size: int) -> np.ndarray:
    src_n = arr_2d.shape[-1]
    if src_n == target_size:
        return arr_2d
    factor = src_n // target_size
    if factor * target_size != src_n:
        raise ValueError(f"Cannot downsample {src_n} to {target_size} cleanly.")
    n_samples = arr_2d.shape[0]
    return (
        arr_2d.reshape(n_samples, target_size, factor, target_size, factor)
        .mean(axis=(2, 4))
        .astype(np.float64)
    )


def _load_pdebench_conductivities(shard_paths: list[Path], target_grid: int) -> np.ndarray:
    k_chunks: list[np.ndarray] = []

    for path in shard_paths:
        table = pq.read_table(path, columns=[COL_K])
        k_list = table[COL_K].to_pylist()
        k_flat = np.asarray(k_list, dtype=np.float64)

        n_rows, n_cells = k_flat.shape
        src_n = int(round(math.sqrt(n_cells)))
        if src_n * src_n != n_cells:
            raise ValueError(f"Unexpected cell shape in {path.name}: K={k_flat.shape}")
        k_2d = k_flat.reshape(n_rows, src_n, src_n)

        k_ds = _downsample_2x2(k_2d, target_grid)
        if np.any(k_ds <= 0.0) or not np.all(np.isfinite(k_ds)):
            raise ValueError(f"Invalid K<=0 or non-finite values detected in {path.name}.")

        k_chunks.append(k_ds)
        print(
            f"[parsed] {path.name}: {n_rows} K fields "
            f"({src_n}x{src_n} -> {target_grid}x{target_grid})"
        )

    return np.concatenate(k_chunks, axis=0)


def _solve_consistent_fields(
    K_arr: np.ndarray,
    f_arr: np.ndarray,
    bc_arr: np.ndarray,
    sample_ids: list[str],
    regime: str,
    solver: DarcySparseSolver,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact DarcySparseSolver solutions for consistent gate/solver physics."""
    count, n, _ = K_arr.shape
    u_arr = np.empty((count, n, n), dtype=np.float64)
    ms_arr = np.empty(count, dtype=np.float64)
    res_arr = np.empty(count, dtype=np.float64)
    for idx in range(count):
        inp = PhysicsInput(
            K=K_arr[idx],
            f=f_arr[idx],
            bc_values=bc_arr[idx],
            sample_id=sample_ids[idx],
            regime=regime,
        )
        sol = solver.solve(inp)
        if not sol.converged:
            raise RuntimeError(f"Solver failed on {sample_ids[idx]}: res={sol.residual_norm}")
        u_arr[idx] = sol.field
        ms_arr[idx] = sol.solve_time_ms
        res_arr[idx] = sol.residual_norm
    return u_arr, ms_arr, float(np.max(res_arr))


def _save_split_npz(
    out_path: Path,
    sample_ids: list[str],
    regime: str,
    K_arr: np.ndarray,
    f_arr: np.ndarray,
    bc_arr: np.ndarray,
    u_arr: np.ndarray,
    solve_ms_arr: np.ndarray,
    solver_res_max: float,
    root: Path,
) -> dict[str, Any]:
    contrast_arr = np.max(K_arr, axis=(1, 2)) / np.min(K_arr, axis=(1, 2))
    np.savez_compressed(
        out_path,
        sample_ids=np.array(sample_ids, dtype="U32"),
        regime=np.array([regime] * len(sample_ids), dtype="U16"),
        K=K_arr,
        f=f_arr,
        bc_values=bc_arr,
        u_exact=u_arr,
        contrast_ratio=contrast_arr,
        solve_time_ms=solve_ms_arr,
    )
    return {
        "regime": regime,
        "count": int(len(sample_ids)),
        "grid_size": int(K_arr.shape[1]),
        "file": str(out_path.relative_to(root)).replace("\\", "/"),
        "sha256": _sha256_file(out_path),
        "contrast_min": float(np.min(contrast_arr)),
        "contrast_median": float(np.median(contrast_arr)),
        "contrast_max": float(np.max(contrast_arr)),
        "solver_residual_max": float(solver_res_max),
        "solve_ms_median": float(np.median(solve_ms_arr)),
    }


def main() -> int:
    root = resolve_repo_root()
    cfg = load_config(root / "configs" / "darcy_pdebench_10k.toml")
    grid_size = cfg.experiment.grid_size
    ext_dir = root / "artifacts" / "external" / "pdebench_darcy_beta1.0"
    data_dir = root / cfg.dataset.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = _download_parquet_shards(ext_dir)
    K_all = _load_pdebench_conductivities(shard_paths, target_grid=grid_size)
    raw_pb = int(K_all.shape[0])

    # Deduplicate identical conductivity fields K so train/val/cal/test_id stay strictly disjoint
    seen_k: set[str] = set()
    keep_idx: list[int] = []
    for i in range(raw_pb):
        hk = hashlib.sha256(K_all[i].tobytes()).hexdigest()
        if hk not in seen_k:
            seen_k.add(hk)
            keep_idx.append(i)
    K_all = K_all[keep_idx]
    total_pb = int(K_all.shape[0])
    print(f"[dedup] raw={raw_pb}, unique_K={total_pb}, removed_dups={raw_pb - total_pb}")

    needed_id = cfg.dataset.train + cfg.dataset.val + cfg.dataset.cal + cfg.dataset.test_id
    if total_pb < needed_id:
        raise RuntimeError(f"Expected >= {needed_id} unique PDEBench samples, got {total_pb}.")

    rng = np.random.default_rng(cfg.experiment.seed)
    perm = rng.permutation(total_pb)
    K_all = K_all[perm]

    # PDEBench 2D Darcy Flow beta=1.0 uses uniform forcing f=1.0 and zero Dirichlet BCs.
    # Re-solve with DarcySparseSolver so labels match the gate and fallback discretization.
    solver = DarcySparseSolver()
    f_ones = np.ones((needed_id, grid_size, grid_size), dtype=np.float64)
    bc_zeros = np.zeros((needed_id, grid_size, grid_size), dtype=np.float64)

    manifest_splits: dict[str, Any] = {}
    cursor = 0
    for split_name, count in (
        ("train", cfg.dataset.train),
        ("val", cfg.dataset.val),
        ("cal", cfg.dataset.cal),
        ("test_id", cfg.dataset.test_id),
    ):
        sl = slice(cursor, cursor + count)
        cursor += count
        sids = [f"pdebench_{split_name}_{i:05d}" for i in range(count)]
        u_arr, ms_arr, res_max = _solve_consistent_fields(
            K_arr=K_all[sl],
            f_arr=f_ones[sl],
            bc_arr=bc_zeros[sl],
            sample_ids=sids,
            regime="id",
            solver=solver,
        )
        manifest_splits[split_name] = _save_split_npz(
            out_path=data_dir / f"{split_name}.npz",
            sample_ids=sids,
            regime="id",
            K_arr=K_all[sl],
            f_arr=f_ones[sl],
            bc_arr=bc_zeros[sl],
            u_arr=u_arr,
            solve_ms_arr=ms_arr,
            solver_res_max=res_max,
            root=root,
        )
        print(
            f"[saved] {split_name}.npz ({count} PDEBench K fields, "
            f"re-solved max_res={res_max:.2e})"
        )

    # Generate Near-OOD and Far-OOD stress splits with exact SciPy solver (total = 10,000)
    master_ss = np.random.SeedSequence(cfg.experiment.seed + 777)
    ood_seeds = master_ss.spawn(2)
    for (split_name, regime, count), seed_seq in zip(
        (
            ("test_near_ood", "near_ood", cfg.dataset.test_near_ood),
            ("test_far_ood", "far_ood", cfg.dataset.test_far_ood),
        ),
        ood_seeds,
        strict=True,
    ):
        ood_rng = np.random.default_rng(seed_seq)
        K_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        f_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        bc_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        u_arr = np.empty((count, grid_size, grid_size), dtype=np.float64)
        ms_arr = np.empty(count, dtype=np.float64)
        res_arr = np.empty(count, dtype=np.float64)
        sids: list[str] = []

        for idx in range(count):
            sid = f"{split_name}_{idx:05d}"
            inp = sample_parametric_input(
                regime=regime, grid_size=grid_size, rng=ood_rng, sample_id=sid
            )
            sol = solver.solve(inp)
            if not sol.converged:
                raise RuntimeError(f"Solver failed on {sid}: res={sol.residual_norm}")
            K_arr[idx] = inp.K
            f_arr[idx] = inp.f
            bc_arr[idx] = inp.bc_values
            u_arr[idx] = sol.field
            ms_arr[idx] = sol.solve_time_ms
            res_arr[idx] = sol.residual_norm
            sids.append(sid)

        manifest_splits[split_name] = _save_split_npz(
            out_path=data_dir / f"{split_name}.npz",
            sample_ids=sids,
            regime=regime,
            K_arr=K_arr,
            f_arr=f_arr,
            bc_arr=bc_arr,
            u_arr=u_arr,
            solve_ms_arr=ms_arr,
            solver_res_max=float(np.max(res_arr)),
            root=root,
        )
        print(f"[saved] {split_name}.npz ({count} OOD stress samples)")

    assert_disjoint_splits(data_dir)
    train_ds = DarcyDataset(data_dir / "train.npz", split_name="train")
    stats = train_ds.compute_normalization_stats()

    manifest = {
        "experiment": cfg.experiment.name,
        "source": "Nionio/PDEBench_2D_DarcyFlow_beta1.0 (CC-BY-4.0, doi:10.18419/darus-2986)",
        "discretization": "DarcySparseSolver 5-pt harmonic FVM on real PDEBench K fields",
        "seed": cfg.experiment.seed,
        "grid_size": grid_size,
        "raw_pdebench_samples": raw_pb,
        "unique_pdebench_samples": total_pb,
        "total_samples": sum(s["count"] for s in manifest_splits.values()),
        "splits": manifest_splits,
        "train_feature_shape": list(train_ds.features.shape),
        "norm_out_mean": float(stats["out_mean"].item()),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== PDEBench 10k Preparation Complete ===")
    print(
        json.dumps(
            {"total_samples": manifest["total_samples"], "splits": manifest_splits},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
