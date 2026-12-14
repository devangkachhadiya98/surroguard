# SurroGuard v0.1 Progress Log

Chronological log of verified environment checks, commands executed, and measured outputs.

---

## 1. Environment Inspection (2026-12-14)

- **OS:** Microsoft Windows NT 10.0.26320.0 (Windows 11)
- **CPU:** 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz (8 cores, 16 logical processors)
- **RAM:** 15.71 GB
- **Disk (`C:`):** 83.98 GB free / 368.76 GB used
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB VRAM, Driver 621.47
- **Python:** Python 3.12.9 (`py -3.12`), CUDA 12.4 (`torch 2.6.0+cu124`, `torch.cuda.is_available() == True`)
- **Git:** 2.53.0.windows.2
- **Docker / WSL / `uv`:** Not installed on host (`docker`, `uv` not found; WSL1 disabled).

---

## 2. Milestone 1 — Core Protocols, `DarcyHeat2D` MMS Verification & Dataset Generation

### MMS Verification (`scripts/verify_solver.py`)
- `N=32` ($h=0.032258$): $L_2$ err = `4.6607e-04`, Rel $L_2$ = `9.3214e-04`, discrete residual = `3.03e-14`, `20.43 ms`
- `N=64` ($h=0.015873$): $L_2$ err = `1.1279e-04`, Rel $L_2$ = `2.2559e-04`, order = **`2.0007`**, discrete residual = `1.29e-13`, `12.82 ms`
- `N=128` ($h=0.007874$): $L_2$ err = `2.7753e-05`, Rel $L_2$ = `5.5505e-05`, order = **`2.0002`**, discrete residual = `5.29e-13`, `90.34 ms`
- Result: **PASSED**

### Deterministic Dataset Splits (`scripts/generate_data.py`)
- `train`: 1,200 ID samples, contrast `[2.00, 19.97]` (median `10.94`), max solver residual `2.31e-11`, sha256 `53546177ddf0a02b...`
- `val`: 250 ID samples, contrast `[2.11, 19.98]` (median `10.42`), max solver residual `9.92e-12`, sha256 `00d33ed722772e31...`
- `cal`: 300 ID samples, contrast `[2.00, 19.93]` (median `11.32`), max solver residual `2.60e-11`, sha256 `fb488596614308e7...`
- `test_id`: 300 ID samples, contrast `[2.00, 19.98]` (median `10.97`), max solver residual `1.07e-11`, sha256 `490ec8c08dde4022...`
- `test_near_ood`: 200 Near-OOD samples, contrast `[30.39, 99.48]` (median `63.40`), max solver residual `7.01e-12`, sha256 `ec504364307e02a1...`
- `test_far_ood`: 200 Far-OOD samples, contrast `[10.46, 276.72]` (median `30.67`), max solver residual `3.03e-11`, sha256 `7e4e49d4263afb61...`
- Split disjointness verified (`0` overlapping sample IDs or `(K, f)` fields).
- Unit tests (`tests/unit/`): `9 passed in 10.43s`.
