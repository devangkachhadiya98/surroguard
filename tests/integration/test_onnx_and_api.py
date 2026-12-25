"""Integration tests for ONNX parity, FastAPI, SQLite OOD queue, and Dashboard isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from surroguard.api.main import create_app
from surroguard.core.config import resolve_repo_root
from surroguard.core.types import PhysicsInput
from surroguard.data.generator import sample_parametric_input
from surroguard.gate.conformal import SplitConformalGate
from surroguard.models.export_onnx import export_ensemble_to_onnx, verify_onnx_parity_and_latency
from surroguard.models.unet import EnsembleUNet, UNet2D
from surroguard.physics.darcy_heat_2d import DarcyHeat2DProblem, DarcySparseSolver


def _create_tiny_artifacts(tmp_path: Path, grid_size: int = 16) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(10)
    members = [UNet2D(in_channels=6, base_channels=8) for _ in range(2)]
    ens = EnsembleUNet(members).eval()
    onnx_path = export_ensemble_to_onnx(ens, tmp_path / "tiny.onnx", grid_size=grid_size)

    parity = verify_onnx_parity_and_latency(
        ens, onnx_path, val_ds=None, grid_size=grid_size, warmup_runs=1, bench_runs=2
    )
    assert parity["parity"]["parity_passed_1e4"] is True

    # Calibrate tiny gate on synthetic features
    val_x = rng.normal(loc=-4.0, scale=0.4, size=(40, 4))
    val_err = np.full(40, 0.02)
    cal_x = rng.normal(loc=-4.0, scale=0.4, size=(40, 4))
    cal_err = np.full(40, 0.02)
    gate = SplitConformalGate.fit_and_calibrate(
        val_features=val_x,
        val_errors=val_err,
        cal_features=cal_x,
        cal_errors=cal_err,
        default_alpha=0.05,
    )
    cal_path = gate.save(tmp_path / "gate.json")
    db_path = tmp_path / "test.db"
    return onnx_path, cal_path, db_path


def test_ready_returns_503_when_onnx_missing_or_corrupt(tmp_path: Path) -> None:
    _, cal_path, db_path = _create_tiny_artifacts(tmp_path, grid_size=16)

    # Missing ONNX
    app_missing = create_app(
        onnx_path=tmp_path / "does_not_exist.onnx",
        calibration_path=cal_path,
        db_path=db_path,
        grid_size_override=16,
    )
    with TestClient(app_missing) as client:
        assert client.get("/health").status_code == 200
        r = client.get("/ready")
        assert r.status_code == 503
        assert r.json()["ready"] is False

    # Corrupt ONNX
    corrupt_path = tmp_path / "corrupt.onnx"
    corrupt_path.write_bytes(b"not a valid onnx protobuf")
    app_corrupt = create_app(
        onnx_path=corrupt_path,
        calibration_path=cal_path,
        db_path=tmp_path / "test2.db",
        grid_size_override=16,
    )
    with TestClient(app_corrupt) as client:
        assert client.get("/ready").status_code == 503


def test_api_end_to_end_routing_validation_ood_and_metrics(tmp_path: Path) -> None:
    onnx_path, cal_path, db_path = _create_tiny_artifacts(tmp_path, grid_size=16)
    app = create_app(
        onnx_path=onnx_path,
        calibration_path=cal_path,
        db_path=db_path,
        reports_dir=tmp_path,
        grid_size_override=16,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready_resp = client.get("/ready")
        assert ready_resp.status_code == 200
        assert ready_resp.json()["ready"] is True

        # 422 on NaN / negative K / wrong shape / batch > 32
        bad_nan = {
            "fields": {
                "K": [[1.0] * 16 for _ in range(16)],
                "f": [[0.0] * 16 for _ in range(16)],
                "bc_values": [[0.0] * 16 for _ in range(16)],
            }
        }
        bad_nan["fields"]["K"][0][0] = -1.0
        assert client.post("/api/v1/predict", json=bad_nan).status_code == 422

        bad_shape = {
            "fields": {
                "K": [[1.0] * 8 for _ in range(8)],
                "f": [[0.0] * 8 for _ in range(8)],
                "bc_values": [[0.0] * 8 for _ in range(8)],
            }
        }
        assert client.post("/api/v1/predict", json=bad_shape).status_code == 422

        bad_batch = {"items": [{"parametric": {"regime": "id", "seed": i}} for i in range(33)]}
        assert client.post("/api/v1/predict/batch", json=bad_batch).status_code == 422

        # High tolerance -> FAST_PATH
        fast_resp = client.post(
            "/api/v1/predict",
            json={
                "parametric": {"regime": "id", "seed": 1},
                "tolerance_eps": 5.0,
                "include_fields": True,
            },
        )
        assert fast_resp.status_code == 200
        fast_data = fast_resp.json()
        assert fast_data["route_taken"] == "FAST_PATH"
        assert fast_data["fields"] is not None

        # Low tolerance Far-OOD -> FALLBACK_PATH & OOD queue insertion
        slow_resp = client.post(
            "/api/v1/predict",
            json={
                "parametric": {"regime": "far_ood", "seed": 9},
                "tolerance_eps": 0.005,
                "include_fields": False,
            },
        )
        assert slow_resp.status_code == 200
        slow_data = slow_resp.json()
        assert slow_data["route_taken"] == "FALLBACK_PATH"
        req_id = slow_data["request_id"]

        # Retrieve persisted record via both /requests/{id} and /jobs/{id}
        assert client.get(f"/api/v1/requests/{req_id}").status_code == 200
        assert client.get(f"/api/v1/jobs/{req_id}").status_code == 200

        # OOD queue contains exactly 1 PENDING record
        ood_resp = client.get("/api/v1/ood-queue", params={"status": "PENDING"})
        assert ood_resp.status_code == 200
        assert ood_resp.json()["total"] == 1
        assert ood_resp.json()["items"][0]["request_id"] == req_id

        # Batch inference
        batch_resp = client.post(
            "/api/v1/predict/batch",
            json={
                "items": [
                    {"parametric": {"regime": "id", "seed": 2}, "tolerance_eps": 5.0},
                    {"parametric": {"regime": "far_ood", "seed": 3}, "tolerance_eps": 0.005},
                ]
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 2

        # Prometheus metrics
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "surroguard_requests_total" in metrics_resp.text
        assert "surroguard_ood_queue_depth" in metrics_resp.text

        # Models endpoint
        models_resp = client.get("/api/v1/models")
        assert models_resp.status_code == 200
        assert len(models_resp.json()["items"]) == 1


def test_dashboard_is_strict_http_client() -> None:
    dash_path = resolve_repo_root() / "dashboard" / "app.py"
    tree = ast.parse(dash_path.read_text(encoding="utf-8"))
    forbidden_roots = {"surroguard", "torch", "onnx", "onnxruntime", "scipy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots


def test_real_trained_artifacts_if_present(tmp_path: Path) -> None:
    root = resolve_repo_root()
    onnx_path = root / "artifacts" / "models" / "surroguard_ensemble.onnx"
    cal_path = root / "artifacts" / "models" / "gate_calibration.json"
    if not (onnx_path.is_file() and cal_path.is_file()):
        return

    app = create_app(
        onnx_path=onnx_path,
        calibration_path=cal_path,
        db_path=tmp_path / "real.db",
    )
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        r = client.post(
            "/api/v1/predict",
            json={"parametric": {"regime": "id", "seed": 100}, "tolerance_eps": 0.05},
        )
        assert r.status_code == 200

        # Verify exact solver fallback field matches DarcySparseSolver when forced
        inp: PhysicsInput = sample_parametric_input("far_ood", 64, np.random.default_rng(77))
        exact = DarcySparseSolver().solve(inp).field
        r_fb = client.post(
            "/api/v1/predict",
            json={
                "fields": {
                    "K": inp.K.tolist(),
                    "f": inp.f.tolist(),
                    "bc_values": inp.bc_values.tolist(),
                    "regime": "far_ood",
                },
                "tolerance_eps": 0.001,
                "include_fields": True,
            },
        )
        assert r_fb.status_code == 200
        body = r_fb.json()
        assert body["route_taken"] == "FALLBACK_PATH"
        np.testing.assert_allclose(np.asarray(body["fields"]["served_field"]), exact, atol=1e-5)
        # Check residual of exact fallback is near zero
        rep = DarcyHeat2DProblem(64).compute_residual(inp, exact)
        assert rep.pde_residual < 1e-10


def test_onnx_hard_dirichlet_bc_enforcement(tmp_path: Path) -> None:
    import onnxruntime as ort

    grid_size = 16
    members = [UNet2D(in_channels=6, base_channels=8) for _ in range(2)]
    ens = EnsembleUNet(members).eval()
    onnx_path = export_ensemble_to_onnx(ens, tmp_path / "hard_bc.onnx", grid_size=grid_size)

    inp = sample_parametric_input("id", grid_size, np.random.default_rng(17), bc_gradient=1.5)
    problem = DarcyHeat2DProblem(grid_size)
    feats = problem.build_features(inp)[None, ...]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mean_np, _ = sess.run(None, {"inputs": feats.astype(np.float32)})
    pred = mean_np[0, 0]
    bc_mask = feats[0, 2] > 0.5
    max_bc_err = float(np.max(np.abs(pred[bc_mask] - inp.bc_values[bc_mask])))
    assert max_bc_err < 1e-5
