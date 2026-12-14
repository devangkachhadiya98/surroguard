"""SurrogateRunner implementations for PyTorch and ONNX Runtime."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from surroguard.core.protocols import PhysicsProblem
from surroguard.core.types import PhysicsInput, SurrogateResult


class PyTorchRunner:
    """In-process PyTorch SurrogateRunner."""

    def __init__(
        self,
        ckpt_path: str | Path,
        problem: PhysicsProblem,
        model_version: str = "darcy-unet-ens3-v0.1",
        device: str = "cpu",
    ) -> None:
        import torch

        from surroguard.models.export_onnx import load_pytorch_ensemble

        self._problem = problem
        self._model_version = model_version
        self._device = torch.device(device)
        self._model = load_pytorch_ensemble(ckpt_path).to(self._device)
        self._model.eval()

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def runtime_name(self) -> str:
        return f"PyTorch({self._device.type})"

    def predict(self, inputs: PhysicsInput) -> SurrogateResult:
        return self.predict_batch([inputs])[0]

    def predict_batch(self, inputs_list: list[PhysicsInput]) -> list[SurrogateResult]:
        import torch

        t0 = time.perf_counter()
        feats = np.stack([self._problem.build_features(inp) for inp in inputs_list], axis=0)
        x = torch.from_numpy(feats).to(self._device)
        with torch.no_grad():
            mean_t, std_t = self._model(x)
        mean_np = mean_t.cpu().numpy()[:, 0]
        std_np = std_t.cpu().numpy()[:, 0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(1, len(inputs_list))

        results: list[SurrogateResult] = []
        for i in range(len(inputs_list)):
            std_i = std_np[i].astype(np.float64)
            results.append(
                SurrogateResult(
                    mean_field=mean_np[i].astype(np.float64),
                    std_field=std_i,
                    uq_mean=float(np.mean(std_i)),
                    uq_max=float(np.max(std_i)),
                    inference_time_ms=per_item_ms,
                    model_version=self._model_version,
                    runtime_name=self.runtime_name,
                )
            )
        return results


class OnnxRunner:
    """ONNX Runtime CPU SurrogateRunner implementing SurrogateRunner protocol."""

    def __init__(
        self,
        onnx_path: str | Path,
        problem: PhysicsProblem,
        model_version: str = "darcy-unet-ens3-v0.1",
        intra_op_threads: int = 4,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
        self._problem = problem
        self._model_version = model_version

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = intra_op_threads
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def runtime_name(self) -> str:
        return "ONNXRuntime(CPUExecutionProvider)"

    def predict(self, inputs: PhysicsInput) -> SurrogateResult:
        return self.predict_batch([inputs])[0]

    def predict_batch(self, inputs_list: list[PhysicsInput]) -> list[SurrogateResult]:
        t0 = time.perf_counter()
        feats = np.stack([self._problem.build_features(inp) for inp in inputs_list], axis=0).astype(
            np.float32
        )
        mean_np, std_np = self._session.run(None, {self._input_name: feats})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(1, len(inputs_list))

        results: list[SurrogateResult] = []
        for i in range(len(inputs_list)):
            std_i = std_np[i, 0].astype(np.float64)
            results.append(
                SurrogateResult(
                    mean_field=mean_np[i, 0].astype(np.float64),
                    std_field=std_i,
                    uq_mean=float(np.mean(std_i)),
                    uq_max=float(np.max(std_i)),
                    inference_time_ms=per_item_ms,
                    model_version=self._model_version,
                    runtime_name=self.runtime_name,
                )
            )
        return results
