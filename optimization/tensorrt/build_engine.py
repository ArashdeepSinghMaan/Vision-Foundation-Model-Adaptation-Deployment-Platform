"""ONNX -> TensorRT engine builder with FP32 / FP16 / INT8 (README §8.2-8.3).

STATUS: written for TensorRT 10.x; not executed in the development environment (no
NVIDIA GPU / TensorRT). Intended targets: RTX 4060, Quadro P6000, Jetson AGX Orin.
Note: the P6000 (Pascal, sm_61) has no Tensor Cores and very low FP16 throughput, so
expect little or no FP16 gain there; INT8 (DP4A) is supported.

Usage:
  python -m optimization.tensorrt.build_engine --onnx results/optimization/terrain_vit_fp32.onnx \
      --precision fp16 --engine results/optimization/terrain_vit_fp16.plan
  python -m optimization.tensorrt.build_engine ... --precision int8 --calib-samples 512
Then validate with ``--validate`` (compares engine output against ONNX Runtime).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build(onnx_path: str, engine_path: str, precision: str = "fp16", image_size: int = 64,
          min_batch: int = 1, opt_batch: int = 16, max_batch: int = 64, calib: list[np.ndarray] | None = None,
          workspace_gb: float = 2.0) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    profile = builder.create_optimization_profile()
    name = network.get_input(0).name
    shape = (3, image_size, image_size)
    profile.set_shape(name, (min_batch, *shape), (opt_batch, *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)
    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        if calib is None:
            raise ValueError("INT8 needs calibration batches")
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = _make_calibrator(calib, Path(engine_path).with_suffix(".calib.cache"))
        config.set_calibration_profile(profile)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("engine build failed")
    Path(engine_path).write_bytes(engine)
    return Path(engine_path)


def _make_calibrator(batches: list[np.ndarray], cache: Path):
    import tensorrt as trt
    import torch

    class Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self) -> None:
            super().__init__()
            self.batches = iter(batches)
            self.size = batches[0].shape[0]
            self.buf = None

        def get_batch_size(self):
            return self.size

        def get_batch(self, names):
            b = next(self.batches, None)
            if b is None or b.shape[0] != self.size:
                return None
            self.buf = torch.from_numpy(b).cuda()
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return cache.read_bytes() if cache.exists() else None

        def write_calibration_cache(self, data):
            cache.write_bytes(bytes(data))

    return Calibrator()


def run_engine(engine_path: str, x: np.ndarray) -> dict[str, np.ndarray]:
    """Execute an engine with torch-allocated buffers (TensorRT 10 tensor API)."""
    import tensorrt as trt
    import torch

    rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = rt.deserialize_cuda_engine(Path(engine_path).read_bytes())
    ctx = engine.create_execution_context()
    outputs = {}
    inp = torch.from_numpy(x).cuda()
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
            ctx.set_input_shape(n, tuple(inp.shape))
            ctx.set_tensor_address(n, inp.data_ptr())
    for i in range(engine.num_io_tensors):
        n = engine.get_tensor_name(i)
        if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
            t = torch.empty(tuple(ctx.get_tensor_shape(n)), dtype=torch.float32, device="cuda")
            ctx.set_tensor_address(n, t.data_ptr())
            outputs[n] = t
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {k: v.cpu().numpy() for k, v in outputs.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--calib-samples", type=int, default=512)
    p.add_argument("--validate", action="store_true")
    a = p.parse_args()
    calib = None
    if a.precision == "int8":
        from optimization.quantization.convert import calibration_batches

        calib = calibration_batches("data/shards", "train", a.calib_samples, a.image_size, batch=16)
    build(a.onnx, a.engine, a.precision, a.image_size, calib=calib)
    if a.validate:
        from optimization.onnx.export import ort_session

        x = np.random.default_rng(0).standard_normal((8, 3, a.image_size, a.image_size)).astype(np.float32)
        ref = ort_session(a.onnx).run(["logits"], {"pixel_values": x})[0]
        got = run_engine(a.engine, x)["logits"]
        print(json.dumps({"max_abs_diff": float(np.abs(ref - got).max()),
                          "argmax_agreement": float((ref.argmax(1) == got.argmax(1)).mean())}))


if __name__ == "__main__":
    main()
