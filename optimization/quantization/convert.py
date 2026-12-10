"""Precision conversion of ONNX models (README §8.3).

* FP16: weights and activations cast to float16 (I/O kept FP32).
* INT8 dynamic: weight-only INT8 for MatMul/Gemm, activations quantised on the fly.
* INT8 static (QDQ): weights and activations INT8, activation ranges calibrated on real
  training images (MinMax over ``n_calib`` samples).
TensorRT INT8 uses its own calibrator - see optimization/tensorrt/build_engine.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx


def to_fp16(src: str | Path, dst: str | Path) -> Path:
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(m, str(dst))
    return Path(dst)


def to_int8_dynamic(src: str | Path, dst: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    return Path(dst)


class _Reader:
    def __init__(self, batches: list[np.ndarray], name: str) -> None:
        self.it = iter([{name: b} for b in batches])

    def get_next(self):
        return next(self.it, None)

    def rewind(self):  # pragma: no cover - required by some ORT versions
        pass


def calibration_batches(shard_root: str, split: str, n: int, image_size: int, batch: int = 32) -> list[np.ndarray]:
    from data_engine.dataloaders.loaders import stream_loader

    out, seen = [], 0
    for x, _, _ in stream_loader(shard_root, split, batch, image_size):
        out.append(x.numpy())
        seen += len(x)
        if seen >= n:
            break
    return out


def to_int8_static(src: str | Path, dst: str | Path, calib: list[np.ndarray]) -> Path:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = Path(dst).with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre))
    name = onnx.load(str(pre)).graph.input[0].name
    quantize_static(str(pre), str(dst), _Reader(calib, name), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["MatMul", "Gemm", "Conv"])
    pre.unlink()
    return Path(dst)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fp32", default="results/optimization/terrain_vit_fp32.onnx")
    p.add_argument("--shards", default="data/shards")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--n-calib", type=int, default=512)
    a = p.parse_args()
    base = Path(a.fp32)
    print(to_fp16(base, base.with_name(base.name.replace("fp32", "fp16"))))
    print(to_int8_dynamic(base, base.with_name(base.name.replace("fp32", "int8_dynamic"))))
    calib = calibration_batches(a.shards, "train", a.n_calib, a.image_size)
    print(to_int8_static(base, base.with_name(base.name.replace("fp32", "int8_static")), calib))


if __name__ == "__main__":
    main()
