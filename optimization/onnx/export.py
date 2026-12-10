"""PyTorch -> ONNX export and ONNX Runtime numerical validation (README §8.2)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch


def export_onnx(model: torch.nn.Module, dummy: torch.Tensor, output_path: str | Path,
                input_names: list[str], output_names: list[str], opset: int = 17,
                dynamic_batch: bool = True) -> Path:
    """Export with a dynamic batch axis. Uses the TorchScript-based exporter, which
    produces a single self-contained file that ONNX Runtime and TensorRT both accept."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    axes = {n: {0: "batch"} for n in input_names + output_names} if dynamic_batch else None
    model.eval()
    with torch.no_grad():
        torch.onnx.export(model, (dummy,), str(output_path), input_names=input_names,
                          output_names=output_names, dynamic_axes=axes, opset_version=opset,
                          do_constant_folding=True, dynamo=False)
    import onnx

    onnx.checker.check_model(str(output_path))
    return output_path


def ort_session(path: str | Path, threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), so, providers=providers)


def validate_consistency(model: torch.nn.Module, onnx_path: str | Path, inputs: torch.Tensor,
                         atol: float = 1e-4, output_index: int = 0) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime outputs on the same inputs."""
    model.eval()
    with torch.no_grad():
        ref = model(inputs)
    ref = ref[output_index] if isinstance(ref, (tuple, list)) else ref
    ref = ref.float().numpy()
    sess = ort_session(onnx_path)
    got = sess.run(None, {sess.get_inputs()[0].name: inputs.numpy()})[output_index].astype(np.float32)
    diff = np.abs(ref - got)
    result = {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "atol": atol,
        "passed": bool(diff.max() <= atol),
    }
    if ref.ndim == 2 and ref.shape[1] > 1:
        result["argmax_agreement"] = float((ref.argmax(1) == got.argmax(1)).mean())
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Export a registered foundation model to ONNX")
    p.add_argument("--model", required=True, choices=["dinov2", "clip", "sam"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    from foundation_models.registry import build_model

    print(build_model(a.model, a.checkpoint).export(a.output))


if __name__ == "__main__":
    main()
