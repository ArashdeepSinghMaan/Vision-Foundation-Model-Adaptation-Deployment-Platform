"""Fused GPU preprocessing kernel (CuPy RawKernel) - README §8.4.

Replaces the chain uint8 HWC BGR -> float -> /255 -> RGB swap -> (x-mean)/std -> CHW,
which in PyTorch is 4-5 separate kernels with intermediate tensors, by one kernel that
reads each input byte once and writes each output float once.

Thread mapping: one thread per output element (n, c, y, x). Reads are strided by 3
(interleaved HWC) while writes are fully coalesced along x within each channel plane;
the alternative mapping (one thread per pixel, writing 3 planes) has coalesced reads but
three strided write streams. Benchmark both on the target GPU with Nsight Compute
(``ncu --set full``) before choosing.

STATUS: not executed in the development environment (no NVIDIA GPU). Run
``python -m optimization.profiling.cuda_kernels.fused_preprocess`` on a CUDA machine;
the script verifies against the PyTorch reference before timing.
"""
from __future__ import annotations

import json

KERNEL = r"""
extern "C" __global__
void fused_preprocess(const unsigned char* __restrict__ src,   // [N, H, W, 3] BGR
                      float* __restrict__ dst,                 // [N, 3, H, W] RGB normalised
                      const int N, const int H, const int W,
                      const float m0, const float m1, const float m2,
                      const float is0, const float is1, const float is2) {
    const long total = (long)N * 3 * H * W;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int x = idx % W;
    const int y = (idx / W) % H;
    const int c = (idx / ((long)W * H)) % 3;
    const int n = idx / ((long)3 * W * H);
    const unsigned char v = src[(((long)n * H + y) * W + x) * 3 + (2 - c)];   // BGR -> RGB
    const float mean = c == 0 ? m0 : (c == 1 ? m1 : m2);
    const float istd = c == 0 ? is0 : (c == 1 ? is1 : is2);
    dst[idx] = (v * (1.0f / 255.0f) - mean) * istd;
}
"""


def fused_preprocess_gpu(batch_u8_bgr, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    import cupy as cp

    kern = cp.RawKernel(KERNEL, "fused_preprocess")
    n, h, w, _ = batch_u8_bgr.shape
    out = cp.empty((n, 3, h, w), dtype=cp.float32)
    total = n * 3 * h * w
    threads = 256
    kern(((total + threads - 1) // threads,), (threads,),
         (batch_u8_bgr, out, cp.int32(n), cp.int32(h), cp.int32(w),
          *[cp.float32(m) for m in mean], *[cp.float32(1 / s) for s in std]))
    return out


def torch_reference(batch_u8_bgr_torch, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    import torch

    x = batch_u8_bgr_torch.flip(-1).permute(0, 3, 1, 2).float().div(255)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def benchmark(n: int = 64, h: int = 518, w: int = 518, iters: int = 200) -> dict:
    import cupy as cp
    import torch

    src = cp.random.randint(0, 256, (n, h, w, 3), dtype=cp.uint8)
    src_t = torch.as_tensor(src, device="cuda")
    ref = torch_reference(src_t)
    got = torch.as_tensor(fused_preprocess_gpu(src), device="cuda")
    max_diff = float((ref - got).abs().max())

    def timeit(fn):
        for _ in range(10):
            fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    t_ref = timeit(lambda: torch_reference(src_t))
    t_fused = timeit(lambda: fused_preprocess_gpu(src))
    bytes_moved = n * h * w * 3 * (1 + 4)
    return {"shape": [n, h, w], "max_abs_diff": max_diff, "torch_ms": round(t_ref, 4),
            "fused_ms": round(t_fused, 4), "speedup": round(t_ref / t_fused, 2),
            "fused_effective_bandwidth_GBps": round(bytes_moved / (t_fused / 1000) / 1e9, 1),
            "gpu": torch.cuda.get_device_name(0)}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
