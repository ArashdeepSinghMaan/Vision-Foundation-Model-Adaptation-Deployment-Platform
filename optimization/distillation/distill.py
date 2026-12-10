"""Teacher-student knowledge distillation (README §8.5).

Teacher: an adapted ViT checkpoint. Student: a compact CNN. Two students are trained with
identical data, schedule and seed - one on labels only, one with the distillation loss
  L = alpha * T^2 * KL(softmax(t/T) || softmax(s/T)) + (1 - alpha) * CE(s, y)
- so the effect of distillation is isolated. Both are compared with the teacher on size,
accuracy (overall and per condition), latency and throughput.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F
from torch import nn

from common.utils import LatencyStats, hardware_info, peak_rss_mb, save_json, set_seed
from data_engine.dataloaders.loaders import stream_loader
from evaluation.evaluator import evaluate_predictions, run_inference


class StudentCNN(nn.Module):
    def __init__(self, num_classes: int, width: int = 32) -> None:
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, groups=o, bias=False), nn.Conv2d(o, o, 1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, width), block(width, width * 2), block(width * 2, width * 4),
                                      block(width * 4, width * 4))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(width * 4, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def kd_loss(student_logits, teacher_logits, y, T: float, alpha: float):
    soft = F.kl_div(F.log_softmax(student_logits / T, -1), F.softmax(teacher_logits / T, -1),
                    reduction="batchmean") * T * T
    return alpha * soft + (1 - alpha) * F.cross_entropy(student_logits, y)


def train_student(teacher, num_classes, epochs, lr, T, alpha, use_kd, seed, image_size):
    set_seed(seed)
    s = StudentCNN(num_classes)
    opt = torch.optim.AdamW(s.parameters(), lr=lr, weight_decay=0.01)
    loader = stream_loader("data/shards", "train", 64, image_size, train=True, shuffle_buffer=1000, seed=seed)
    n_steps = epochs * (4939 // 64 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps)
    t0 = time.perf_counter()
    hist, step = [], 0
    for ep in range(epochs):
        loader.dataset.set_epoch(ep)
        s.train()
        tot, n = 0.0, 0
        for x, y, _ in loader:
            out = s(x)
            if use_kd:
                with torch.no_grad():
                    t_logits = teacher(x)
                loss = kd_loss(out, t_logits, y, T, alpha)
            else:
                loss = F.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step < n_steps - 1:
                sched.step()
            step += 1
            tot += loss.item() * len(y)
            n += len(y)
        hist.append(round(tot / n, 4))
        print(f"  student kd={use_kd} epoch {ep + 1} loss {hist[-1]}", flush=True)
    return s.eval(), time.perf_counter() - t0, hist


def latency(model, image_size, iters=300):
    x1 = torch.randn(1, 3, image_size, image_size)
    x64 = torch.randn(64, 3, image_size, image_size)
    with torch.inference_mode():
        for _ in range(20):
            model(x1)
        st = LatencyStats()
        for _ in range(iters):
            t = time.perf_counter()
            model(x1)
            st.add((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        for _ in range(10):
            model(x64)
        tput = 640 / (time.perf_counter() - t)
    return st.summary(), round(tput, 1)


def main() -> None:
    from optimization.onnx.export_classifier import load_trained

    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--temperature", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--out", default="results/optimization/distillation.json")
    a = p.parse_args()
    torch.set_num_threads(2)
    teacher, cfg = load_trained(a.teacher)
    size = cfg["dataset"]["image_size"]
    classes = json.load(open("data/shards/metadata/manifest.json"))["classes"]
    test = lambda: stream_loader("data/shards", "test", 256, size)  # noqa: E731

    def summarise(name, model, train_s=None, hist=None):
        pr = run_inference(model, test())
        met = evaluate_predictions(pr, len(classes), classes)
        lat, tput = latency(model, size)
        n = sum(p.numel() for p in model.parameters())
        return {"model": name, "parameters": n, "size_mb_fp32": round(n * 4 / 2**20, 3),
                "accuracy": round(met["overall"]["accuracy"], 4), "f1": round(met["overall"]["f1"], 4),
                "per_condition_accuracy": {c: round(m["accuracy"], 4) for c, m in met["per_condition"].items()},
                "latency_batch1": lat, "throughput_batch64_sps": tput,
                "train_seconds": round(train_s, 1) if train_s else None, "loss_history": hist}

    results = [summarise("teacher_vit", teacher)]
    for kd in (False, True):
        s, secs, hist = train_student(teacher, len(classes), a.epochs, a.lr, a.temperature, a.alpha, kd, 42, size)
        results.append(summarise("student_cnn_kd" if kd else "student_cnn_labels_only", s, secs, hist))
        torch.save(s.state_dict(), f"results/checkpoints/{results[-1]['model']}.pt")
    save_json({"teacher_checkpoint": a.teacher, "epochs": a.epochs, "temperature": a.temperature, "alpha": a.alpha,
               "hardware": hardware_info(), "peak_rss_mb": round(peak_rss_mb(), 1), "results": results}, a.out)
    for r in results:
        print(json.dumps({k: r[k] for k in ("model", "parameters", "accuracy", "throughput_batch64_sps")}))


if __name__ == "__main__":
    main()
