"""Sharded storage (README §5.5) in WebDataset-compatible tar format.

Each sample is stored as ``<key>.jpg`` + ``<key>.json`` inside ``shard_XXXXX.tar``. The
files are readable by ``webdataset`` and ``ray.data.read_webdataset`` as well as by the
streaming reader below, which never loads more than one shard plus a shuffle buffer.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from common.utils import save_json


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0  # deterministic shards
    tar.addfile(info, io.BytesIO(data))


def write_shards(root: str | Path, samples: list[dict[str, Any]], out_dir: str | Path,
                 samples_per_shard: int = 1000, classes: list[str] | None = None) -> dict[str, Any]:
    """Write validated samples (records from clean_samples.jsonl) into per-split shards,
    plus metadata/manifest.json and metadata/dataset_statistics.json."""
    root, out_dir = Path(root), Path(out_dir)
    by_split: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        by_split.setdefault(s["split"], []).append(s)
    manifest: dict[str, Any] = {"format": "webdataset-tar", "samples_per_shard": samples_per_shard,
                                "classes": classes, "splits": {}}
    stats: dict[str, Any] = {}
    t0 = time.perf_counter()
    for split, items in sorted(by_split.items()):
        sdir = out_dir / split
        sdir.mkdir(parents=True, exist_ok=True)
        shards, labels, conds = [], Counter(), Counter()
        px_sum = np.zeros(3)
        px_sq = np.zeros(3)
        n_px = 0
        for i in range(0, len(items), samples_per_shard):
            name = f"shard_{i // samples_per_shard:05d}.tar"
            with tarfile.open(sdir / name, "w") as tar:
                for s in items[i:i + samples_per_shard]:
                    jpg = (root / s["image_path"]).read_bytes()
                    ann = json.loads((root / s["annotations"]).read_text()) if s.get("annotations") else {}
                    meta = {**s, "label": ann.get("label"), "label_id": ann.get("label_id"),
                            "annotation": ann}
                    _add_bytes(tar, f"{s['sample_id']}.jpg", jpg)
                    _add_bytes(tar, f"{s['sample_id']}.json", json.dumps(meta).encode())
                    labels[ann.get("label")] += 1
                    conds[s.get("condition", "unknown")] += 1
                    if split in ("train", "source"):
                        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[..., ::-1] / 255.0
                        px_sum += im.reshape(-1, 3).sum(0)
                        px_sq += (im.reshape(-1, 3) ** 2).sum(0)
                        n_px += im.shape[0] * im.shape[1]
            shards.append({"file": f"{split}/{name}", "samples": min(samples_per_shard, len(items) - i),
                           "bytes": (sdir / name).stat().st_size})
        manifest["splits"][split] = {"num_samples": len(items), "num_shards": len(shards), "shards": shards}
        st: dict[str, Any] = {"num_samples": len(items), "label_counts": dict(sorted(labels.items())),
                              "condition_counts": dict(sorted(conds.items()))}
        if n_px:
            mean = px_sum / n_px
            st["pixel_mean_rgb"] = [round(float(x), 4) for x in mean]
            st["pixel_std_rgb"] = [round(float(x), 4) for x in np.sqrt(px_sq / n_px - mean ** 2)]
        stats[split] = st
    manifest["write_seconds"] = round(time.perf_counter() - t0, 2)
    save_json(manifest, out_dir / "metadata" / "manifest.json")
    save_json(stats, out_dir / "metadata" / "dataset_statistics.json")
    return manifest


def iter_tar(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield {"__key__", "jpg": bytes, "json": dict} grouped by key from one tar shard."""
    current: dict[str, Any] = {}
    with tarfile.open(path, "r") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, ext = member.name.rsplit(".", 1)
            if current and current["__key__"] != key:
                yield current
                current = {}
            current["__key__"] = key
            data = tar.extractfile(member).read()  # type: ignore[union-attr]
            current[ext] = json.loads(data) if ext == "json" else data
    if current:
        yield current


def decode_sample(sample: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    img = cv2.imdecode(np.frombuffer(sample["jpg"], np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), sample["json"]


class ShardStream(IterableDataset):
    """Streaming dataset over tar shards.

    Shards are partitioned across distributed ranks first, then DataLoader workers, so every
    sample is seen exactly once per epoch without loading the dataset into RAM. A bounded
    shuffle buffer gives approximate sample-level shuffling."""

    def __init__(self, shard_paths: list[str | Path], transform: Callable | None = None,
                 shuffle_buffer: int = 0, seed: int = 0, rank: int = 0, world_size: int = 1,
                 filter_fn: Callable[[dict[str, Any]], bool] | None = None) -> None:
        self.shards = [str(p) for p in shard_paths]
        self.transform = transform
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.rank, self.world_size = rank, world_size
        self.filter_fn = filter_fn
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def rank_shards(self, rank: int) -> list[str]:
        """Shards assigned to ``rank`` this epoch (same permutation on every rank)."""
        shards = list(self.shards)
        if self.shuffle_buffer:
            random.Random(self.seed + self.epoch).shuffle(shards)
        return shards[rank::self.world_size]

    def _my_shards(self) -> list[str]:
        shards = self.rank_shards(self.rank)
        wi = get_worker_info()
        if wi is not None:
            shards = shards[wi.id::wi.num_workers]
        return shards

    def _samples(self) -> Iterator[tuple[Any, int, dict[str, Any]]]:
        for shard in self._my_shards():
            for s in iter_tar(shard):
                if self.filter_fn and not self.filter_fn(s["json"]):
                    continue
                img, meta = decode_sample(s)
                x = self.transform(img) if self.transform else img
                yield x, int(meta["label_id"]), {"sample_id": meta["sample_id"],
                                                 "condition": meta.get("condition", "unknown")}

    def __iter__(self):
        it = self._samples()
        if not self.shuffle_buffer:
            yield from it
            return
        wi = get_worker_info()
        rng = random.Random(self.seed + 1000 * self.epoch + (wi.id if wi else 0) + 97 * self.rank)
        buf = []
        for item in it:
            if len(buf) < self.shuffle_buffer:
                buf.append(item)
                continue
            j = rng.randrange(len(buf))
            yield buf[j]
            buf[j] = item
        rng.shuffle(buf)
        yield from buf


def collate(batch):
    xs, ys, metas = zip(*batch)
    return torch.stack(xs), torch.tensor(ys), list(metas)


def split_shards(shard_root: str | Path, split: str) -> list[Path]:
    return sorted((Path(shard_root) / split).glob("shard_*.tar"))


def main() -> None:
    p = argparse.ArgumentParser(description="Write WebDataset-style shards from a clean manifest")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--clean", default="data/processed/clean_samples.jsonl")
    p.add_argument("--out", default="data/shards")
    p.add_argument("--samples-per-shard", type=int, default=1000)
    a = p.parse_args()
    samples = [json.loads(l) for l in open(a.clean)]
    classes_file = Path(a.root) / "classes.json"
    classes = json.loads(classes_file.read_text()) if classes_file.exists() else None
    m = write_shards(a.root, samples, a.out, a.samples_per_shard, classes)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "shards"} for k, v in m["splits"].items()},
                     indent=2), f"\nwrote in {m['write_seconds']}s")


if __name__ == "__main__":
    main()
