"""DataLoader factories: map-style folder baseline and sharded streaming."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from data_engine.preprocessing.transforms import build_transforms, default_spec
from data_engine.sharding.shards import ShardStream, collate, split_shards


class FolderDataset(Dataset):
    """Baseline map-style dataset: one JPEG + one annotation JSON per sample on disk."""

    def __init__(self, root: str | Path, records: list[dict[str, Any]], transform: Callable | None = None) -> None:
        self.root = Path(root)
        self.records = records
        self.transform = transform
        self._labels = [json.loads((self.root / r["annotations"]).read_text())["label_id"] for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records[i]
        img = cv2.cvtColor(cv2.imread(str(self.root / r["image_path"])), cv2.COLOR_BGR2RGB)
        x = self.transform(img) if self.transform else img
        return x, self._labels[i], {"sample_id": r["sample_id"], "condition": r.get("condition", "unknown")}


def stream_loader(shard_root: str | Path, split: str, batch_size: int, image_size: int = 64,
                  train: bool = False, workers: int = 0, shuffle_buffer: int = 0, seed: int = 0,
                  rank: int = 0, world_size: int = 1, transform_spec: list[dict] | None = None,
                  filter_fn: Callable | None = None) -> DataLoader:
    tf = build_transforms(transform_spec or default_spec(image_size, train=train))
    ds = ShardStream(split_shards(shard_root, split), tf, shuffle_buffer=shuffle_buffer if train else 0,
                     seed=seed, rank=rank, world_size=world_size, filter_fn=filter_fn)
    return DataLoader(ds, batch_size=batch_size, num_workers=workers, collate_fn=collate,
                      persistent_workers=workers > 0)


def folder_loader(root: str | Path, records: list[dict[str, Any]], batch_size: int, image_size: int = 64,
                  train: bool = False, workers: int = 0) -> DataLoader:
    tf = build_transforms(default_spec(image_size, train=train))
    return DataLoader(FolderDataset(root, records, tf), batch_size=batch_size, shuffle=train,
                      num_workers=workers, collate_fn=collate)


def load_clean_records(path: str | Path = "data/processed/clean_samples.jsonl", split: str | None = None):
    recs = [json.loads(l) for l in open(path)]
    return [r for r in recs if split is None or r["split"] == split]


def num_samples(shard_root: str | Path, split: str) -> int:
    m = json.loads((Path(shard_root) / "metadata" / "manifest.json").read_text())
    return m["splits"][split]["num_samples"]


def count(loader: DataLoader) -> int:
    return sum(len(b[1]) for b in loader)


__all__ = ["FolderDataset", "stream_loader", "folder_loader", "load_clean_records", "num_samples", "count",
           "torch"]
