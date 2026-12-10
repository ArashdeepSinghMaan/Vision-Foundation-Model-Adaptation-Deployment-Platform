"""Validation engine (README §5.3).

Checks: missing image files, corrupted images, invalid dimensions, unsupported formats,
missing annotations, invalid annotation coordinates, inconsistent metadata, duplicate
samples (content hash) and train/validation/test leakage. Produces a JSON + text report
and a manifest of samples that passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.utils import save_json
from data_engine.ingestion.ingest import IMAGE_EXTS, Sample, ingest

ALLOWED_WEATHER = {"clear", "fog", "rain", "snow", "overcast"}
ALLOWED_TIME = {"day", "night", "dawn", "dusk"}
SPLIT_PRIORITY = {"test": 0, "validation": 1, "train": 2, "source": 3}  # on leakage, keep in eval split


@dataclass
class ValidationConfig:
    min_size: int = 16
    max_size: int = 16384
    allowed_weather: set[str] = field(default_factory=lambda: set(ALLOWED_WEATHER))
    allowed_time: set[str] = field(default_factory=lambda: set(ALLOWED_TIME))
    require_annotations: bool = True
    workers: int = 4


@dataclass
class SampleResult:
    sample: Sample
    issues: list[str]
    content_hash: str | None = None


def _check_one(root: Path, s: Sample, cfg: ValidationConfig) -> SampleResult:
    issues: list[str] = []
    ipath = root / s.image_path
    ext = ipath.suffix.lower()
    h = None
    if ext not in IMAGE_EXTS:
        issues.append("unsupported_format")
    elif not ipath.exists():
        issues.append("missing_image")
    else:
        raw = ipath.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None or _truncated_jpeg(raw, ext):
            issues.append("corrupted")
        else:
            ih, iw = img.shape[:2]
            if not (cfg.min_size <= ih <= cfg.max_size and cfg.min_size <= iw <= cfg.max_size):
                issues.append("invalid_dimensions")
            if ("width" in s.meta and s.meta["width"] != iw) or ("height" in s.meta and s.meta["height"] != ih):
                issues.append("inconsistent_metadata")
            # Hash decoded pixels so re-encoded copies of the same file also match.
            h = hashlib.blake2b(img.tobytes(), digest_size=16).hexdigest()
    w_ = s.meta.get("weather")
    t_ = s.meta.get("time_of_day")
    if (w_ is not None and w_ not in cfg.allowed_weather) or (t_ is not None and t_ not in cfg.allowed_time):
        if "inconsistent_metadata" not in issues:
            issues.append("inconsistent_metadata")
    if cfg.require_annotations:
        apath = root / s.annotations if s.annotations else None
        if apath is None or not apath.exists():
            issues.append("missing_annotation")
        else:
            try:
                ann = json.loads(apath.read_text())
                if not _coords_valid(ann, s.meta.get("width"), s.meta.get("height")):
                    issues.append("invalid_coordinates")
            except json.JSONDecodeError:
                issues.append("invalid_annotation_json")
    return SampleResult(s, issues, h)


def _truncated_jpeg(raw: bytes, ext: str) -> bool:
    # OpenCV decodes truncated JPEGs with a warning; require the EOI marker explicitly.
    return ext in {".jpg", ".jpeg"} and not raw.rstrip(b"\x00").endswith(b"\xff\xd9")


def _coords_valid(ann: dict[str, Any], w: int | None, h: int | None) -> bool:
    boxes = []
    if "ground_bbox" in ann:
        boxes.append(ann["ground_bbox"])
    boxes += [o.get("bbox") for o in ann.get("objects", []) if o.get("bbox")]
    for b in boxes:
        if len(b) != 4:
            return False
        x0, y0, x1, y1 = b
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
            return False
        if w is not None and h is not None and (x1 > w - 1 or y1 > h - 1):
            return False
    return True


def validate(root: str | Path, samples: list[Sample] | None = None,
             cfg: ValidationConfig | None = None) -> dict[str, Any]:
    root = Path(root)
    cfg = cfg or ValidationConfig()
    samples = samples if samples is not None else ingest(root)
    with ThreadPoolExecutor(cfg.workers) as ex:
        results = list(ex.map(lambda s: _check_one(root, s, cfg), samples))

    # Duplicates and leakage from content hashes.
    by_hash: dict[str, list[SampleResult]] = defaultdict(list)
    for r in results:
        if r.content_hash:
            by_hash[r.content_hash].append(r)
    for group in by_hash.values():
        if len(group) < 2:
            continue
        splits = {g.sample.split for g in group}
        # Keep one copy: prefer the evaluation split, then the earliest id.
        keep = min(group, key=lambda g: (SPLIT_PRIORITY.get(g.sample.split, 9), g.sample.sample_id))
        for g in group:
            if g is keep:
                continue
            g.issues.append("leakage" if len(splits) > 1 and g.sample.split != keep.sample.split else "duplicate")

    issue_counts = Counter(i for r in results for i in r.issues)
    valid = [r.sample for r in results if not r.issues]
    by_split = Counter(s.split for s in valid)
    report = {
        "root": str(root),
        "total_samples": len(results),
        "valid_samples": len(valid),
        "invalid_samples": len(results) - len(valid),
        "issue_counts": dict(sorted(issue_counts.items())),
        "valid_by_split": dict(sorted(by_split.items())),
        "invalid_sample_ids": {k: sorted(r.sample.sample_id for r in results if k in r.issues)
                               for k in sorted(issue_counts)},
        "status": "Validation completed",
    }
    return {"report": report, "valid_samples": valid}


def format_report(rep: dict[str, Any]) -> str:
    lines = ["Dataset Validation Report", "-------------------------", "",
             f"Total samples:         {rep['total_samples']:>8,}",
             f"Valid samples:         {rep['valid_samples']:>8,}"]
    labels = {"missing_image": "Missing image files", "corrupted": "Corrupted samples",
              "unsupported_format": "Unsupported formats", "invalid_dimensions": "Invalid dimensions",
              "missing_annotation": "Missing annotations", "invalid_coordinates": "Invalid coordinates",
              "inconsistent_metadata": "Invalid metadata", "duplicate": "Duplicate samples",
              "leakage": "Split leakage", "invalid_annotation_json": "Invalid annotation JSON"}
    for k, name in labels.items():
        lines.append(f"{name + ':':<23}{rep['issue_counts'].get(k, 0):>8,}")
    lines += ["", "Valid by split: " + ", ".join(f"{k}={v:,}" for k, v in rep["valid_by_split"].items()),
              "", f"Status: {rep['status']}"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Validate a dataset and write a report + clean manifest")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--out", default="data/processed")
    a = p.parse_args()
    out = validate(a.root)
    rep = out["report"]
    od = Path(a.out)
    save_json(rep, od / "validation_report.json")
    (od / "validation_report.txt").write_text(format_report(rep) + "\n")
    with open(od / "clean_samples.jsonl", "w") as fh:
        for s in out["valid_samples"]:
            fh.write(json.dumps(s.to_record()) + "\n")
    print(format_report(rep))


if __name__ == "__main__":
    main()
