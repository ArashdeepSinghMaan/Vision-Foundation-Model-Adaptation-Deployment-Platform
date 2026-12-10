"""Dataset ingestion (README §5.2).

Reads sample records from JSON-lines / JSON / CSV metadata, or scans an image folder
when no metadata exists. Video files (MP4/AVI) are expanded into frame samples.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi"}
SUPPORTED_EXTS = IMAGE_EXTS | VIDEO_EXTS


@dataclass
class Sample:
    sample_id: str
    image_path: str
    split: str = "train"
    annotations: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "Sample":
        known = {"sample_id", "image_path", "split", "annotations"}
        return cls(sample_id=str(rec["sample_id"]), image_path=rec["image_path"],
                   split=rec.get("split", "train"), annotations=rec.get("annotations"),
                   meta={k: v for k, v in rec.items() if k not in known})

    def to_record(self) -> dict[str, Any]:
        return {"sample_id": self.sample_id, "image_path": self.image_path, "split": self.split,
                "annotations": self.annotations, **self.meta}


def read_metadata(path: str | Path) -> list[Sample]:
    path = Path(path)
    if path.suffix == ".jsonl":
        with open(path) as fh:
            return [Sample.from_record(json.loads(line)) for line in fh if line.strip()]
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        return [Sample.from_record(r) for r in (data["samples"] if isinstance(data, dict) else data)]
    if path.suffix == ".csv":
        with open(path, newline="") as fh:
            return [Sample.from_record(_coerce(r)) for r in csv.DictReader(fh)]
    raise ValueError(f"unsupported metadata format: {path.suffix}")


def _coerce(row: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if v is not None and v.isdigit():
            out[k] = int(v)
        else:
            out[k] = v or None
    return out


def scan_folder(root: str | Path, split_from_parent: bool = True) -> list[Sample]:
    """Build samples from a folder tree such as ``root/<split>/<class>/<file>.jpg``."""
    root = Path(root)
    samples = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = p.relative_to(root)
        split = rel.parts[0] if split_from_parent and len(rel.parts) > 2 else "train"
        label = rel.parts[-2] if len(rel.parts) > 1 else None
        samples.append(Sample(sample_id=rel.with_suffix("").as_posix().replace("/", "__"),
                              image_path=rel.as_posix(), split=split, meta={"label": label}))
    return samples


def extract_video_frames(video_path: str | Path, out_dir: str | Path, every_n: int = 10,
                         max_frames: int | None = None, split: str = "train") -> list[Sample]:
    """Decode a video and write every ``every_n``-th frame as JPEG, returning frame samples."""
    import cv2

    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    samples, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every_n == 0:
            sid = f"{video_path.stem}_f{idx:06d}"
            fp = out_dir / f"{sid}.jpg"
            cv2.imwrite(str(fp), frame)
            samples.append(Sample(sid, fp.name, split, meta={
                "source": video_path.name, "frame_index": idx,
                "timestamp_s": round(idx / fps, 3) if fps else None,
                "width": frame.shape[1], "height": frame.shape[0]}))
            if max_frames and len(samples) >= max_frames:
                break
        idx += 1
    cap.release()
    return samples


def ingest(root: str | Path, metadata: str | None = "metadata.jsonl") -> list[Sample]:
    """Entry point: metadata file if present, else folder scan; videos are expanded."""
    root = Path(root)
    samples = read_metadata(root / metadata) if metadata and (root / metadata).exists() else scan_folder(root)
    expanded: list[Sample] = []
    for s in samples:
        if Path(s.image_path).suffix.lower() in VIDEO_EXTS and (root / s.image_path).exists():
            expanded.extend(extract_video_frames(root / s.image_path, root / "frames" / Path(s.image_path).stem,
                                                 split=s.split))
        else:
            expanded.append(s)
    return expanded


def iter_splits(samples: Iterable[Sample]) -> Iterator[tuple[str, list[Sample]]]:
    by: dict[str, list[Sample]] = {}
    for s in samples:
        by.setdefault(s.split, []).append(s)
    yield from sorted(by.items())
