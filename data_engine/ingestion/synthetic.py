"""Procedural adverse-weather terrain dataset ("SynthTerrain-AW").

A stand-in for a real driving/terrain dataset when none is available in the
environment. Five terrain classes are rendered with randomised colour, texture scale,
horizon height and distractor objects, then passed through weather transforms.
It emits the same on-disk layout and metadata schema as real data (README §5.2), and
optionally injects known faults so the validation engine can be tested against ground
truth.

Splits
  source : clear-weather only; used to pre-train the proxy backbone ("foundation" stage)
  train  : 40% clear, 20% fog, 20% rain, 20% night
  val    : same mix as train
  test   : the same base scenes rendered under all 7 conditions (paired robustness eval)
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from data_engine.preprocessing.weather import CONDITIONS, apply_condition

CLASSES = ("asphalt", "gravel", "grass", "sand", "rocky")
TRAIN_MIX = {"clear": 0.4, "fog": 0.2, "rain": 0.2, "night": 0.2}
SIZE = 80


def _jitter(rng, base, spread):
    return np.clip(np.asarray(base, np.float32) + rng.uniform(-spread, spread, 3), 0, 255)


def render_scene(label: int, rng: np.random.Generator, size: int = SIZE) -> tuple[np.ndarray, int]:
    """Render one RGB uint8 scene for terrain class ``label``. Returns (image, horizon_y)."""
    h = w = size
    hy = int(rng.integers(int(h * 0.22), int(h * 0.48)))
    img = np.zeros((h, w, 3), np.float32)
    # Sky gradient
    top, bottom = _jitter(rng, (110, 160, 220), 30), _jitter(rng, (190, 210, 230), 20)
    t = np.linspace(0, 1, hy, dtype=np.float32)[:, None, None]
    img[:hy] = top * (1 - t) + bottom * t
    # Distant tree line / hills band at the horizon
    band = int(rng.integers(2, 6))
    img[max(hy - band, 0):hy] = _jitter(rng, (70, 95, 70), 25)

    gh = h - hy
    yy, xx = np.mgrid[0:gh, 0:w].astype(np.float32)
    persp = (yy + 4) / (gh + 4)                          # 0 far -> 1 near
    name = CLASSES[label]
    brightness = rng.uniform(0.8, 1.2)
    if name == "asphalt":
        base = _jitter(rng, (78, 78, 82), 18)
        tex = rng.normal(0, 7, (gh, w))
        ground = base + tex[..., None]
        # Converging lane markings
        cx = w / 2 + rng.uniform(-8, 8)
        colour = (235, 235, 235) if rng.random() < 0.6 else (230, 200, 60)
        for off in (-0.42, 0.42) if rng.random() < 0.7 else (0.0,):
            x_line = cx + off * w * persp
            mask = (np.abs(xx - x_line) < 0.6 + 1.6 * persp)
            if off == 0.0:
                mask &= ((yy // max(int(3 + 6 * rng.random()), 2)) % 2 == 0)
            ground[mask] = colour
    elif name == "gravel":
        base = _jitter(rng, (128, 118, 104), 20)
        scale = rng.uniform(0.9, 1.6)
        speck = rng.normal(0, 30, (int(gh / scale) + 1, int(w / scale) + 1))
        speck = cv2.resize(speck.astype(np.float32), (w, gh), interpolation=cv2.INTER_NEAREST)
        ground = base + speck[..., None] * rng.uniform(0.9, 1.1, 3)
    elif name == "grass":
        base = _jitter(rng, (70, 125, 55), 25)
        ground = np.repeat(base[None, None], gh, 0).repeat(w, 1)
        blades = rng.normal(0, 22, (gh, w)).astype(np.float32)
        blades = cv2.filter2D(blades, -1, np.ones((5, 1), np.float32) / 5)   # vertical strokes
        ground = ground + blades[..., None] * np.array([0.6, 1.0, 0.5])
    elif name == "sand":
        base = _jitter(rng, (196, 172, 128), 18)
        freq = rng.uniform(0.25, 0.6)
        phase = rng.uniform(0, 6.28)
        ripples = np.sin(yy * freq / (0.3 + persp) + xx * rng.uniform(-0.1, 0.1) + phase) * 14
        ground = base + (ripples + rng.normal(0, 4, (gh, w)))[..., None]
    else:  # rocky
        base = _jitter(rng, (112, 100, 92), 20)
        ground = base + rng.normal(0, 8, (gh, w, 1))
        ground = np.ascontiguousarray(ground.astype(np.float32))
        for _ in range(int(rng.integers(10, 22))):
            ry = int(rng.integers(0, gh))
            r = int(2 + 7 * (ry / gh) * rng.uniform(0.6, 1.4))
            c = (int(rng.integers(0, w)), ry)
            shade = float(rng.uniform(-55, 45))
            cv2.ellipse(ground, c, (r + 1, max(r // 2 + 1, 1)), 0, 0, 360, tuple((base + shade).tolist()), -1)
            cv2.ellipse(ground, (c[0] + 1, c[1] + 1), (r, max(r // 2, 1)), 0, 0, 180,
                        tuple((base + shade - 35).tolist()), 1)
    img[hy:] = ground * brightness
    # Global illumination tint (colour temperature) so colour alone is not a reliable cue.
    img *= rng.uniform(0.78, 1.22, 3).astype(np.float32)

    # Distractors: poles and vehicle-like boxes appear for every class.
    out = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(0, 3))):
        if rng.random() < 0.5:
            x = int(rng.integers(0, w))
            cv2.line(out, (x, int(hy - rng.integers(5, 20))), (x, int(hy + rng.integers(3, 15))),
                     tuple(int(v) for v in _jitter(rng, (60, 60, 60), 30)), 1)
        else:
            x, y = int(rng.integers(0, w - 12)), int(rng.integers(hy, h - 6))
            cv2.rectangle(out, (x, y), (x + int(rng.integers(6, 14)), y + int(rng.integers(4, 8))),
                          tuple(int(v) for v in _jitter(rng, (150, 40, 40), 80)), -1)
    return out, hy


def _write(root: Path, sid: str, img: np.ndarray, meta: dict, ann: dict, ext: str = ".jpg") -> dict:
    ipath = f"images/{sid}{ext}"
    apath = f"annotations/{sid}.json"
    cv2.imwrite(str(root / ipath), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (root / apath).write_text(json.dumps(ann))
    return {**meta, "sample_id": sid, "image_path": ipath, "annotations": apath,
            "width": int(img.shape[1]), "height": int(img.shape[0])}


def generate(root: str | Path, n_source: int = 5000, n_train: int = 5000, n_val: int = 1000,
             n_test_base: int = 300, seed: int = 0, inject_faults: bool = True) -> dict:
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    counter = 0

    def new_id() -> str:
        nonlocal counter
        counter += 1
        return f"sample_{counter:06d}"

    def add(split: str, condition: str, source: str, label=None, base=None):
        label = int(rng.integers(0, len(CLASSES))) if label is None else label
        scene, hy = base if base is not None else render_scene(label, rng)
        img = apply_condition(scene, condition, rng, hy)
        sid = new_id()
        ann = {"label": CLASSES[label], "label_id": label, "horizon_y": hy,
               "ground_bbox": [0, hy, img.shape[1] - 1, img.shape[0] - 1]}
        meta = {"split": split, "weather": condition if condition in ("fog", "rain") else "clear",
                "time_of_day": "night" if condition == "night" else "day", "condition": condition,
                "source": source}
        records.append(_write(root, sid, img, meta, ann))
        return records[-1]

    for _ in range(n_source):
        add("source", "clear", "synth_source")
    for split, n in (("train", n_train), ("validation", n_val)):
        conds = rng.choice(list(TRAIN_MIX), size=n, p=list(TRAIN_MIX.values()))
        for c in conds:
            add(split, str(c), "synth_target")
    for i in range(n_test_base):
        label = i % len(CLASSES)
        base = render_scene(label, rng)
        for c in CONDITIONS:
            r = add("test", c, "synth_target", label=label, base=base)
            r["scene_id"] = f"scene_{i:05d}"

    injected = _inject_faults(root, records, rng) if inject_faults else {}
    with open(root / "metadata.jsonl", "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    (root / "classes.json").write_text(json.dumps(list(CLASSES)))
    (root / "_injected_faults.json").write_text(json.dumps(injected, indent=2))
    return {"root": str(root), "samples": len(records), "injected": {k: len(v) for k, v in injected.items()}}


def _inject_faults(root: Path, records: list[dict], rng: np.random.Generator) -> dict[str, list[str]]:
    """Inject known data-quality faults into the *train* split. Ground truth is written to
    _injected_faults.json, which the validator never reads (tests compare against it)."""
    py = random.Random(int(rng.integers(1 << 30)))
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    picks = py.sample(train, 15 + 25 + 10 + 8 + 30)
    faults: dict[str, list[str]] = {k: [] for k in (
        "corrupted", "missing_annotation", "invalid_coordinates", "inconsistent_metadata",
        "duplicate", "leakage", "missing_image", "unsupported_format")}

    for r in picks[:15]:                                            # truncated JPEG
        p = root / r["image_path"]
        p.write_bytes(p.read_bytes()[: 200])
        faults["corrupted"].append(r["sample_id"])
    for r in picks[15:40]:                                          # annotation file removed
        (root / r["annotations"]).unlink()
        faults["missing_annotation"].append(r["sample_id"])
    for r in picks[40:50]:                                          # bbox outside image
        ap = root / r["annotations"]
        ann = json.loads(ap.read_text())
        ann["ground_bbox"] = [-5, ann["horizon_y"], r["width"] + 40, r["height"] + 3]
        ap.write_text(json.dumps(ann))
        faults["invalid_coordinates"].append(r["sample_id"])
    for i, r in enumerate(picks[50:58]):                            # metadata disagrees with file
        if i % 2:
            r["width"] = r["width"] * 2
        else:
            r["weather"] = "sandstorm"
        faults["inconsistent_metadata"].append(r["sample_id"])
    next_id = len(records) + 1
    for r in picks[58:88]:                                          # exact duplicate, new id
        sid = f"sample_{next_id:06d}"; next_id += 1
        shutil.copy(root / r["image_path"], root / f"images/{sid}.jpg")
        shutil.copy(root / r["annotations"], root / f"annotations/{sid}.json")
        records.append({**r, "sample_id": sid, "image_path": f"images/{sid}.jpg",
                        "annotations": f"annotations/{sid}.json"})
        faults["duplicate"].append(sid)
    for r in py.sample(test, 12):                                   # test image leaked into train
        sid = f"sample_{next_id:06d}"; next_id += 1
        shutil.copy(root / r["image_path"], root / f"images/{sid}.jpg")
        shutil.copy(root / r["annotations"], root / f"annotations/{sid}.json")
        rec = {k: v for k, v in r.items() if k != "scene_id"}
        records.append({**rec, "split": "train", "sample_id": sid, "image_path": f"images/{sid}.jpg",
                        "annotations": f"annotations/{sid}.json"})
        faults["leakage"].append(sid)
    for _ in range(6):                                              # metadata row, no file
        sid = f"sample_{next_id:06d}"; next_id += 1
        records.append({**train[0], "sample_id": sid, "image_path": f"images/{sid}.jpg",
                        "annotations": f"annotations/{sid}.json"})
        faults["missing_image"].append(sid)
    for r in py.sample([t for t in train if t not in picks], 3):     # .gif is not supported
        img = cv2.imread(str(root / r["image_path"]))
        new = r["image_path"].replace(".jpg", ".gif")
        Image_save_gif(root / new, img)
        (root / r["image_path"]).unlink()
        r["image_path"] = new
        faults["unsupported_format"].append(r["sample_id"])
    return faults


def Image_save_gif(path: Path, bgr: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate the SynthTerrain-AW dataset")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--n-source", type=int, default=5000)
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--n-test-base", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-faults", action="store_true")
    a = p.parse_args()
    print(json.dumps(generate(a.root, a.n_source, a.n_train, a.n_val, a.n_test_base, a.seed,
                              not a.no_faults), indent=2))


if __name__ == "__main__":
    main()
