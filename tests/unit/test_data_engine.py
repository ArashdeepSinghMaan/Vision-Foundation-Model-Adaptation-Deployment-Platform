import json

import cv2
import numpy as np
import pytest
import torch

from data_engine.ingestion.ingest import extract_video_frames, read_metadata, scan_folder
from data_engine.preprocessing.transforms import build_transforms, default_spec
from data_engine.preprocessing.weather import CONDITIONS, apply_condition
from data_engine.sharding.shards import ShardStream, iter_tar, split_shards


def test_transforms_shape_and_normalisation():
    tf = build_transforms(default_spec(32))
    x = tf(np.full((50, 70, 3), 128, np.uint8))
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert torch.allclose(x[0], torch.full((32, 32), (128 / 255 - 0.485) / 0.229), atol=1e-5)


def test_unknown_op_rejected():
    with pytest.raises(ValueError):
        build_transforms([{"op": "sharpen"}])


@pytest.mark.parametrize("cond", CONDITIONS)
def test_weather_ops_keep_shape_dtype(cond):
    img = np.random.default_rng(0).integers(0, 255, (40, 40, 3), dtype=np.uint8)
    out = apply_condition(img, cond, np.random.default_rng(1), 12)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_metadata_csv_and_folder_scan(tmp_path):
    (tmp_path / "m.csv").write_text("sample_id,image_path,split,width\na,x.jpg,train,10\n")
    s = read_metadata(tmp_path / "m.csv")[0]
    assert s.sample_id == "a" and s.meta["width"] == 10
    d = tmp_path / "ds" / "train" / "fog"
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "a.jpg"), np.zeros((10, 10, 3), np.uint8))
    got = scan_folder(tmp_path / "ds")
    assert got[0].split == "train" and got[0].meta["label"] == "fog"


def test_video_frame_extraction(tmp_path):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for i in range(25):
        vw.write(np.full((24, 32, 3), i * 10, np.uint8))
    vw.release()
    frames = extract_video_frames(path, tmp_path / "frames", every_n=10)
    assert [f.meta["frame_index"] for f in frames] == [0, 10, 20]
    assert frames[1].meta["timestamp_s"] == pytest.approx(1.0)


def test_shards_roundtrip_and_manifest(tiny_dataset):
    manifest = json.loads((tiny_dataset["shards"] / "metadata" / "manifest.json").read_text())
    for split, info in manifest["splits"].items():
        n = sum(1 for sh in split_shards(tiny_dataset["shards"], split) for _ in iter_tar(sh))
        assert n == info["num_samples"]


def test_stream_partitions_each_sample_once_across_ranks(tiny_dataset):
    shards = split_shards(tiny_dataset["shards"], "train")
    ids = []
    for rank in range(2):
        ds = ShardStream(shards, rank=rank, world_size=2, shuffle_buffer=16, seed=1)
        ids += [m["sample_id"] for _, _, m in ds]
    assert len(ids) == len(set(ids))
    total = json.loads((tiny_dataset["shards"] / "metadata" / "manifest.json").read_text())["splits"]["train"]["num_samples"]
    assert len(ids) == total


def test_fused_preprocessing_matches_baseline():
    from optimization.profiling.profile_pipeline import preprocess_baseline, preprocess_fused

    ims = [(np.random.default_rng(i).random((80, 60, 3)) * 255).astype(np.uint8) for i in range(3)]
    assert np.abs(preprocess_baseline(ims, 64) - preprocess_fused(ims, 64)).max() < 1e-5
