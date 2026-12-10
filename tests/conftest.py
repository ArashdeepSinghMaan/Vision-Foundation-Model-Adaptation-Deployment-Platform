import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """Small generated dataset with injected faults, validated and sharded."""
    from data_engine.ingestion.synthetic import generate
    from data_engine.sharding.shards import write_shards
    from data_engine.validation.validator import validate

    root = tmp_path_factory.mktemp("data") / "raw"
    generate(root, n_source=60, n_train=200, n_val=40, n_test_base=10, seed=3)
    out = validate(root)
    shards = root.parent / "shards"
    write_shards(root, [s.to_record() for s in out["valid_samples"]], shards, samples_per_shard=64,
                 classes=json.loads((root / "classes.json").read_text()))
    return {"root": root, "shards": shards, "report": out["report"],
            "injected": json.loads((root / "_injected_faults.json").read_text())}
