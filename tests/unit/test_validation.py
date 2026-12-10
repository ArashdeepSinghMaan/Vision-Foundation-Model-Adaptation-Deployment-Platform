"""The validator must find every injected fault and flag nothing else."""
import pytest


@pytest.mark.parametrize("issue", ["corrupted", "missing_annotation", "invalid_coordinates", "inconsistent_metadata",
                                   "duplicate", "leakage", "missing_image", "unsupported_format"])
def test_injected_faults_detected(tiny_dataset, issue):
    found = set(tiny_dataset["report"]["invalid_sample_ids"].get(issue, []))
    injected = set(tiny_dataset["injected"][issue])
    assert injected <= found
    if issue == "missing_annotation":  # rows with no image also have no annotation file
        assert found - injected <= set(tiny_dataset["injected"]["missing_image"])
    else:
        assert found == injected


def test_counts_consistent(tiny_dataset):
    rep = tiny_dataset["report"]
    assert rep["valid_samples"] + rep["invalid_samples"] == rep["total_samples"]
    assert rep["invalid_samples"] == sum(len(v) for v in tiny_dataset["injected"].values())


def test_leaked_copy_removed_from_train_not_test(tiny_dataset):
    from data_engine.ingestion.ingest import read_metadata

    meta = {s.sample_id: s for s in read_metadata(tiny_dataset["root"] / "metadata.jsonl")}
    for sid in tiny_dataset["report"]["invalid_sample_ids"]["leakage"]:
        assert meta[sid].split == "train"
