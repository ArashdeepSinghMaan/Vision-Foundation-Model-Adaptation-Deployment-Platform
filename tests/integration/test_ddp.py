"""Real 2-process DDP run (Gloo, CPU) on the tiny dataset: catches unused-parameter and
uneven-shard deadlocks that single-process tests cannot."""
import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("strategy", ["full", "lora"])
def test_two_process_ddp(tiny_dataset, tmp_path, strategy):
    out = tmp_path / "runs"
    sets = ["training.epochs=1", "training.batch_size=16", "training.threads_per_rank=1",
            f"model.adaptation={strategy}", "model.checkpoint=random:tiny", f"dataset.shards={tiny_dataset['shards']}",
            f"experiment.output_dir={out}", "experiment.name=ddp_test", 'dataset.eval_splits=["validation"]']
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
           "-m", "training.train", "--config", "configs/training/full_finetune.yaml", "--set", *sets]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert p.returncode == 0, p.stderr[-3000:]
    rep = json.loads((out / "ddp_test" / "report.json").read_text())
    assert rep["runtime"]["world_size"] == 2 and len(rep["history"]) == 1
