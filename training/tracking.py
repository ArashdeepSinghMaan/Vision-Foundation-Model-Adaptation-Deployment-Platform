"""Experiment tracking (README §7.5): local JSONL always; MLflow or ClearML when installed."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Tracker:
    def __init__(self, experiment: str, run_dir: str | Path, backend: str = "local",
                 config: dict[str, Any] | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.run_dir = Path(run_dir)
        self.backend = backend
        self._ext = None
        if not enabled:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log = open(self.run_dir / "metrics.jsonl", "a")
        if config is not None:
            (self.run_dir / "config.json").write_text(json.dumps(config, indent=2))
        if backend == "mlflow":
            try:
                import mlflow

                mlflow.set_experiment(experiment)
                self._ext = mlflow.start_run(run_name=self.run_dir.name)
                mlflow.log_params(_flatten(config or {}))
            except ImportError:
                self.backend = "local"
        elif backend == "clearml":
            try:
                from clearml import Task

                self._ext = Task.init(project_name=experiment, task_name=self.run_dir.name)
                self._ext.connect(config or {})
            except ImportError:
                self.backend = "local"

    def log(self, step: int, **metrics: float) -> None:
        if not self.enabled:
            return
        self._log.write(json.dumps({"step": step, "time": time.time(), **metrics}) + "\n")
        self._log.flush()
        if self.backend == "mlflow":
            import mlflow

            mlflow.log_metrics(metrics, step=step)
        elif self.backend == "clearml" and self._ext is not None:
            lg = self._ext.get_logger()
            for k, v in metrics.items():
                lg.report_scalar(k, k, v, step)

    def close(self) -> None:
        if not self.enabled:
            return
        self._log.close()
        if self.backend == "mlflow":
            import mlflow

            mlflow.end_run()


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out
