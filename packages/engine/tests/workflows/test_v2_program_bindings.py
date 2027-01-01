"""InferenceSpec and ModelCapabilities fingerprint isolation and cross-process reopening."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_baseline_reuse import _build_task, _make_gateway

from sprint.engine import (
    ExecutionControl,
    InferenceSpec,
    ModelCapabilities,
    NumericRange,
    SprintEngine,
)
from sprint.engine._persistence import Repository
from sprint.engine.gateway import compute_model_fingerprint
from sprint.engine.storage import MemoryTaskStorage
from sprint.engine.workflows.validation import report_evidence


def test_fingerprint_isolates_inference_revision_and_response_schema() -> None:
    storage = MemoryTaskStorage()
    caps_v1 = ModelCapabilities(
        model_id="task-model",
        supports_response_schema=True,
        revision="r1",
        param_specs={"temperature": NumericRange(0.0, 1.0)},
    )
    caps_rev = ModelCapabilities(
        model_id="task-model",
        supports_response_schema=True,
        revision="r2",
        param_specs={"temperature": NumericRange(0.0, 1.0)},
    )
    caps_noschema = ModelCapabilities(
        model_id="task-model",
        supports_response_schema=False,
        revision="r1",
        param_specs={"temperature": NumericRange(0.0, 1.0)},
    )

    inf_a = InferenceSpec(temperature=0.0)
    inf_b = InferenceSpec(temperature=0.5)

    fp_base = compute_model_fingerprint("task-model", caps_v1, inf_a)
    assert fp_base != compute_model_fingerprint("task-model", caps_v1, inf_b)
    assert fp_base != compute_model_fingerprint("task-model", caps_rev, inf_a)
    assert fp_base != compute_model_fingerprint("task-model", caps_noschema, inf_a)
    # Canonical normalization (-0.0 == 0.0, reasoning_effort "none" == "off").
    assert fp_base == compute_model_fingerprint("task-model", caps_v1, InferenceSpec(temperature=-0.0))
    assert compute_model_fingerprint(
        "task-model",
        ModelCapabilities(model_id="task-model", revision="r1"),
        InferenceSpec(reasoning_effort="none"),
    ) == compute_model_fingerprint(
        "task-model",
        ModelCapabilities(model_id="task-model", revision="r1"),
        InferenceSpec(reasoning_effort="off"),
    )

    gateway, transport = _make_gateway(["A", "B"], [], capabilities={"task-model": caps_v1})
    engine = SprintEngine(storage=storage, gateway=gateway)
    task = engine.tasks.create(_build_task())
    prog = task.programs.create(task.definition.seed_spec_id, "task-model", inference=inf_a)
    task = task.refresh()
    task.evaluate(prog.program_id, split="validation").execute(control=ExecutionControl("fresh"))
    assert len(transport.task_requests) == 2

    # Same capabilities + InferenceSpec reuses validation evidence.
    plan = task.refresh().optimize(prog.program_id, baseline_evaluation="fresh")
    assert plan.ok and plan.baseline_reuse.reused
    assert plan.model_fingerprint == fp_base

    # Tampered model_fingerprint fails closed on report_evidence and baseline reuse.
    repo = Repository(storage, task.task_id)
    meta = repo.get(repo.root["run_metadata"]["fresh"])
    assert meta.model_id == "task-model"
    assert meta.model_fingerprint == fp_base
    other_fp = compute_model_fingerprint("task-model", caps_rev, inf_a)
    repo.root["run_metadata"]["fresh"] = repo.put(replace(meta, model_fingerprint=other_fp))
    repo.commit(repo.revision, commit_id="tamper")
    with pytest.raises(
        ValueError, match="Historical run_metadata binding changed|model_fingerprint mismatch"
    ):
        report_evidence(Repository(storage, task.task_id), "fresh", "v1", "validation", baseline=True)
    assert not task.refresh().optimize(prog.program_id, baseline_evaluation="fresh").ok
    assert not task.refresh().optimize(prog.program_id).baseline_reuse.reused
    assert len(transport.task_requests) == 2


def test_program_with_embedded_inference_reopens_across_subprocess_without_gateway(
    tmp_path: Path,
) -> None:
    import importlib.util

    storage_path = Path(__file__).resolve().parents[2] / "examples" / "sqlite_storage.py"
    spec = importlib.util.spec_from_file_location("example_sqlite_storage", storage_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    db_path = tmp_path / "embedded_inference.db"
    inf = InferenceSpec(temperature=0.25, max_tokens=128, reasoning_effort="low")
    with mod.SQLiteStorage(db_path) as storage:
        task = SprintEngine(storage=storage).tasks.create(_build_task())
        prog = task.programs.create(task.definition.seed_spec_id, "task-model", inference=inf)
        task_id, prog_id = task.task_id, prog.program_id

    code = f"""
import importlib.util, json
from pathlib import Path
from sprint.engine import SprintEngine
spec = importlib.util.spec_from_file_location("s", {str(storage_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
with mod.SQLiteStorage(Path({str(db_path)!r})) as storage:
    engine = SprintEngine(storage=storage, gateway=None)
    p = engine.tasks.get({task_id!r}).programs.get({prog_id!r})
    print(json.dumps({{
        "model_id": p.model_id,
        "temperature": p.inference.temperature,
        "max_tokens": p.inference.max_tokens,
        "reasoning_effort": p.inference.reasoning_effort,
    }}))
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {
        "model_id": "task-model",
        "temperature": 0.25,
        "max_tokens": 128,
        "reasoning_effort": "low",
    }
