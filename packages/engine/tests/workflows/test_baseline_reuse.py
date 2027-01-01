"""Workflow tests for Scope I baseline validation reuse and offline verification parity."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from threading import Lock
from typing import Any

import dspy
import pytest

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EvaluationPolicy,
    ExecutionControl,
    ExecutionFailed,
    GEPAConfig,
    InferenceSpec,
    ModelCapabilities,
    ModelRequest,
    ModelResponse,
    RuntimeConfig,
    SampleSetPlan,
    SprintEngine,
    TokenUsage,
)
from sprint.engine._contracts import Program
from sprint.engine._persistence import Repository
from sprint.engine.gateway import compute_model_fingerprint
from sprint.engine.metrics import F1, Precision, Recall, records_digest
from sprint.engine.results import EvaluationResult, OptimizationResult
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage, ObjectNotFoundError
from sprint.engine.workflows.baseline_reuse import resolve_baseline_validation


class _StubModelGateway:
    """Thread-safe deterministic in-memory ModelGateway with request inspection."""

    def __init__(
        self,
        responder: Callable[[ModelRequest], str],
        *,
        capabilities: dict[str, ModelCapabilities] | None = None,
    ) -> None:
        self._responder = responder
        self._lock = Lock()
        self.capabilities: dict[str, ModelCapabilities] = {
            "task-model": ModelCapabilities(
                model_id="task-model", supports_response_schema=True, revision="r1"
            ),
            "reflection-model": ModelCapabilities(
                model_id="reflection-model", supports_response_schema=True, revision="r1"
            ),
        }
        if capabilities:
            self.capabilities.update(capabilities)
        self.described: list[str] = []
        self.task_requests: list[ModelRequest] = []
        self.reflection_requests: list[ModelRequest] = []

    def describe(self, model_id: str) -> ModelCapabilities:
        with self._lock:
            self.described.append(model_id)
            if model_id not in self.capabilities:
                raise KeyError(f"Unknown model: {model_id}")
            return self.capabilities[model_id]

    def complete(self, request: ModelRequest) -> ModelResponse:
        with self._lock:
            if request.role == "reflection":
                self.reflection_requests.append(request)
            else:
                self.task_requests.append(request)
            text = self._responder(request)
        return ModelResponse(
            text=text,
            usage=TokenUsage(input_tokens=12, output_tokens=4),
            provider_request_id="req-br",
            response_model=request.model_id,
            http_status=200,
        )


def _make_gateway(
    task_labels: list[str],
    reflection_instructions: list[str],
    *,
    capabilities: dict[str, ModelCapabilities] | None = None,
) -> tuple[_StubModelGateway, _StubModelGateway]:
    t_iter = iter(task_labels)
    r_iter = iter(reflection_instructions)

    def _respond(req: ModelRequest) -> str:
        if req.role == "reflection":
            return json.dumps({"new_instruction": next(r_iter)}, ensure_ascii=False)
        return json.dumps({"label": next(t_iter)}, ensure_ascii=False)

    gateway = _StubModelGateway(_respond, capabilities=capabilities)
    return gateway, gateway


def _row(sid: str, review: str, label: str) -> dspy.Example:
    return dspy.Example(sample_id=sid, review=review, label=label).with_inputs("review")


def _build_task(*, version: str = "v1", max_metric_calls: int = 3) -> ClassificationTask:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    dataset = Dataset(
        train=[_row("tr-1", "还是前一本好。", "C")],
        validation=[
            _row("val-1", "《山路》的插图好。", "A"),
            _row("val-2", "《渡口》情节清晰。", "B"),
        ],
        test=[_row("test-1", "TEST_ONLY 《霜林》不错。", "A")],
        version=version,
    )
    return ClassificationTask(
        program=dspy.Predict("review -> label"),
        targets=(target,),
        dataset=dataset,
        evaluation=EvaluationPolicy(
            objectives=(Precision(target, "A"), Recall(target, "A")),
            additional_metrics=(F1(target, "A"),),
        ),
        optimizer=GEPAConfig(
            max_metric_calls=max_metric_calls,
            reflection_minibatch_size=1,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            use_merge=False,
            seed=0,
        ),
    )


def _fixture() -> tuple[MemoryTaskStorage, Any, str, _StubModelGateway]:
    storage = MemoryTaskStorage()
    # Two equally wrong seed rows (B, C); only A contributes to recall, never precision.
    gateway, transport = _make_gateway(["B", "C", "A", "C", "A", "B"] * 3, ["change"] * 3)
    engine = SprintEngine(
        storage=storage, gateway=gateway,
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    task = engine.tasks.create(_build_task(max_metric_calls=6))
    seed_program = task.programs.create(
        task.definition.seed_spec_id,
        "task-model",
    )
    return storage, task.refresh(), seed_program.program_id, transport


def _capture(task: Any, program_id: str, run_id: str = "s") -> Any:
    return task.optimize(
        program_id, reflection_model_id="reflection-model", baseline_evaluation=None
    ).execute(control=ExecutionControl(run_id=run_id))


def _diagnose(task: Any, *refs: str) -> Any:
    return task.diagnose(SampleSetPlan(
        split="validation", policy=DiagnosticPolicy("v1"),
        source_refs=refs, reference=("s", "0"),
    ))


@pytest.mark.parametrize("section", ["programs", "specs", "validation_records", "records"])
def test_collision_rejected_before_reservation(section: str) -> None:
    storage, task, program_id, transport = _fixture()
    repo = Repository(storage, task.task_id)
    if section == "programs":
        repo.root[section]["prog:future:1"] = repo.root["programs"][program_id]
    elif section == "specs":
        repo.root[section]["spec:future:1"] = repo.root["specs"][task.definition.seed_spec_id]
    else:
        repo.root.setdefault(section, {})["future:1"] = repo.put(())
    repo.commit(repo.revision, commit_id="preexisting")
    task = task.refresh()
    original = dict(repo.root[section])
    with pytest.raises(CommitConflictError):
        _capture(task, program_id, "future")
    after = Repository(storage, task.task_id)
    assert after.revision == task.revision and not after.root["runs"]
    assert after.root[section] == original
    assert not transport.task_requests and not transport.reflection_requests


@pytest.mark.parametrize("field", [
    "report_digest", "metadata_digest", "run_id", "model_id", "prediction_source",
    "spec_id", "candidate_id", "status", "predicted", "call_ids", "rationale", "custom_metrics",
])
def test_independent_proof_fails_closed_and_retains_auto_warnings(field: str) -> None:
    storage, task, program_id, transport = _fixture()
    for name in ("older", "newer"):
        task.refresh().evaluate(program_id, split="validation").execute(
            control=ExecutionControl(run_id=name)
        )
    repo = Repository(storage, task.task_id)
    report = repo.get(repo.root["results"]["newer"])
    meta = repo.get(repo.root["run_metadata"]["newer"])
    if field in {"model_id", "spec_id", "metadata_digest"}:
        key = "records_digest" if field == "metadata_digest" else field
        meta = dataclasses.replace(meta, **{key: "foreign"})
    elif field in {"status", "predicted", "call_ids", "rationale"}:
        rows = repo.get(repo.root["records"]["newer:0"])
        bad_value = {"status": "VALID", "predicted": [], "call_ids": "id", "rationale": 3}[field]
        rows = (dataclasses.replace(rows[0], **{field: bad_value}), rows[1])
        repo.root["records"]["newer:0"] = repo.put(rows)
        report = dataclasses.replace(report, records_digest=records_digest(rows))
        meta = dataclasses.replace(meta, records_digest=report.records_digest)
    else:
        key = "records_digest" if field == "report_digest" else field
        value = {"prediction_source": "replay", "custom_metrics": {}}.get(field, "foreign")
        report = dataclasses.replace(report, **{key: value})
    repo.root["results"]["newer"] = repo.put(report)
    repo.root["run_metadata"]["newer"] = repo.put(meta)
    repo.commit(repo.revision, commit_id="damage")
    task = task.refresh()
    assert not task.optimize(program_id, baseline_evaluation="newer").ok
    plan = task.optimize(program_id)
    assert plan.ok and plan.baseline_reuse.source_ref == "older"
    assert any("newer" in warning for warning in plan.warnings)
    assert len(transport.task_requests) == 4


@pytest.mark.parametrize("damage", [
    "equal_score_swap", "mean", "objectives", "missing_digest", "different_run", "candidate",
    "model", "spec_provenance", "original_spec", "ambiguous",
])
def test_search_proof_shared_with_diagnosis(damage: str) -> None:
    storage, task, program_id, transport = _fixture()
    _capture(task, program_id)
    repo = Repository(storage, task.task_id)
    result = repo.get(repo.root["results"]["s"])
    meta = repo.get(repo.root["run_metadata"]["s"])
    seed, child = result.candidates
    if damage == "equal_score_swap":
        a, b = repo.get(repo.root["validation_records"]["s:0"])
        assert a.score == b.score and a.predicted != b.predicted
        rows = (dataclasses.replace(a, predicted=b.predicted), dataclasses.replace(b, predicted=a.predicted))
        repo.root["validation_records"]["s:0"] = repo.put(rows)
    elif damage in {"mean", "objectives", "candidate"}:
        attrs = {
            "mean": {"validation_score": 1.0},
            "objectives": {"objective_scores": {}},
            "candidate": {"program_id": child.program_id},
        }[damage]
        updated = dataclasses.replace(result, candidates=(dataclasses.replace(seed, **attrs), child))
        repo.root["results"]["s"] = repo.put(updated)
    elif damage in {"missing_digest", "model", "different_run"}:
        attrs = {
            "missing_digest": {"validation_records_digests": {}},
            "model": {"model_fingerprint": "other"},
            "different_run": {"run_id": "other"},
        }[damage]
        repo.root["run_metadata"]["s"] = repo.put(dataclasses.replace(meta, **attrs))
    elif damage == "ambiguous":
        repo.root["runs"]["search:s:0"] = repo.root["runs"]["s"]
    else:
        key = task.definition.seed_spec_id if damage == "original_spec" else "spec:s:0"
        spec = repo.get(repo.root["specs"][key])
        repo.root["specs"][key] = repo.put(dataclasses.replace(spec, search_run_id="other"))
    repo.commit(repo.revision, commit_id="damage")
    task = task.refresh()
    assert not _diagnose(task, "search:s:0", "search:s:1").ok
    assert not task.optimize(seed.program_id, baseline_evaluation="search:s:0").ok
    plan = task.optimize(seed.program_id)
    assert plan.ok and not plan.baseline_reuse.reused and plan.warnings
    assert len(transport.task_requests) == 6


def test_seal_publishes_candidate_digests_and_independent_sources() -> None:
    storage, task, program_id, transport = _fixture()
    first = _capture(task, program_id)
    _capture(task.refresh(), program_id, "second")
    revision = storage.find_commit(task.task_id, "seal-search:s")
    assert revision is not None
    repo = Repository(storage, task.task_id, revision)
    meta = repo.get(repo.root["run_metadata"]["s"])
    assert meta.spec_digest == repo.get(repo.root["specs"][task.definition.seed_spec_id]).spec_digest
    assert meta.validation_records_digests == {
        cid: records_digest(rows) for cid, rows in first.validation_records.items()
    }
    assert len(first.candidates[0].objective_scores) == 1
    diagnostic = _diagnose(task.refresh(), "search:s:0", "search:s:1", "search:second:1").execute()
    assert len(diagnostic.source_refs) == 3
    assert all(item.supporting_family_count <= 1 for item in diagnostic.review_items)
    assert len(transport.task_requests) == 12


@pytest.mark.parametrize("commit", ["forged-success", "finish:s"])
def test_failed_post_test_seal_is_diagnostic_only_even_after_forged_success(
    monkeypatch: pytest.MonkeyPatch, commit: str,
) -> None:
    storage, task, program_id, transport = _fixture()

    def fail_test(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("post-test failed")

    monkeypatch.setattr(SprintEngine, "_evaluate", fail_test)
    with pytest.raises(ExecutionFailed, match="post-test failed"):
        task.optimize(
            program_id, mode="run", reflection_model_id="reflection-model", stop_condition=lambda _: True,
        ).execute(control=ExecutionControl("s"))
    repo = Repository(storage, task.task_id)
    failed = repo.get(repo.root["runs"]["s"])
    hydrated = task.refresh().runs.get("s")
    assert failed.status == "FAILED"
    assert failed.partial.search is None and failed.partial.search_ref is not None
    assert hydrated.partial.search is not None
    assert storage.find_commit(task.task_id, "seal-search:s") is not None
    assert storage.find_commit(task.task_id, "finish:s") is None
    assert _diagnose(task.refresh(), "search:s:0").ok
    assert not task.refresh().optimize(
        program_id="prog:s:0", baseline_evaluation="search:s:0"
    ).ok

    repo.root["runs"]["s"] = repo.put(dataclasses.replace(
        failed, status="SUCCEEDED", phase="SUCCEEDED", result_ref="s", partial=None, error=None,
    ))
    repo.root["results"]["s"] = repo.put(OptimizationResult(
        hydrated.partial.search, EvaluationResult({}, {}), hydrated.partial.runtime_statistics,
    ))
    repo.commit(repo.revision, commit_id=commit)
    task = task.refresh()
    explicit = task.optimize(program_id="prog:s:0", baseline_evaluation="search:s:0")
    auto = task.optimize(program_id="prog:s:0")
    assert not explicit.ok and not auto.baseline_reuse.reused and auto.warnings
    assert not _diagnose(task, "search:s:0").ok
    assert len(transport.task_requests) == 2


def test_successful_run_keeps_sealed_validation_separate_from_post_tests() -> None:
    storage, task, program_id, transport = _fixture()
    task.optimize(
        program_id, mode="run", reflection_model_id="reflection-model", stop_condition=lambda _: True,
    ).execute(control=ExecutionControl("s"))
    assert storage.find_commit(task.task_id, "finish:s") is not None
    task = task.refresh()
    assert _diagnose(task, "search:s:0").ok
    plan = task.optimize(program_id="prog:s:0", baseline_evaluation="search:s:0")
    assert plan.ok and plan.baseline_reuse.reused and plan.baseline_reuse.baseline_score == 0.0
    assert len(transport.task_requests) == 3


@pytest.mark.parametrize("damage", [
    "missing_reflection", "swapped_roles", "run", "result",
])
def test_search_requires_original_finish_and_both_sealed_roles(damage: str) -> None:
    storage, task, program_id, transport = _fixture()
    _capture(task, program_id)
    repo = Repository(storage, task.task_id)
    meta = repo.get(repo.root["run_metadata"]["s"])
    if damage in {"missing_reflection", "swapped_roles"}:
        same = damage == "swapped_roles"
        repo.root["run_metadata"]["s"] = repo.put(dataclasses.replace(
            meta,
            reflection_model_id=meta.model_id if same else "missing",
            reflection_model_fingerprint=meta.model_fingerprint if same else "absent",
        ))
    elif damage == "run":
        run = repo.get(repo.root["runs"]["s"])
        repo.root["runs"]["s"] = repo.put(dataclasses.replace(run, stop_reason="other"))
    else:
        result = repo.get(repo.root["results"]["s"])
        repo.root["results"]["s"] = repo.put(dataclasses.replace(result, seed=result.seed + 1))
    repo.commit(repo.revision, commit_id="rebind")
    task = task.refresh()
    assert not _diagnose(task, "search:s:0").ok
    assert not task.optimize(program_id="prog:s:0", baseline_evaluation="search:s:0").ok
    auto = task.optimize(program_id="prog:s:0")
    assert auto.ok and not auto.baseline_reuse.reused and auto.warnings
    assert len(transport.task_requests) == 6


def test_real_test_excluded_from_reuse() -> None:
    _, task, program_id, transport = _fixture()
    test = task.evaluate(program_id, split="test").execute()
    task = task.refresh()
    assert not task.optimize(program_id, baseline_evaluation=test.run_id).ok
    assert not task.optimize(program_id).baseline_reuse.reused
    assert len(transport.task_requests) == 1


def test_persisted_replay_mode_rejected_by_diagnosis_and_reuse() -> None:
    storage, task, program_id, transport = _fixture()
    report = task.evaluate(program_id, split="train").execute()
    val_report = task.refresh().evaluate(program_id, split="validation").execute()
    calls = len(transport.task_requests)
    repo = Repository(storage, task.task_id)
    for rep in (report, val_report):
        run = repo.get(repo.root["runs"][rep.run_id])
        stored = repo.get(repo.root["results"][rep.run_id])
        repo.root["runs"][rep.run_id] = repo.put(dataclasses.replace(run, mode="replay"))
        repo.root["results"][rep.run_id] = repo.put(
            dataclasses.replace(stored, prediction_source="replay")
        )
    repo.commit(repo.revision, commit_id="craft-replay")
    task = task.refresh()
    plan = task.diagnose(
        SampleSetPlan(split="train", policy=DiagnosticPolicy("v1"), source_refs=(report.run_id,))
    )
    assert not plan.ok
    assert not task.optimize(program_id, baseline_evaluation=val_report.run_id).ok
    assert len(transport.task_requests) == calls


def test_failure_keeps_exception_chain_out_of_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, task, program_id, _ = _fixture()
    marker = "synthetic-response-body"

    def fail(*args: Any, **kwargs: Any) -> None:
        exc = RuntimeError(marker)
        exc.request_id = marker
        raise exc

    monkeypatch.setattr(SprintEngine, "_evaluate", fail)
    with pytest.raises(ExecutionFailed) as caught:
        task.evaluate(program_id, split="validation").execute(control=ExecutionControl(run_id="err"))
    assert str(caught.value.__cause__) == marker
    repo = Repository(storage, task.task_id)
    run = repo.get(repo.root["runs"]["err"])
    assert run.status == "FAILED" and run.error["code"]
    assert marker.encode() not in storage.read_object(task.task_id, repo.root["runs"]["err"])


def test_auto_explicit_and_disabled_baseline_reuse_scope_1() -> None:
    storage = MemoryTaskStorage()
    # Val eval (2 calls: A, B) + reused optimize search (max_metric_calls=4: mb0 C, mb1 C, val child A, B -> 4 new calls)
    # + disabled optimize (fresh val A, B + mb0 C, mb1 C, val child A, B -> 6 calls)
    # + continuation optimize from candidate 1 via search:<run_id>:1 (4 new calls)
    gw_cfg, transport = _make_gateway(
        task_labels=(
            ["A", "B"]  # 1. independent evaluate(validation)
            + ["A", "C", "A", "B"]  # 2. optimize auto-reusing eval (0 seed val calls!)
            + ["A", "B", "A", "C", "A", "B"]  # 3. optimize disabled (fresh seed val calls!)
            + ["A", "C", "A", "B"]  # 4. optimize candidate 1 auto-reusing search:<r>:<cid>
        ),
        reflection_instructions=[
            "先判断评论是否独立。",
            "先判断评论是否自足。",
            "进一步细化评论自足标准。",
        ],
    )
    engine = SprintEngine(
        storage=storage,
        gateway=gw_cfg,
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    inf_a = InferenceSpec()
    inf_b = InferenceSpec(temperature=0.7)

    task = engine.tasks.create(_build_task(max_metric_calls=4))
    prog_a = task.programs.create(task.definition.seed_spec_id, "task-model", inference=inf_a)
    task = task.refresh()

    # Without prior validation evidence, auto reports no_matching_validation and requires > len(val).
    no_ev_plan = task.optimize(
        prog_a.program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=2, reflection_minibatch_size=1),
        reflection_model_id="reflection-model",
    )
    assert no_ev_plan.ok is False
    assert no_ev_plan.baseline_reuse.reused is False
    assert no_ev_plan.baseline_reuse.reason == "no_matching_validation"

    # 1. Run independent validation evaluation.
    eval_report = task.evaluate(prog_a.program_id, split="validation").execute()
    assert math.isclose(eval_report.mean_score, 1.0)
    assert len(transport.task_requests) == 2

    task = task.refresh()

    # Create a second Program with same spec & model_id but different InferenceSpec (B).
    prog_b = task.programs.create(task.definition.seed_spec_id, "task-model", inference=inf_b)
    task = task.refresh()
    caps = gw_cfg.describe("task-model")
    assert compute_model_fingerprint("task-model", caps, inf_b) != compute_model_fingerprint(
        "task-model", caps, inf_a
    )

    # Auto mode under inference B (distinct program_id) does not reuse inference A's eval;
    # explicit ref fails closed on program_id/model_fingerprint mismatch.
    auto_b = task.optimize(
        program_id=prog_b.program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
        reflection_model_id="reflection-model",
    )
    assert auto_b.baseline_reuse.reused is False
    assert auto_b.baseline_reuse.reason == "no_matching_validation"

    explicit_b = task.optimize(
        program_id=prog_b.program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
        reflection_model_id="reflection-model",
        baseline_evaluation=eval_report.run_id,
    )
    assert explicit_b.ok is False
    with pytest.raises(ValueError, match="program_id|model_fingerprint"):
        explicit_b.execute()

    # Test-split evaluation must NOT be reusable as baseline validation (INV-001).
    bad_ref_plan = task.optimize(
        program_id=prog_a.program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="nonexistent-run",
    )
    assert bad_ref_plan.ok is False
    with pytest.raises(ValueError):
        bad_ref_plan.execute()

    # 2. Auto-reuse independent evaluate(validation) for prog_a with inference A.
    before_calls = len(transport.task_requests)
    reuse_plan = task.optimize(
        program_id=prog_a.program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1, seed=0),
        reflection_model_id="reflection-model",
    )
    assert reuse_plan.ok is True
    assert reuse_plan.baseline_reuse.reused is True
    assert reuse_plan.baseline_reuse.source_kind == "evaluate"
    assert reuse_plan.baseline_reuse.source_ref == eval_report.run_id
    assert math.isclose(reuse_plan.baseline_reuse.baseline_score or 0.0, 1.0)
    assert reuse_plan.budget.seed_val_calls == 0
    assert reuse_plan.budget.search_budget_calls == 4

    search_reused = reuse_plan.execute()
    # Zero seed validation task-LM calls executed (only 4 new search calls), and TEST_ONLY never sent.
    new_reqs = transport.task_requests[before_calls:]
    assert len(new_reqs) == 4
    assert all("TEST_ONLY" not in str(req.messages) for req in new_reqs)
    assert search_reused.runtime_statistics.task_requests == 4
    assert search_reused.statistics.metric_calls == 4
    assert search_reused.validation_records is not None
    assert set(search_reused.validation_records) == {"0", "1"}

    task = task.refresh()

    # 3. Disabled mode forces fresh seed validation calls (2 val + 4 search = 6 task-LM calls).
    before_disabled = len(transport.task_requests)
    disabled_plan = task.optimize(
        program_id=prog_a.program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=6, reflection_minibatch_size=1, seed=0),
        reflection_model_id="reflection-model",
        baseline_evaluation=None,
    )
    assert disabled_plan.ok is True
    assert disabled_plan.baseline_reuse.mode == "disabled"
    assert disabled_plan.baseline_reuse.reused is False
    assert disabled_plan.budget.seed_val_calls == 2
    disabled_res = disabled_plan.execute()
    assert len(transport.task_requests) - before_disabled == 6
    assert disabled_res.runtime_statistics.task_requests == 6

    task = task.refresh()

    # 4. Scope I search:<run_id>:<cid> auto-reuse for exported candidate Program.
    cand_1 = search_reused.candidates[1]
    assert cand_1.program_id is not None
    expected_search_ref = f"search:{search_reused.run_id}:{cand_1.candidate_id}"
    before_cont = len(transport.task_requests)
    cont_plan = task.optimize(
        program_id=cand_1.program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1, seed=0),
        reflection_model_id="reflection-model",
    )
    assert cont_plan.ok is True
    assert cont_plan.baseline_reuse.reused is True
    assert cont_plan.baseline_reuse.source_kind == "search"
    assert cont_plan.baseline_reuse.source_ref == expected_search_ref
    assert cont_plan.budget.seed_val_calls == 0

    cont_res = cont_plan.execute()
    assert len(transport.task_requests) - before_cont == 4
    assert cont_res.runtime_statistics.task_requests == 4


def test_reused_records_offline_scoring_and_objective_parity() -> None:
    storage = MemoryTaskStorage()
    gw_cfg, transport = _make_gateway(task_labels=["A", "C"], reflection_instructions=[])
    engine = SprintEngine(
        storage=storage,
        gateway=gw_cfg,
        runtime=RuntimeConfig(num_threads=1),
    )
    inf = InferenceSpec()
    caps = gw_cfg.describe("task-model")
    fingerprint = compute_model_fingerprint("task-model", caps, inf)
    task = engine.tasks.create(_build_task(max_metric_calls=3))
    prog = task.programs.create(task.definition.seed_spec_id, "task-model", inference=inf)
    task = task.refresh()

    eval_report = task.evaluate(prog.program_id, split="validation").execute()
    assert len(transport.task_requests) == 2

    repo = Repository(storage, task.task_id)
    ds: Dataset = repo.get(repo.root["datasets"]["v1"])
    task_def = engine._load_definition(repo)

    # Fresh offline resolution succeeds with 0 additional LM calls and matches exact score + digest.
    resolved = resolve_baseline_validation(
        repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id=prog.program_id,
        model_id="task-model",
        model_fingerprint=fingerprint,
        baseline_evaluation=eval_report.run_id,
    )
    assert resolved.reused is True
    assert math.isclose(resolved.baseline_score or 0.0, eval_report.mean_score)
    assert resolved.records_digest == eval_report.records_digest
    assert len(transport.task_requests) == 2

    # Different model_fingerprint for the same program_id skips under auto with explicit reason
    # and fails closed under explicit ref.
    digest_mismatch_auto = resolve_baseline_validation(
        repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id=prog.program_id,
        model_id="task-model",
        model_fingerprint="0" * 64,
        baseline_evaluation="auto",
    )
    assert digest_mismatch_auto.reused is False
    assert digest_mismatch_auto.reason == "model_fingerprint_mismatch"
    with pytest.raises(ValueError, match="model_fingerprint"):
        resolve_baseline_validation(
            repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id=prog.program_id,
            model_id="task-model",
            model_fingerprint="0" * 64,
            baseline_evaluation=eval_report.run_id,
        )

    # Tampering persisted validation record score fails closed under explicit ref (INV-008)
    # and skips with warning under "auto".
    rec_key = f"{eval_report.run_id}:{eval_report.candidate_id}"
    orig_records = repo.get(repo.root["records"][rec_key])
    tampered = (dataclasses.replace(orig_records[0], score=0.25), *orig_records[1:])
    tampered_repo = Repository(storage, task.task_id)
    tampered_repo.root["records"][rec_key] = tampered_repo.put(tampered)
    tampered_repo.commit(repo.revision, commit_id="tamper-val-score")

    check_repo = Repository(storage, task.task_id)
    with pytest.raises(ValueError, match="records_digest|score mismatch"):
        resolve_baseline_validation(
            check_repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id=prog.program_id,
            model_id="task-model",
            model_fingerprint=fingerprint,
            baseline_evaluation=eval_report.run_id,
        )

    auto_after_tamper = resolve_baseline_validation(
        check_repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id=prog.program_id,
        model_id="task-model",
        model_fingerprint=fingerprint,
        baseline_evaluation="auto",
    )
    assert auto_after_tamper.reused is False
    assert auto_after_tamper.reason == "verification_failed"
    assert any(eval_report.run_id in w for w in auto_after_tamper.warnings)

    # Confirm test-split evaluate run is never accepted as validation baseline (INV-001).
    bad_prog_ref = check_repo.root["programs"][prog.program_id]
    prog_obj: Program = check_repo.get(bad_prog_ref)
    assert prog_obj.model_id == "task-model"
    assert prog_obj.inference == inf
    with pytest.raises(ObjectNotFoundError):
        resolve_baseline_validation(
            check_repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id=prog.program_id,
            model_id="task-model",
            model_fingerprint=fingerprint,
            baseline_evaluation="search:missing-run:0",
        )
    assert len(transport.task_requests) == 2


@pytest.mark.parametrize(
    ("caps_a", "inf_a", "caps_b", "inf_b"),
    [
        (
            ModelCapabilities("task-model", supports_response_schema=True, revision="r1"),
            InferenceSpec(temperature=0.0),
            ModelCapabilities("task-model", supports_response_schema=True, revision="r1"),
            InferenceSpec(temperature=0.5),
        ),
        (
            ModelCapabilities("task-model", supports_response_schema=True, revision="r1"),
            InferenceSpec(),
            ModelCapabilities("task-model", supports_response_schema=True, revision="r2"),
            InferenceSpec(),
        ),
        (
            ModelCapabilities("task-model", supports_response_schema=True, revision="r1"),
            InferenceSpec(),
            ModelCapabilities("task-model", supports_response_schema=False, revision="r1"),
            InferenceSpec(),
        ),
    ],
)
def test_baseline_reuse_isolates_inference_revision_and_schema_capability(
    caps_a: ModelCapabilities,
    inf_a: InferenceSpec,
    caps_b: ModelCapabilities,
    inf_b: InferenceSpec,
) -> None:
    storage = MemoryTaskStorage()
    gw, transport = _make_gateway(["A", "B", "A", "B"], [], capabilities={"task-model": caps_a})
    engine = SprintEngine(storage=storage, gateway=gw, runtime=RuntimeConfig(num_threads=1))
    task = engine.tasks.create(_build_task(max_metric_calls=4))
    prog = task.programs.create(task.definition.seed_spec_id, "task-model", inference=inf_a)
    task = task.refresh()
    ev = task.evaluate(prog.program_id, split="validation").execute()
    assert len(transport.task_requests) == 2

    fp_a = compute_model_fingerprint("task-model", caps_a, inf_a)
    fp_b = compute_model_fingerprint("task-model", caps_b, inf_b)
    assert fp_a != fp_b

    gw.capabilities["task-model"] = caps_b
    task = task.refresh()
    repo = Repository(storage, task.task_id)
    ds: Dataset = repo.get(repo.root["datasets"]["v1"])
    task_def = engine._load_definition(repo)

    auto = resolve_baseline_validation(
        repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id=prog.program_id,
        model_id="task-model",
        model_fingerprint=fp_b,
        baseline_evaluation="auto",
    )
    assert auto.reused is False
    assert auto.reason == "model_fingerprint_mismatch"
    with pytest.raises(ValueError, match="model_fingerprint"):
        resolve_baseline_validation(
            repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id=prog.program_id,
            model_id="task-model",
            model_fingerprint=fp_b,
            baseline_evaluation=ev.run_id,
        )


@pytest.mark.parametrize("mode", ["search", "run"])
def test_seed_program_reuses_captured_search_baseline_auto_and_explicit(mode: str) -> None:
    _storage, task, seed_program_id, transport = _fixture()
    task.optimize(
        seed_program_id,
        mode=mode,
        reflection_model_id="reflection-model",
        baseline_evaluation=None,
    ).execute(control=ExecutionControl(run_id="prev"))
    task = task.refresh()

    for baseline_eval in ("auto", "search:prev:0"):
        plan = task.optimize(
            seed_program_id,
            mode="search",
            optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1, seed=0),
            reflection_model_id="reflection-model",
            baseline_evaluation=baseline_eval,
        )
        assert plan.ok is True
        assert plan.baseline_reuse.reused is True
        assert plan.baseline_reuse.source_kind == "search"
        assert plan.baseline_reuse.source_ref == "search:prev:0"
        assert plan.budget.seed_val_calls == 0

    # Execute the auto-reused plan and verify zero seed validation task-LM calls.
    before_calls = len(transport.task_requests)
    auto_plan = task.optimize(
        seed_program_id,
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1, seed=0),
        reflection_model_id="reflection-model",
        baseline_evaluation="auto",
    )
    res = auto_plan.execute(control=ExecutionControl(run_id="next"))
    assert len(transport.task_requests) - before_calls == 4
    assert res.runtime_statistics.task_requests == 4
    assert res.statistics.metric_calls == 4


def test_seed_program_rejects_non_baseline_and_drifted_spec_inference_or_fingerprint() -> None:
    _storage, task, seed_program_id, transport = _fixture()
    prev = _capture(task, seed_program_id, run_id="s")
    assert len(prev.candidates) >= 2 and prev.candidates[1].candidate_id == "1"
    task = task.refresh()

    # Non-baseline candidate "1" must fail closed for the original seed program_id.
    bad_cand = task.optimize(
        seed_program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="search:s:1",
    )
    assert bad_cand.ok is False
    with pytest.raises(ValueError, match="program_id"):
        bad_cand.execute()

    # Changed spec (distinct program_id bound to candidate "1"'s spec) must not reuse search:s:0.
    prog_other_spec = task.programs.create("spec:s:1", "task-model")
    task = task.refresh()
    auto_spec = task.optimize(
        prog_other_spec.program_id,
        mode="search",
        reflection_model_id="reflection-model",
    )
    assert auto_spec.baseline_reuse.reused is False
    assert auto_spec.baseline_reuse.reason == "no_matching_validation"
    explicit_spec = task.optimize(
        prog_other_spec.program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="search:s:0",
    )
    assert explicit_spec.ok is False
    with pytest.raises(ValueError, match="program_id"):
        explicit_spec.execute()

    # Changed inference creates a distinct program_id and must not reuse.
    prog_other_inf = task.programs.create(
        task.definition.seed_spec_id,
        "task-model",
        inference=InferenceSpec(temperature=0.7),
    )
    task = task.refresh()
    auto_inf = task.optimize(
        prog_other_inf.program_id,
        mode="search",
        reflection_model_id="reflection-model",
    )
    assert auto_inf.baseline_reuse.reused is False
    assert auto_inf.baseline_reuse.reason == "no_matching_validation"
    explicit_inf = task.optimize(
        prog_other_inf.program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="search:s:0",
    )
    assert explicit_inf.ok is False
    with pytest.raises(ValueError, match="program_id"):
        explicit_inf.execute()

    # Changed gateway ModelCapabilities (revision / supports_response_schema) must fail closed.
    for new_caps in (
        ModelCapabilities("task-model", supports_response_schema=True, revision="r2"),
        ModelCapabilities("task-model", supports_response_schema=False, revision="r1"),
    ):
        transport.capabilities["task-model"] = new_caps
        auto_fp = task.optimize(
            seed_program_id,
            mode="search",
            reflection_model_id="reflection-model",
        )
        assert auto_fp.baseline_reuse.reused is False
        assert auto_fp.baseline_reuse.reason == "model_fingerprint_mismatch"
        explicit_fp = task.optimize(
            seed_program_id,
            mode="search",
            reflection_model_id="reflection-model",
            baseline_evaluation="search:s:0",
        )
        assert explicit_fp.ok is False
        with pytest.raises(ValueError, match="model_fingerprint"):
            explicit_fp.execute()


def test_auto_mode_silently_skips_uncaptured_prior_searches() -> None:
    storage = MemoryTaskStorage()
    gw, transport = _make_gateway(["B", "C", "A", "C", "A", "B"] * 4, ["change"] * 4)
    uncaptured_engine = SprintEngine(
        storage=storage,
        gateway=gw,
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=False),
    )
    task = uncaptured_engine.tasks.create(_build_task(max_metric_calls=6))
    seed_program = task.programs.create(task.definition.seed_spec_id, "task-model")
    task = task.refresh()

    # 1. Only an uncaptured search exists -> auto skips silently with no verification_failed warning.
    _capture(task, seed_program.program_id, run_id="uncap-only")
    task = task.refresh()
    plan_only = task.optimize(
        seed_program.program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="auto",
    )
    assert plan_only.baseline_reuse.reused is False
    assert plan_only.baseline_reuse.reason == "no_matching_validation"
    assert not any("verification_failed" in w for w in plan_only.warnings)

    # Explicit reference to an uncaptured search still fails closed.
    explicit_uncap = task.optimize(
        seed_program.program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="search:uncap-only:0",
    )
    assert explicit_uncap.ok is False
    with pytest.raises(ValueError, match="unavailable"):
        explicit_uncap.execute()
    repo = Repository(storage, task.task_id)
    ds: Dataset = repo.get(repo.root["datasets"]["v1"])
    task_def = uncaptured_engine._load_definition(repo)
    caps = gw.describe("task-model")
    fingerprint = compute_model_fingerprint("task-model", caps, InferenceSpec())
    with pytest.raises(ObjectNotFoundError):
        resolve_baseline_validation(
            repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id=seed_program.program_id,
            model_id="task-model",
            model_fingerprint=fingerprint,
            baseline_evaluation="search:uncap-only:0",
        )

    # 2. Older captured search followed by newer uncaptured search -> auto selects older cleanly.
    captured_engine = SprintEngine(
        storage=storage,
        gateway=gw,
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    cap_task = captured_engine.tasks.get(task.task_id)
    _capture(cap_task, seed_program.program_id, run_id="cap-older")
    uncap_task = uncaptured_engine.tasks.get(task.task_id)
    _capture(uncap_task, seed_program.program_id, run_id="uncap-newer")
    final_task = captured_engine.tasks.get(task.task_id)

    plan_with_older = final_task.optimize(
        seed_program.program_id,
        mode="search",
        reflection_model_id="reflection-model",
        baseline_evaluation="auto",
    )
    assert plan_with_older.ok is True
    assert plan_with_older.baseline_reuse.reused is True
    assert plan_with_older.baseline_reuse.source_kind == "search"
    assert plan_with_older.baseline_reuse.source_ref == "search:cap-older:0"
    assert not any("verification_failed" in w for w in plan_with_older.warnings)
    assert len(transport.task_requests) > 0
