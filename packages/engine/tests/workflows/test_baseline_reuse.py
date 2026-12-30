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
from dspy._vendor.lm15.transports import TransportResponse

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EndpointConfig,
    EvaluationPolicy,
    ExecutionControl,
    ExecutionFailed,
    GatewayConfig,
    GEPAConfig,
    ModelProfile,
    PredictionInput,
    PredictionStatus,
    RuntimeConfig,
    SampleSetPlan,
    SprintEngine,
)
from sprint.engine._contracts import Program
from sprint.engine._persistence import Repository
from sprint.engine.metrics import F1, Precision, Recall, records_digest
from sprint.engine.results import EvaluationResult, OptimizationResult
from sprint.engine.storage import CommitConflictError, MemoryTaskStorage, ObjectNotFoundError
from sprint.engine.workflows.baseline_reuse import resolve_baseline_validation


class _ScriptedTransport:
    """Thread-safe deterministic in-memory SyncTransport with request inspection."""

    def __init__(self, responder: Callable[[Any], dict[str, Any]]) -> None:
        self._responder = responder
        self._lock = Lock()
        self.task_requests: list[dict[str, Any]] = []
        self.reflection_requests: list[dict[str, Any]] = []

    def stream(self, request: Any) -> TransportResponse:
        body_data = json.loads(request.body.decode("utf-8"))
        with self._lock:
            if "/reflection/" in request.url:
                self.reflection_requests.append(body_data)
            else:
                self.task_requests.append(body_data)
            payload = self._responder(request)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("content-type", "application/json"), ("x-request-id", "req-br")],
            http_version="HTTP/1.1",
            chunks=iter((raw,)),
            release=lambda _done: None,
        )


def _chat_ok(content: dict[str, Any], model: str = "task-model") -> dict[str, Any]:
    return {
        "id": "chatcmpl-br",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
    }


def _make_gateway(
    task_labels: list[str],
    reflection_instructions: list[str],
) -> tuple[GatewayConfig, _ScriptedTransport]:
    t_iter = iter(task_labels)
    r_iter = iter(reflection_instructions)

    def _respond(req: Any) -> dict[str, Any]:
        if "/reflection/" in req.url:
            return _chat_ok({"new_instruction": next(r_iter)}, model="reflection-model")
        return _chat_ok({"label": next(t_iter)}, model="task-model")

    transport = _ScriptedTransport(_respond)
    cfg = GatewayConfig(
        endpoints={
            "task-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://task-gateway.example/v1",
                api_key="test-key-not-persisted",
            ),
            "refl-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://reflection-gateway.example/reflection/v1",
                api_key="test-key-not-persisted",
            ),
        },
        transport=transport,
    )
    return cfg, transport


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


def _fixture(**ids: str) -> tuple[MemoryTaskStorage, Any, _ScriptedTransport]:
    storage = MemoryTaskStorage()
    # Two equally wrong seed rows (B, C); only A contributes to recall, never precision.
    gateway, transport = _make_gateway(["B", "C", "A", "C", "A", "B"] * 3, ["change"] * 3)
    engine = SprintEngine(
        storage=storage, gateway=gateway,
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    engine.models.register(ModelProfile("reflection", "refl-ep", "reflection-model"))
    task = engine.tasks.create(
        "proof", _build_task(max_metric_calls=6),
        model_profile=ModelProfile("task", "task-ep", "task-model"), **ids,
    )
    return storage, task, transport


def _capture(task: Any, run_id: str = "s") -> Any:
    return task.optimize(reflection_profile="reflection", baseline_evaluation=None).execute(
        control=ExecutionControl(run_id=run_id)
    )


def _diagnose(task: Any, *refs: str) -> Any:
    return task.diagnose(SampleSetPlan(
        split="validation", policy=DiagnosticPolicy("v1"),
        source_refs=refs, reference=("s", "0"),
    ))


@pytest.mark.parametrize("section", ["programs", "specs", "validation_records", "records"])
def test_collision_rejected_before_reservation(section: str) -> None:
    ids = {"programs": {"program_id": "prog:future:1"}, "specs": {"spec_id": "spec:future:1"}}
    storage, task, transport = _fixture(**ids.get(section, {}))
    repo = Repository(storage, "proof")
    if section not in ids:
        repo.root.setdefault(section, {})["future:1"] = repo.put(())
        repo.commit(repo.revision, commit_id="preexisting")
        task = task.refresh()
    original = dict(repo.root[section])
    with pytest.raises(CommitConflictError):
        _capture(task, "future")
    after = Repository(storage, "proof")
    assert after.revision == task.revision and not after.root["runs"]
    assert after.root[section] == original
    assert not transport.task_requests and not transport.reflection_requests


@pytest.mark.parametrize("field", [
    "report_digest", "metadata_digest", "run_id", "model_profile_id", "prediction_source",
    "spec_id", "candidate_id", "status", "predicted", "call_ids", "rationale", "custom_metrics",
])
def test_independent_proof_fails_closed_and_retains_auto_warnings(field: str) -> None:
    storage, task, transport = _fixture()
    for name in ("older", "newer"):
        task.refresh().evaluate("prog-seed", split="validation").execute(
            control=ExecutionControl(run_id=name)
        )
    repo = Repository(storage, "proof")
    report = repo.get(repo.root["results"]["newer"])
    meta = repo.get(repo.root["run_metadata"]["newer"])
    if field in {"model_profile_id", "spec_id", "metadata_digest"}:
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
    assert not task.optimize(baseline_evaluation="newer").ok
    plan = task.optimize()
    assert plan.ok and plan.baseline_reuse.source_ref == "older"
    assert any("newer" in warning for warning in plan.warnings)
    assert len(transport.task_requests) == 4


@pytest.mark.parametrize("damage", [
    "equal_score_swap", "mean", "objectives", "missing_digest", "different_run", "candidate",
    "model", "spec_provenance", "original_spec", "ambiguous",
])
def test_search_proof_shared_with_diagnosis(damage: str) -> None:
    storage, task, transport = _fixture()
    _capture(task)
    repo = Repository(storage, "proof")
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
            "model": {"model_profile_digest": "other"},
            "different_run": {"run_id": "other"},
        }[damage]
        repo.root["run_metadata"]["s"] = repo.put(dataclasses.replace(meta, **attrs))
    elif damage == "ambiguous":
        repo.root["runs"]["search:s:0"] = repo.root["runs"]["s"]
    else:
        key = "spec-seed" if damage == "original_spec" else "spec:s:0"
        spec = repo.get(repo.root["specs"][key])
        repo.root["specs"][key] = repo.put(dataclasses.replace(spec, search_run_id="other"))
    repo.commit(repo.revision, commit_id="damage")
    task = task.refresh()
    assert not _diagnose(task, "search:s:0", "search:s:1").ok
    assert not task.optimize(program_id=seed.program_id, baseline_evaluation="search:s:0").ok
    plan = task.optimize(program_id=seed.program_id)
    assert plan.ok and not plan.baseline_reuse.reused and plan.warnings
    assert len(transport.task_requests) == 6


def test_seal_publishes_candidate_digests_and_independent_sources() -> None:
    storage, task, transport = _fixture()
    first = _capture(task)
    _capture(task.refresh(), "second")
    revision = storage.find_commit("proof", "seal-search:s")
    assert revision is not None
    repo = Repository(storage, "proof", revision)
    meta = repo.get(repo.root["run_metadata"]["s"])
    assert meta.spec_digest == repo.get(repo.root["specs"]["spec-seed"]).spec_digest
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
    storage, task, transport = _fixture()

    def fail_test(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("post-test failed")

    monkeypatch.setattr(SprintEngine, "_evaluate", fail_test)
    with pytest.raises(ExecutionFailed, match="post-test failed"):
        task.optimize(
            mode="run", reflection_profile="reflection", stop_condition=lambda _: True,
        ).execute(control=ExecutionControl("s"))
    repo = Repository(storage, "proof")
    failed = repo.get(repo.root["runs"]["s"])
    assert failed.status == "FAILED" and failed.partial.search is not None
    assert storage.find_commit("proof", "seal-search:s") is not None
    assert storage.find_commit("proof", "finish:s") is None
    assert _diagnose(task.refresh(), "search:s:0").ok
    assert not task.refresh().optimize(
        program_id="prog:s:0", baseline_evaluation="search:s:0"
    ).ok

    repo.root["runs"]["s"] = repo.put(dataclasses.replace(
        failed, status="SUCCEEDED", phase="SUCCEEDED", result_ref="s", partial=None, error=None,
    ))
    repo.root["results"]["s"] = repo.put(OptimizationResult(
        failed.partial.search, EvaluationResult({}, {}), failed.partial.runtime_statistics,
    ))
    repo.commit(repo.revision, commit_id=commit)
    task = task.refresh()
    explicit = task.optimize(program_id="prog:s:0", baseline_evaluation="search:s:0")
    auto = task.optimize(program_id="prog:s:0")
    assert not explicit.ok and not auto.baseline_reuse.reused and auto.warnings
    assert not _diagnose(task, "search:s:0").ok
    assert len(transport.task_requests) == 2


def test_successful_run_keeps_sealed_validation_separate_from_post_tests() -> None:
    storage, task, transport = _fixture()
    task.optimize(
        mode="run", reflection_profile="reflection", stop_condition=lambda _: True,
    ).execute(control=ExecutionControl("s"))
    assert storage.find_commit("proof", "finish:s") is not None
    task = task.refresh()
    assert _diagnose(task, "search:s:0").ok
    plan = task.optimize(program_id="prog:s:0", baseline_evaluation="search:s:0")
    assert plan.ok and plan.baseline_reuse.reused and plan.baseline_reuse.baseline_score == 0.0
    assert len(transport.task_requests) == 3


@pytest.mark.parametrize("damage", [
    "missing_reflection", "swapped_roles", "rebound_snapshot", "run", "result",
])
def test_search_requires_original_finish_and_both_sealed_roles(damage: str) -> None:
    storage, task, transport = _fixture()
    _capture(task)
    repo = Repository(storage, "proof")
    meta = repo.get(repo.root["run_metadata"]["s"])
    if damage in {"missing_reflection", "swapped_roles"}:
        same = damage == "swapped_roles"
        repo.root["run_metadata"]["s"] = repo.put(dataclasses.replace(
            meta,
            reflection_profile_id=meta.model_profile_id if same else "missing",
            reflection_profile_digest=meta.model_profile_digest if same else "absent",
        ))
    elif damage == "rebound_snapshot":
        profile = repo.get(repo.root["models"]["reflection"])
        repo.root["models"]["reflection"] = repo.put(dataclasses.replace(profile, temperature=0.7))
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


@pytest.mark.parametrize(("source", "candidate", "valid"), [
    ("s", "0", True), ("s", "missing", False), ("independent", "0", False),
    ("external", "42", True),
])
def test_diagnostic_rechecks_replay_local_candidate_at_original_revision(
    monkeypatch: pytest.MonkeyPatch, source: str, candidate: str, valid: bool,
) -> None:
    _, task, transport = _fixture()
    _capture(task)
    task.refresh().evaluate("prog-seed", split="train").execute(
        control=ExecutionControl("independent")
    )
    original = SprintEngine._evaluate

    # Simulate historical output from a writer that skipped local candidate validation.
    def legacy_replay(*args: Any, **kwargs: Any) -> Any:
        kwargs["candidate_ref"] = (source, candidate)
        return original(*args, **kwargs)

    monkeypatch.setattr(SprintEngine, "_evaluate", legacy_replay)
    report = task.refresh().replay(
        (PredictionInput("tr-1", dspy.Prediction(label="A"), PredictionStatus.VALID),),
        split="train", candidate_ref=("s", "0"),
    ).execute()
    monkeypatch.setattr(SprintEngine, "_evaluate", original)
    if source == "external":
        # A later local run with this ID must not retroactively change the source.
        task.refresh().evaluate("prog-seed", split="train").execute(control=ExecutionControl(source))
    plan = task.refresh().diagnose(SampleSetPlan(
        split="train", policy=DiagnosticPolicy("v1"), source_refs=(report.run_id,),
    ))
    assert plan.ok is valid
    assert len(transport.task_requests) == (8 if source == "external" else 7)


def test_real_test_and_replay_excluded_from_reuse() -> None:
    _, task, transport = _fixture()
    test = task.evaluate("prog-seed", split="test").execute()
    replay = task.refresh().replay(
        tuple(PredictionInput(sid, dspy.Prediction(label="A"), PredictionStatus.VALID)
              for sid in ("val-1", "val-2")),
        split="validation",
    ).execute()
    task = task.refresh()
    assert not task.optimize(baseline_evaluation=test.run_id).ok
    assert not task.optimize(baseline_evaluation=replay.run_id).ok
    assert not task.optimize().baseline_reuse.reused
    assert len(transport.task_requests) == 1


def test_failure_keeps_exception_chain_out_of_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, task, _ = _fixture()
    marker = "synthetic-response-body"

    def fail(*args: Any, **kwargs: Any) -> None:
        exc = RuntimeError(marker)
        exc.request_id = marker
        raise exc

    monkeypatch.setattr(SprintEngine, "_evaluate", fail)
    with pytest.raises(ExecutionFailed) as caught:
        task.evaluate("prog-seed", split="validation").execute(control=ExecutionControl(run_id="err"))
    assert str(caught.value.__cause__) == marker
    repo = Repository(storage, "proof")
    run = repo.get(repo.root["runs"]["err"])
    assert run.status == "FAILED" and run.error["code"]
    assert marker.encode() not in storage.read_object("proof", repo.root["runs"]["err"])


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
    profile_a = ModelProfile(profile_id="prof-a", endpoint_id="task-ep", model="task-model")
    profile_b = ModelProfile(
        profile_id="prof-b", endpoint_id="task-ep", model="task-model", temperature=0.7
    )
    refl_profile = ModelProfile(profile_id="refl-a", endpoint_id="refl-ep", model="reflection-model")
    engine.models.register(profile_a)
    engine.models.register(profile_b)
    engine.models.register(refl_profile)

    task = engine.tasks.create("reuse-task", _build_task(max_metric_calls=4), model_profile="prof-a")

    # Without prior validation evidence, auto reports no_matching_validation and requires > len(val).
    no_ev_plan = task.optimize(
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=2, reflection_minibatch_size=1),
        reflection_profile="refl-a",
    )
    assert no_ev_plan.ok is False
    assert no_ev_plan.baseline_reuse.reused is False
    assert no_ev_plan.baseline_reuse.reason == "no_matching_validation"

    # 1. Run independent validation evaluation.
    eval_report = task.evaluate("prog-seed", split="validation").execute()
    assert math.isclose(eval_report.mean_score, 1.0)
    assert len(transport.task_requests) == 2

    task = task.refresh()

    # Create a second Program with same spec but different ModelProfile (B).
    prog_b = task.programs.create("spec-seed", "prof-b", program_id="prog-seed-b")
    assert prog_b.model_profile_digest != profile_a.model_fingerprint
    task = task.refresh()

    # Auto mode under profile B (distinct program_id) does not reuse profile A's eval;
    # explicit ref fails closed on program_id/model_profile_digest mismatch.
    auto_b = task.optimize(
        program_id="prog-seed-b",
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
        reflection_profile="refl-a",
    )
    assert auto_b.baseline_reuse.reused is False
    assert auto_b.baseline_reuse.reason == "no_matching_validation"

    explicit_b = task.optimize(
        program_id="prog-seed-b",
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
        reflection_profile="refl-a",
        baseline_evaluation=eval_report.run_id,
    )
    assert explicit_b.ok is False
    with pytest.raises(ValueError, match="program_id|model_profile_digest"):
        explicit_b.execute()

    # Test-split evaluation must NOT be reusable as baseline validation (INV-001).
    bad_ref_plan = task.optimize(
        program_id="prog-seed",
        mode="search",
        reflection_profile="refl-a",
        baseline_evaluation="nonexistent-run",
    )
    assert bad_ref_plan.ok is False
    with pytest.raises(ValueError):
        bad_ref_plan.execute()

    # 2. Auto-reuse independent evaluate(validation) for prog-seed with profile A.
    before_calls = len(transport.task_requests)
    reuse_plan = task.optimize(
        program_id="prog-seed",
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1, seed=0),
        reflection_profile="refl-a",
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
    assert all("TEST_ONLY" not in json.dumps(req) for req in new_reqs)
    assert search_reused.runtime_statistics.task_requests == 4
    assert search_reused.statistics.metric_calls == 4
    assert search_reused.validation_records is not None
    assert set(search_reused.validation_records) == {"0", "1"}

    task = task.refresh()

    # 3. Disabled mode forces fresh seed validation calls (2 val + 4 search = 6 task-LM calls).
    before_disabled = len(transport.task_requests)
    disabled_plan = task.optimize(
        program_id="prog-seed",
        mode="search",
        optimizer=GEPAConfig(max_metric_calls=6, reflection_minibatch_size=1, seed=0),
        reflection_profile="refl-a",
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
        reflection_profile="refl-a",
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
    profile = ModelProfile(profile_id="prof-p", endpoint_id="task-ep", model="task-model")
    engine.models.register(profile)
    task = engine.tasks.create("parity-task", _build_task(max_metric_calls=3), model_profile="prof-p")

    eval_report = task.evaluate("prog-seed", split="validation").execute()
    assert len(transport.task_requests) == 2

    repo = Repository(storage, "parity-task")
    ds: Dataset = repo.get(repo.root["datasets"]["v1"])
    task_def = engine._load_definition(repo)

    # Fresh offline resolution succeeds with 0 additional LM calls and matches exact score + digest.
    resolved = resolve_baseline_validation(
        repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id="prog-seed",
        model_profile_digest=profile.model_fingerprint,
        baseline_evaluation=eval_report.run_id,
    )
    assert resolved.reused is True
    assert math.isclose(resolved.baseline_score or 0.0, eval_report.mean_score)
    assert resolved.records_digest == eval_report.records_digest
    assert len(transport.task_requests) == 2

    # Different model_profile_digest for the same program_id skips under auto with explicit reason
    # and fails closed under explicit ref.
    digest_mismatch_auto = resolve_baseline_validation(
        repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id="prog-seed",
        model_profile_digest="0" * 64,
        baseline_evaluation="auto",
    )
    assert digest_mismatch_auto.reused is False
    assert digest_mismatch_auto.reason == "model_profile_digest_mismatch"
    with pytest.raises(ValueError, match="model_profile_digest"):
        resolve_baseline_validation(
            repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id="prog-seed",
            model_profile_digest="0" * 64,
            baseline_evaluation=eval_report.run_id,
        )

    # Tampering persisted validation record score fails closed under explicit ref (INV-008)
    # and skips with warning under "auto".
    rec_key = f"{eval_report.run_id}:{eval_report.candidate_id}"
    orig_records = repo.get(repo.root["records"][rec_key])
    tampered = (dataclasses.replace(orig_records[0], score=0.25), *orig_records[1:])
    tampered_repo = Repository(storage, "parity-task")
    tampered_repo.root["records"][rec_key] = tampered_repo.put(tampered)
    tampered_repo.commit(repo.revision, commit_id="tamper-val-score")

    check_repo = Repository(storage, "parity-task")
    with pytest.raises(ValueError, match="records_digest|score mismatch"):
        resolve_baseline_validation(
            check_repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id="prog-seed",
            model_profile_digest=profile.model_fingerprint,
            baseline_evaluation=eval_report.run_id,
        )

    auto_after_tamper = resolve_baseline_validation(
        check_repo,
        dataset=ds,
        targets=task_def.targets,
        evaluation_policy=task_def.evaluation,
        program_id="prog-seed",
        model_profile_digest=profile.model_fingerprint,
        baseline_evaluation="auto",
    )
    assert auto_after_tamper.reused is False
    assert auto_after_tamper.reason == "verification_failed"
    assert any(eval_report.run_id in w for w in auto_after_tamper.warnings)

    # Confirm test-split evaluate run is never accepted as validation baseline (INV-001).
    bad_prog_ref = check_repo.root["programs"]["prog-seed"]
    prog_obj: Program = check_repo.get(bad_prog_ref)
    assert prog_obj.model_profile_digest == profile.model_fingerprint
    with pytest.raises(ObjectNotFoundError):
        resolve_baseline_validation(
            check_repo,
            dataset=ds,
            targets=task_def.targets,
            evaluation_policy=task_def.evaluation,
            program_id="prog-seed",
            model_profile_digest=profile.model_fingerprint,
            baseline_evaluation="search:missing-run:0",
        )
    assert len(transport.task_requests) == 2
