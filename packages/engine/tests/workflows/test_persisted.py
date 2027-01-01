"""End-to-end persisted workflow test across three isolated Python subprocesses (v0.2)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import dspy

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EvaluationPolicy,
    ExecutionCancelled,
    ExecutionControl,
    ExecutionFailed,
    GEPAConfig,
    InferenceSpec,
    ModelCapabilities,
    ModelGatewayError,
    ModelRequest,
    ModelResponse,
    ObserverConfig,
    PredictionStatus,
    ReviewDecision,
    RuntimeConfig,
    SampleSetPlan,
    SprintEngine,
    Task,
    TokenUsage,
)
from sprint.engine.storage import ObjectNotFoundError

PROPOSED_V1 = "先判断评论是否脱离简介自足。"
PROPOSED_V2 = "结合复核修正规则再判断评论完整性。"
TASK_MODEL_ID = "task-model"
REFL_MODEL_ID = "refl-model"
TASK_INFERENCE = InferenceSpec()
REFL_INFERENCE = InferenceSpec()


def _load_sqlite_storage() -> type[Any]:
    storage_path = Path(__file__).resolve().parents[2] / "examples" / "sqlite_storage.py"
    spec = importlib.util.spec_from_file_location("example_sqlite_storage", storage_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SQLiteStorage


class _StubModelGateway:
    """Deterministic in-memory host ModelGateway with optional failure injection."""

    def __init__(
        self,
        task_seq: str,
        reflection_instructions: list[str],
        *,
        fail_task_on: int | None = None,
    ) -> None:
        self._task_iter = iter(task_seq)
        self._refl_iter = iter(reflection_instructions)
        self._fail_task_on = fail_task_on
        self._task_count = 0

    def describe(self, model_id: str) -> ModelCapabilities:
        if model_id not in (TASK_MODEL_ID, REFL_MODEL_ID):
            raise KeyError(f"Unknown model_id: {model_id!r}")
        return ModelCapabilities(model_id=model_id, supports_response_schema=True, revision="r1")

    def complete(self, request: ModelRequest) -> ModelResponse:
        if request.role == "reflection":
            text = json.dumps({"new_instruction": next(self._refl_iter)}, ensure_ascii=False)
            return ModelResponse(
                text=text,
                usage=TokenUsage(input_tokens=10, output_tokens=4, total_tokens=14),
                provider_request_id="persisted-refl-req",
                response_model=request.model_id,
                http_status=200,
            )
        self._task_count += 1
        if self._fail_task_on is not None and self._task_count == self._fail_task_on:
            raise ModelGatewayError("simulated model outage", error_code="UPSTREAM_ERROR")
        return ModelResponse(
            text=json.dumps({"label": next(self._task_iter)}, ensure_ascii=False),
            usage=TokenUsage(input_tokens=10, output_tokens=4, total_tokens=14),
            provider_request_id="persisted-task-req",
            response_model=request.model_id,
            http_status=200,
        )


def _make_gateway(
    task_seq: str,
    reflection_instructions: list[str],
    *,
    fail_task_on: int | None = None,
) -> _StubModelGateway:
    return _StubModelGateway(
        task_seq, reflection_instructions, fail_task_on=fail_task_on
    )


def _row(sample_id: str, review: str, label: str, synopsis: str = "") -> dspy.Example:
    return dspy.Example(
        sample_id=sample_id,
        review=review,
        synopsis=synopsis,
        label=label,
        metadata={"trust_by_target": {"completeness": "TRUSTED"}},
    ).with_inputs("review", "synopsis")


def _instruction(program: dspy.Module) -> str:
    predictors = list(program.named_predictors())
    assert len(predictors) == 1
    return predictors[0][1].signature.instructions


def _build_task() -> ClassificationTask:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    dataset = Dataset(
        train=[
            _row("tr-1", "还是前一本好。", "A"),
            _row("tr-2", "这本需要看简介。", "B", "只介绍书名。"),
            _row("tr-3", "《霜林》结构紧凑。", "C"),
        ],
        validation=[_row("val-1", "《山路》插图精美。", "A")],
        test=[
            _row("test-1", "《雾谷》故事完整。", "A"),
            _row("test-2", "这本书值得看。", "B", "只介绍《渡口》。"),
            _row("test-3", "那本更好看。", "C"),
        ],
        version="v1",
    )
    return ClassificationTask(
        program=dspy.Predict("review, synopsis -> label"),
        targets=(target,),
        dataset=dataset,
        evaluation=EvaluationPolicy(),
        optimizer=GEPAConfig(
            max_metric_calls=4,
            reflection_minibatch_size=1,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            use_merge=False,
            seed=0,
        ),
    )


def _stage_a(db_path: Path, _task_id: str) -> dict[str, Any]:
    sqlite_storage_cls = _load_sqlite_storage()
    with sqlite_storage_cls(db_path) as storage:
        eval_seq = "CBC" + "CBC"
        search_seq = "AACA"
        post_eval_seq = "AAC" + "ABC"
        engine = SprintEngine(
            storage=storage,
            gateway=_make_gateway(eval_seq + search_seq + post_eval_seq, [PROPOSED_V1]),
            runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
        )
        task = engine.tasks.create(_build_task())
        assert task.revision == 1
        seed_prog = task.programs.create(
            task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE
        )
        task = task.refresh()
        assert task.revision == 2
        task_id = task.task_id

        rep1 = task.evaluate(seed_prog.program_id, split="train", family_id="fam-1").execute()
        task = task.refresh()
        rep2 = task.evaluate(seed_prog.program_id, split="train", family_id="fam-2").execute()
        task = task.refresh()
        assert rep1.prediction_source == "program"

        plan = SampleSetPlan(
            split="train",
            policy=DiagnosticPolicy(
                version="diag-v1",
                min_sources=2,
            ),
            source_refs=(rep1.run_id, rep2.run_id),
            reference=(rep1.run_id, rep1.candidate_id),
        )

        opt = task.optimize(
            seed_prog.program_id,
            mode="run",
            reflection_model_id=REFL_MODEL_ID,
            reflection_inference=REFL_INFERENCE,
            sample_plan=plan,
        ).execute()
        assert len(opt.search.candidates) == 2
        assert opt.search.baseline_id == "0"
        assert opt.search.candidates[1].parent_ids == ("0",)
        assert opt.search.candidates[1].program is not None
        assert PROPOSED_V1 in _instruction(opt.search.candidates[1].program)
        assert opt.sample_sets is not None
        assert opt.sample_sets.ref is not None
        assert opt.sample_sets.members is None

        assert opt.search.runtime_statistics.task_requests == 4
        assert opt.search.runtime_statistics.reflection_requests == 1
        assert opt.runtime_statistics.task_requests == 10
        assert opt.runtime_statistics.reflection_requests == 1
        assert len(opt.runtime_statistics.attempts) == 11
        assert opt.evaluation.reports["0"].runtime_statistics.task_requests == 3
        assert opt.evaluation.reports["1"].runtime_statistics.task_requests == 3
        assert math.isclose(opt.evaluation.reports["0"].exact_match_accuracy, 2 / 3)
        assert math.isclose(opt.evaluation.reports["1"].exact_match_accuracy, 1.0)
        comp = opt.evaluation.comparisons["1"]
        assert (comp.both_correct, comp.fixed, comp.regressed, comp.both_wrong) == (2, 1, 0, 0)

        # Partial failure during candidate 1 evaluation preserves sealed search + baseline report.
        fail_engine = SprintEngine(
            storage=storage,
            gateway=_make_gateway(search_seq + eval_seq, [PROPOSED_V1], fail_task_on=8),
            runtime=RuntimeConfig(num_threads=1),
        )
        fail_ctrl = ExecutionControl(run_id="run-fail")
        try:
            fail_engine.tasks.get(task_id).optimize(
                seed_prog.program_id,
                mode="run",
                reflection_model_id=REFL_MODEL_ID,
                reflection_inference=REFL_INFERENCE,
                baseline_evaluation=None,
            ).execute(control=fail_ctrl)
        except ExecutionFailed as exc:
            assert exc.run_id == "run-fail"
        else:
            raise AssertionError("Expected ExecutionFailed on simulated model outage")

        # Cancellation after search seals preserves partial search and skips test evaluation.
        cancel_ctrl = ExecutionControl(run_id="run-cancel")

        def _cancel_on_eval(event: Any) -> None:
            if event.kind == "STATE_CHANGED" and event.state == "EVALUATING":
                cancel_ctrl.request_cancel()

        cancel_engine = SprintEngine(
            storage=storage,
            gateway=_make_gateway(search_seq + eval_seq, [PROPOSED_V1]),
            runtime=RuntimeConfig(num_threads=1),
            observer=ObserverConfig(event_handler=_cancel_on_eval),
        )
        try:
            cancel_engine.tasks.get(task_id).optimize(
                seed_prog.program_id,
                mode="run",
                reflection_model_id=REFL_MODEL_ID,
                reflection_inference=REFL_INFERENCE,
                baseline_evaluation=None,
            ).execute(control=cancel_ctrl)
        except ExecutionCancelled as exc:
            assert exc.run_id == "run-cancel"
        else:
            raise AssertionError("Expected ExecutionCancelled after search phase")

        return {
            "pid": os.getpid(),
            "task_id": task_id,
            "opt_run_id": opt.search.run_id,
            "sample_set_ref": opt.sample_sets.ref,
            "selected_program_id": opt.search.candidates[1].program_id,
        }


def _collect_pages(fetch: Any) -> list[Any]:
    items: list[Any] = []
    cursor: str | None = None
    while True:
        page = fetch(cursor)
        items.extend(page.items)
        if not page.has_more:
            return items
        cursor = page.next_cursor


def _stage_b(db_path: Path, task_id: str) -> dict[str, Any]:
    sqlite_storage_cls = _load_sqlite_storage()
    with sqlite_storage_cls(db_path) as storage:
        view = Task.load(storage, task_id)
        assert view.active_run_id is None
        assert view.definition.current_dataset_version == "v1"

        all_runs = _collect_pages(lambda c: view.runs.list(cursor=c, limit=2))
        statuses = {r.run_id: (r.mode, r.status) for r in all_runs}
        assert statuses["run-fail"] == ("run", "FAILED")
        assert statuses["run-cancel"] == ("run", "CANCELLED")

        fail_rec = view.runs.get("run-fail")
        assert fail_rec.error is not None
        assert fail_rec.partial is not None and fail_rec.partial.search is not None
        assert len(fail_rec.partial.completed_reports) == 1
        assert fail_rec.partial.completed_reports[0].candidate_id == "0"
        assert fail_rec.partial.runtime_statistics.task_requests == 8
        assert fail_rec.partial.runtime_statistics.reflection_requests == 1
        cancel_rec = view.runs.get("run-cancel")
        assert cancel_rec.error is None
        assert cancel_rec.partial is not None and cancel_rec.partial.search is not None
        assert cancel_rec.partial.completed_reports == ()
        assert cancel_rec.partial.runtime_statistics.task_requests == 4
        assert cancel_rec.partial.runtime_statistics.reflection_requests == 1

        for non_succeeded in ("run-fail", "run-cancel"):
            try:
                view.results.get(non_succeeded)
            except ObjectNotFoundError:
                pass
            else:
                raise AssertionError(f"Non-succeeded run {non_succeeded!r} appeared in results")

        all_results = _collect_pages(lambda c: view.results.list(cursor=c, limit=2))
        assert all(r.run_id not in ("run-fail", "run-cancel") for r in all_results)
        run_results = [r for r in all_results if r.mode == "run"]
        assert len(run_results) == 1
        res = view.results.get(run_results[0].run_id)
        assert res.search is not None
        assert all(c.program is None and c.program_id is not None for c in res.search.candidates)
        assert res.search.runtime_statistics.task_requests == 4
        assert res.search.runtime_statistics.reflection_requests == 1
        assert res.value.runtime_statistics.task_requests == 10
        assert res.value.runtime_statistics.reflection_requests == 1

        cands = _collect_pages(lambda c: res.candidates_page(cursor=c, limit=1))
        assert [c.candidate_id for c in cands] == ["0", "1"]
        reports = _collect_pages(lambda c: res.reports_page(cursor=c, limit=1))
        assert len(reports) == 2

        p1 = res.records(candidate_id="1", limit=2)
        assert len(p1.items) == 2 and p1.has_more and p1.total_count == 3
        p2 = res.records(candidate_id="1", cursor=p1.next_cursor, limit=2)
        assert len(p2.items) == 1 and not p2.has_more
        recs_c1 = (*p1.items, *p2.items)
        assert [r.sample_id for r in recs_c1] == ["test-1", "test-2", "test-3"]
        assert [r.predicted["completeness"] for r in recs_c1] == ["A", "B", "C"]
        assert res.search.validation_dataset_version == "v1"
        assert res.search.validation_records is None
        for cid in ("0", "1"):
            page = res.records(source="search", candidate_id=cid)
            assert page.total_count == 1
            assert page.items[0].sample_id == "val-1"
            assert page.items[0].candidate_id == cid
            assert page.items[0].predicted == {"completeness": "A"}

        recs_c0 = _collect_pages(lambda c: res.records(candidate_id="0", cursor=c, limit=2))
        assert [r.predicted["completeness"] for r in recs_c0] == ["A", "A", "C"]

        sample_sets = view.samples.list().items
        assert len(sample_sets) == 1
        ss_ref = sample_sets[0].ref
        suspected = view.samples.query(
            ref=ss_ref, target="completeness", any_tags=("SUSPECTED_LABEL",)
        )
        assert [m.sample_id for m in suspected.items] == ["tr-1"]

        union_items = _collect_pages(
            lambda c: view.samples.query(
                ref=ss_ref,
                target="completeness",
                any_tags=("SUSPECTED_LABEL",),
                cursor=c,
                limit=1,
            )
        )
        assert [m.sample_id for m in union_items] == ["tr-1"]
        assert view.diagnostics.get(ss_ref).policy_version == "diag-v1"

        return {
            "pid": os.getpid(),
            "opt_run_id": res.run_id,
            "sample_set_ref": ss_ref,
            "selected_program_id": cands[1].program_id,
        }


def _stage_c(db_path: Path, task_id: str) -> dict[str, Any]:
    sqlite_storage_cls = _load_sqlite_storage()
    with sqlite_storage_cls(db_path) as storage:
        search_seq = "AACA"
        eval_seq = "ABC" + "ABC"
        engine = SprintEngine(
            storage=storage,
            gateway=_make_gateway(search_seq + eval_seq, [PROPOSED_V2]),
            runtime=RuntimeConfig(num_threads=1),
        )
        before = engine.tasks.get(task_id)
        old_rev = before.revision
        old_run = before.runs.list(mode="run", status="SUCCEEDED").items[0]
        assert old_run.sample_set_ref is not None
        selected_pid = before.results.get(old_run.run_id).search.candidates[1].program_id
        assert selected_pid is not None

        decisions = [
            ReviewDecision(
                sample_id="tr-1",
                target="completeness",
                outcome="RELABEL",
                new_label="C",
                reason="Confirmed C after review",
            ),
        ]
        updated = before.datasets.apply_reviews(
            decisions,
            sample_set_ref=old_run.sample_set_ref,
        ).execute()
        assert updated.revision == old_rev + 1
        assert updated.definition.current_dataset_version == "v2"

        ds_v1 = updated.datasets.get("v1")
        ds_v2 = updated.datasets.get("v2")
        assert {ex["sample_id"]: ex["label"] for ex in ds_v1.train}["tr-1"] == "A"
        assert {ex["sample_id"]: ex["label"] for ex in ds_v2.train}["tr-1"] == "C"
        assert (
            engine.tasks.get(task_id, revision=old_rev).definition.current_dataset_version == "v1"
        )

        opt2 = updated.optimize(
            program_id=selected_pid,
            mode="run",
            reflection_model_id=REFL_MODEL_ID,
            reflection_inference=REFL_INFERENCE,
        ).execute()
        assert opt2.search.candidates[0].program is not None
        assert opt2.search.candidates[1].program is not None
        assert PROPOSED_V1 in _instruction(opt2.search.candidates[0].program)
        assert PROPOSED_V2 in _instruction(opt2.search.candidates[1].program)
        assert opt2.search.runtime_statistics.task_requests == 4
        assert opt2.search.runtime_statistics.reflection_requests == 1
        assert opt2.runtime_statistics.task_requests == 10
        assert opt2.runtime_statistics.reflection_requests == 1

        final_view = engine.tasks.get(task_id)
        assert final_view.active_run_id is None
        old_run_after = final_view.runs.get(old_run.run_id)
        new_run = final_view.runs.get(opt2.search.run_id)
        assert old_run_after.dataset_version == "v1"
        assert new_run.status == "SUCCEEDED"
        assert new_run.dataset_version == "v2"
        assert new_run.program_id == selected_pid
        assert final_view.results.get(old_run.run_id).reports["1"].dataset_version == "v1"
        new_res = final_view.results.get(opt2.search.run_id)
        assert new_res.reports["1"].dataset_version == "v2"
        assert new_res.records(candidate_id="1").total_count == 3

        return {
            "pid": os.getpid(),
            "new_run_id": opt2.search.run_id,
            "dataset_version": new_run.dataset_version,
            "baseline_program_id": new_run.program_id,
        }


def _run_subprocess(stage: str, db_path: Path, task_id: str, cwd: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve()), stage, str(db_path), task_id],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Stage {stage} failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_persisted_three_subprocess_workflow(tmp_path: Path) -> None:
    db_path = tmp_path / "persisted_workflow.db"

    out_a = _run_subprocess("a", db_path, "-", tmp_path)
    task_id = out_a["task_id"]
    out_b = _run_subprocess("b", db_path, task_id, tmp_path)
    out_c = _run_subprocess("c", db_path, task_id, tmp_path)

    pids = {os.getpid(), out_a["pid"], out_b["pid"], out_c["pid"]}
    assert len(pids) == 4
    assert out_b["opt_run_id"] == out_a["opt_run_id"]
    assert out_b["sample_set_ref"] == out_a["sample_set_ref"]
    assert out_b["selected_program_id"] == out_a["selected_program_id"]
    assert out_c["baseline_program_id"] == out_a["selected_program_id"]
    assert out_c["dataset_version"] == "v2"
    assert out_c["new_run_id"] != out_a["opt_run_id"]


def test_validation_evidence_is_explicit_versioned_and_read_only() -> None:
    import pytest

    from sprint.engine.storage import CommitConflictError, MemoryTaskStorage

    storage = MemoryTaskStorage()
    runtime = RuntimeConfig(capture_search_predictions=True)
    engine = SprintEngine(
        storage=storage,
        gateway=_make_gateway("BACB", [PROPOSED_V1]),
        runtime=runtime,
    )
    task = engine.tasks.create(_build_task())
    prog = task.programs.create(task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE)
    task = task.refresh()
    plan = task.optimize(
        prog.program_id,
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
    )
    search = plan.execute(control=ExecutionControl(run_id="s:1"))
    assert search.validation_records is not None
    assert search.runtime_statistics.task_requests == 4
    offline = SprintEngine(storage=storage, runtime=runtime)
    view = offline.tasks.get(task.task_id)
    assert not view.samples.list().items
    result = view.results.get("s:1")
    assert not result.reports
    for cid in ("0", "1"):
        page = result.records(source="search", candidate_id=cid)
        assert page.items == search.validation_records[cid]
        assert page.items[0].score == 0 and page.items[0].status == PredictionStatus.VALID
    # Idempotent retry of succeeded run works offline via direct workflow or plan from original revision.
    from sprint.engine.workflows.optimization import optimize as _wf_optimize

    retry = _wf_optimize(
        offline,
        task.task_id,
        program_id=prog.program_id,
        expected_revision=task.revision,
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
        control=ExecutionControl(run_id="s:1"),
    )
    assert retry.validation_records == search.validation_records
    assert offline.tasks.get(task.task_id).revision == view.revision
    with pytest.raises(CommitConflictError):
        _wf_optimize(
            SprintEngine(storage=storage),
            task.task_id,
            program_id=prog.program_id,
            reflection_model_id=REFL_MODEL_ID,
            reflection_inference=REFL_INFERENCE,
            control=ExecutionControl(run_id="s:1"),
        )

    diag_plan = SampleSetPlan(
        split="validation",
        policy=DiagnosticPolicy(version="pick"),
        source_refs=("search:s:1:0", "search:s:1:1"),
        reference=("s:1", "0"),
    )
    diag = view.diagnose(diag_plan).execute()
    assert diag.split == "validation" and diag.dataset_version == "v1"
    assert diag.review_items[0].reasons == ("DISAGREEMENT",)
    assert len({v.family_id for v in diag.review_items[0].source_votes}) == 1
    assert view.optimize(prog.program_id, sample_plan=diag_plan).ok is False
    view = view.refresh()
    assert view.datasets.apply_reviews([], sample_set_ref=diag.sample_sets.ref).ok is False
    view = view.datasets.add_samples([_row("new", "新增样本", "B")], new_version="v2").execute()
    assert view.diagnose(diag_plan).ok is False
    assert view.diagnose(diag_plan, dataset_version="v1").execute() == diag


def test_capture_recovers_unconfirmed_commit_and_missing_history() -> None:
    import pytest

    from sprint.engine.storage import CommitUnconfirmed, MemoryTaskStorage

    class LostAck(MemoryTaskStorage):
        offline = False

        def commit_root(self, task_id: str, **kwargs: Any) -> int:
            revision = super().commit_root(task_id, **kwargs)
            if kwargs["commit_id"] == "finish:captured":
                self.offline = True
                raise TimeoutError()
            return revision

        def find_commit(self, task_id: str, commit_id: str) -> int | None:
            if self.offline:
                raise TimeoutError()
            return super().find_commit(task_id, commit_id)

    storage = LostAck()
    runtime = RuntimeConfig(capture_search_predictions=True)
    engine = SprintEngine(
        storage=storage,
        gateway=_make_gateway("BACB", [PROPOSED_V1]),
        runtime=runtime,
    )
    task = engine.tasks.create(_build_task())
    prog = task.programs.create(task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE)
    task = task.refresh()
    plan = task.optimize(
        prog.program_id,
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
    )
    with pytest.raises(CommitUnconfirmed) as error:
        plan.execute(control=ExecutionControl(run_id="captured"))
    storage.offline = False
    reader = SprintEngine(storage=storage, runtime=runtime)
    assert (
        reader.resolve_commit(task.task_id, error.value.commit_id)
        == reader.tasks.get(task.task_id).revision
    )
    retry = plan.execute(control=ExecutionControl(run_id="captured"))
    assert set(retry.validation_records) == {"0", "1"}

    no_capture = SprintEngine(
        storage=storage,
        gateway=_make_gateway("BACB", [PROPOSED_V1]),
        runtime=RuntimeConfig(),
    )
    no_capture.tasks.get(task.task_id).optimize(
        prog.program_id,
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
        baseline_evaluation=None,
    ).execute(control=ExecutionControl(run_id="legacy"))
    refreshed = reader.tasks.get(task.task_id)
    with pytest.raises(ObjectNotFoundError, match="unavailable"):
        refreshed.results.get("legacy").records(source="search", candidate_id="0")
    bad_diag = refreshed.diagnose(
        SampleSetPlan(
            split="validation",
            source_refs=("search:legacy:0",),
            policy=DiagnosticPolicy("v1"),
        )
    )
    assert bad_diag.ok is False
    with pytest.raises(ValueError, match="unavailable"):
        bad_diag.execute()


def test_cancel_during_capture_staging_does_not_publish_rows(monkeypatch: Any) -> None:
    import pytest

    from sprint.engine._persistence import Repository
    from sprint.engine.storage import MemoryTaskStorage
    from sprint.engine.workflows import validation

    storage = MemoryTaskStorage()
    engine = SprintEngine(
        storage=storage,
        gateway=_make_gateway("BACB", [PROPOSED_V1]),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    control = ExecutionControl(run_id="cancel-seal")
    task = engine.tasks.create(_build_task())
    prog = task.programs.create(task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE)
    task = task.refresh()
    stage = validation.stage_validation

    def cancel(*args: Any) -> None:
        stage(*args)
        control.request_cancel()

    monkeypatch.setattr(validation, "stage_validation", cancel)
    with pytest.raises(ExecutionCancelled):
        task.optimize(
            prog.program_id,
            reflection_model_id=REFL_MODEL_ID,
            reflection_inference=REFL_INFERENCE,
        ).execute(control=control)
    assert not Repository(storage, task.task_id).root.get("validation_records")
    assert "cancel-seal" not in Repository(storage, task.task_id).root.get("sealed_searches", {})
    assert engine.tasks.get(task.task_id).runs.get("cancel-seal").partial.search is None


def test_sealed_search_dedup_in_search_and_run_modes_and_recovery(monkeypatch: Any) -> None:
    import pytest

    from sprint.engine._persistence import Repository
    from sprint.engine.storage import (
        CommitConflictError,
        CommitUnconfirmed,
        MemoryTaskStorage,
        StorageCorruptionError,
    )
    from sprint.engine.workflows import validation

    # (a) mode="search": sealed_searches[run_id] == results[run_id], zero duplicate SearchResult blobs,
    #     SEALING RunRecord does not inline SearchResult or duplicate runtime_statistics.
    storage = MemoryTaskStorage()
    engine = SprintEngine(
        storage=storage,
        gateway=_make_gateway("AACA", [PROPOSED_V1]),
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    task = engine.tasks.create(_build_task())
    prog = task.programs.create(
        task.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE
    )
    task = task.refresh()

    search_res = task.optimize(
        prog.program_id,
        mode="search",
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
        baseline_evaluation=None,
    ).execute(control=ExecutionControl(run_id="s-dedup"))
    assert search_res.run_id == "s-dedup"

    seal_rev = storage.find_commit(task.task_id, "seal-search:s-dedup")
    finish_rev = storage.find_commit(task.task_id, "finish:s-dedup")
    assert seal_rev is not None and finish_rev is not None
    sealed_repo = Repository(storage, task.task_id, seal_rev)
    final_repo = Repository(storage, task.task_id, finish_rev)

    sealed_ref = sealed_repo.root["sealed_searches"]["s-dedup"]
    assert final_repo.root["sealed_searches"]["s-dedup"] == sealed_ref
    assert final_repo.root["results"]["s-dedup"] == sealed_ref

    raw_sealed_run = sealed_repo.get(sealed_repo.root["runs"]["s-dedup"])
    assert raw_sealed_run.phase == "SEALING"
    assert raw_sealed_run.partial.search is None
    assert raw_sealed_run.partial.search_ref == sealed_ref
    assert raw_sealed_run.partial.runtime_statistics is None

    sealed_run_bytes = storage.read_object(task.task_id, sealed_repo.root["runs"]["s-dedup"])
    sealed_search_bytes = storage.read_object(task.task_id, sealed_ref)
    assert b"SearchResult" not in sealed_run_bytes
    assert len(sealed_run_bytes) < len(sealed_search_bytes)

    # Hydrated view at seal_rev transparently restores partial.search and partial.runtime_statistics.
    hydrated_at_seal = Task.load(storage, task.task_id, revision=seal_rev).runs.get("s-dedup")
    assert hydrated_at_seal.partial.search is not None
    assert hydrated_at_seal.partial.search.run_id == "s-dedup"
    assert hydrated_at_seal.partial.runtime_statistics is not None
    assert (
        hydrated_at_seal.partial.runtime_statistics
        == hydrated_at_seal.partial.search.runtime_statistics
    )

    # (e) Pre-reservation collision on sealed_searches is rejected with zero writes or model calls.
    collide_storage = MemoryTaskStorage()
    collide_gateway = _make_gateway("AACA", [PROPOSED_V1])
    collide_engine = SprintEngine(
        storage=collide_storage,
        gateway=collide_gateway,
        runtime=RuntimeConfig(num_threads=1),
    )
    ctask = collide_engine.tasks.create(_build_task())
    cprog = ctask.programs.create(
        ctask.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE
    )
    crepo = Repository(collide_storage, ctask.task_id)
    sentinel_ref = crepo.put(())
    crepo.root.setdefault("sealed_searches", {})["collide"] = sentinel_ref
    crepo.commit(crepo.revision, commit_id="preexisting-seal")
    ctask = ctask.refresh()
    calls_before = collide_gateway._task_count
    rev_before = ctask.revision
    with pytest.raises(CommitConflictError) as exc_info:
        ctask.optimize(
            cprog.program_id,
            mode="search",
            reflection_model_id=REFL_MODEL_ID,
            reflection_inference=REFL_INFERENCE,
            baseline_evaluation=None,
        ).execute(control=ExecutionControl(run_id="collide"))
    assert exc_info.value.identifier == "collide"
    assert collide_gateway._task_count == calls_before
    assert ctask.refresh().revision == rev_before
    assert Repository(collide_storage, ctask.task_id).root["sealed_searches"]["collide"] == sentinel_ref

    # (b) mode="run": seal-report does not re-inline SearchResult.
    run_storage = MemoryTaskStorage()
    run_engine = SprintEngine(
        storage=run_storage,
        gateway=_make_gateway("AACA" + "AAC" + "ABC", [PROPOSED_V1]),
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    rtask = run_engine.tasks.create(_build_task())
    rprog = rtask.programs.create(
        rtask.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE
    )
    rtask = rtask.refresh()
    rtask.optimize(
        rprog.program_id,
        mode="run",
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
        baseline_evaluation=None,
    ).execute(control=ExecutionControl(run_id="r-dedup"))

    r_seal_ref = Repository(run_storage, rtask.task_id).root["sealed_searches"]["r-dedup"]
    for cid in ("0", "1"):
        rep_rev = run_storage.find_commit(rtask.task_id, f"seal-report:r-dedup:{cid}")
        assert rep_rev is not None
        rep_repo = Repository(run_storage, rtask.task_id, rep_rev)
        raw_rep_run = rep_repo.get(rep_repo.root["runs"]["r-dedup"])
        assert raw_rep_run.partial.search is None
        assert raw_rep_run.partial.search_ref == r_seal_ref
        rep_run_bytes = run_storage.read_object(rtask.task_id, rep_repo.root["runs"]["r-dedup"])
        assert b"SearchResult" not in rep_run_bytes

    # (c) CommitUnconfirmed on seal-search reconciles cleanly and preserves hydrated partial.search.
    from sprint.engine._persistence import resolve_commit

    uc_storage = MemoryTaskStorage()
    orig_commit = uc_storage.commit_root
    orig_find = uc_storage.find_commit
    lost_commits: set[str] = set()
    hide_find = False

    def _lose_seal_ack(
        task_id: str,
        *,
        expected_revision: int,
        commit_id: str,
        data: bytes,
    ) -> int:
        nonlocal hide_find
        if commit_id == "seal-search:s-uc":
            if commit_id not in lost_commits:
                lost_commits.add(commit_id)
                hide_find = True
                orig_commit(
                    task_id,
                    expected_revision=expected_revision,
                    commit_id=commit_id,
                    data=data,
                )
            if hide_find:
                raise RuntimeError("simulated lost ack")
        return orig_commit(
            task_id,
            expected_revision=expected_revision,
            commit_id=commit_id,
            data=data,
        )

    def _hide_until_recovered(task_id: str, commit_id: str) -> int | None:
        if hide_find and commit_id == "seal-search:s-uc":
            return None
        return orig_find(task_id, commit_id)

    uc_storage.commit_root = _lose_seal_ack  # type: ignore[method-assign]
    uc_storage.find_commit = _hide_until_recovered  # type: ignore[method-assign]
    uc_engine = SprintEngine(
        storage=uc_storage,
        gateway=_make_gateway("AACA", [PROPOSED_V1]),
        runtime=RuntimeConfig(num_threads=1),
    )
    utask = uc_engine.tasks.create(_build_task())
    uprog = utask.programs.create(
        utask.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE
    )
    utask = utask.refresh()
    with pytest.raises(CommitUnconfirmed):
        utask.optimize(
            uprog.program_id,
            mode="search",
            reflection_model_id=REFL_MODEL_ID,
            reflection_inference=REFL_INFERENCE,
            baseline_evaluation=None,
        ).execute(control=ExecutionControl(run_id="s-uc"))
    hide_find = False
    confirmed_rev = resolve_commit(uc_storage, utask.task_id, "seal-search:s-uc")
    assert confirmed_rev is not None
    uc_hydrated = Task.load(uc_storage, utask.task_id, revision=confirmed_rev).runs.get("s-uc")
    assert uc_hydrated.status == "RUNNING"
    assert uc_hydrated.partial.search is not None
    assert uc_hydrated.partial.search.run_id == "s-uc"
    assert uc_hydrated.partial.runtime_statistics is not None

    # Tampered sealed_searches entry fails closed on Task.runs.get.
    tamper_repo = Repository(uc_storage, utask.task_id)
    tamper_repo.root["sealed_searches"]["s-uc"] = tamper_repo.put(())
    tamper_repo.commit(tamper_repo.revision, commit_id="tamper-seal")
    with pytest.raises(StorageCorruptionError, match="does not match"):
        Task.load(uc_storage, utask.task_id).runs.get("s-uc")

    # (d) Legacy inline PartialRunState (search set, search_ref=None, no sealed_searches key)
    #     still passes _history and _sealed_search.
    from sprint.engine._managed import PartialRunState

    l_hist_storage = MemoryTaskStorage()
    l_hist_engine = SprintEngine(
        storage=l_hist_storage,
        gateway=_make_gateway("AACA", [PROPOSED_V1]),
        runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
    )
    htask = l_hist_engine.tasks.create(_build_task())
    hprog = htask.programs.create(
        htask.definition.seed_spec_id, TASK_MODEL_ID, inference=TASK_INFERENCE
    )
    htask = htask.refresh()
    h_search = htask.optimize(
        hprog.program_id,
        mode="search",
        reflection_model_id=REFL_MODEL_ID,
        reflection_inference=REFL_INFERENCE,
        baseline_evaluation=None,
    ).execute(control=ExecutionControl(run_id="s-hist-src"))
    h_src_repo = Repository(l_hist_storage, htask.task_id)
    h_src_run = h_src_repo.get(h_src_repo.root["runs"]["s-hist-src"])
    h_src_meta = h_src_repo.get(h_src_repo.root["run_metadata"]["s-hist-src"])
    h_src_search = h_src_repo.get(h_src_repo.root["sealed_searches"]["s-hist-src"])
    # Write a fresh inline seal-search:s-hist-legacy -> fail:s-hist-legacy history.
    inline_repo = Repository(l_hist_storage, htask.task_id)
    inline_base_rev = inline_repo.revision
    inline_base_run = h_src_run.__class__(
        run_id="s-hist-legacy",
        mode="search",
        status="RUNNING",
        dataset_version=h_src_run.dataset_version,
        program_id=h_src_run.program_id,
        request_key="req-legacy",
        revision=inline_base_rev,
        phase="SEARCHING",
    )
    inline_meta = h_src_meta.__class__(
        run_id="s-hist-legacy",
        family_id=h_src_meta.family_id,
        dataset_version=h_src_meta.dataset_version,
        split="validation",
        program_id=h_src_meta.program_id,
        spec_id=h_src_meta.spec_id,
        spec_digest=h_src_meta.spec_digest,
        model_id=h_src_meta.model_id,
        model_fingerprint=h_src_meta.model_fingerprint,
        reflection_model_id=h_src_meta.reflection_model_id,
        reflection_model_fingerprint=h_src_meta.reflection_model_fingerprint,
    )
    inline_repo.root["runs"]["s-hist-legacy"] = inline_repo.put(inline_base_run)
    inline_repo.root["run_metadata"]["s-hist-legacy"] = inline_repo.put(inline_meta)
    inline_repo.root["active"] = "s-hist-legacy"
    rev_r = inline_repo.commit(inline_repo.revision, commit_id="reserve:s-hist-legacy")
    inline_repo = Repository(l_hist_storage, htask.task_id, rev_r)
    inline_search_obj = h_src_search.__class__(
        run_id="s-hist-legacy",
        candidates=h_src_search.candidates,
        baseline_id=h_src_search.baseline_id,
        optimizer_best_id=h_src_search.optimizer_best_id,
        seed=h_src_search.seed,
        iterations=h_src_search.iterations,
        statistics=h_src_search.statistics,
        runtime_statistics=h_search.runtime_statistics,
        validation_dataset_version=h_src_search.validation_dataset_version,
    )
    inline_sealed = inline_base_run.__class__(
        run_id="s-hist-legacy",
        mode="search",
        status="RUNNING",
        dataset_version=h_src_run.dataset_version,
        program_id=h_src_run.program_id,
        partial=PartialRunState(search=inline_search_obj, runtime_statistics=h_search.runtime_statistics),
        request_key="req-legacy",
        revision=inline_base_rev,
        phase="SEALING",
    )
    inline_repo.root["runs"]["s-hist-legacy"] = inline_repo.put(inline_sealed)
    rev_s = inline_repo.commit(rev_r, commit_id="seal-search:s-hist-legacy")
    inline_repo = Repository(l_hist_storage, htask.task_id, rev_s)
    inline_failed = inline_sealed.__class__(
        run_id="s-hist-legacy",
        mode="search",
        status="FAILED",
        dataset_version=h_src_run.dataset_version,
        program_id=h_src_run.program_id,
        partial=PartialRunState(search=inline_search_obj, runtime_statistics=h_search.runtime_statistics),
        request_key="req-legacy",
        revision=inline_base_rev,
        phase="SEALING",
    )
    inline_repo.root["runs"]["s-hist-legacy"] = inline_repo.put(inline_failed)
    inline_repo.root["active"] = None
    rev_f = inline_repo.commit(rev_s, commit_id="fail:s-hist-legacy")
    final_inline_repo = Repository(l_hist_storage, htask.task_id, rev_f)
    assert "s-hist-legacy" not in final_inline_repo.root.get("sealed_searches", {})
    found_search, _, _ = validation._sealed_search(
        final_inline_repo, "s-hist-legacy", h_src_run.dataset_version, require_success=False
    )
    assert found_search == inline_search_obj
    # Public read view also returns inline partial.search unchanged.
    assert (
        Task.load(l_hist_storage, htask.task_id, revision=rev_f)
        .runs.get("s-hist-legacy")
        .partial.search
        == inline_search_obj
    )


if __name__ == "__main__":
    _stage = sys.argv[1]
    _db = Path(sys.argv[2])
    _task_id = sys.argv[3]
    _handlers = {"a": _stage_a, "b": _stage_b, "c": _stage_c}
    print(json.dumps(_handlers[_stage](_db, _task_id)))
