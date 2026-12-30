"""End-to-end persisted workflow test across three isolated Python subprocesses (v0.2)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dspy
from dspy._vendor.lm15.transports import TransportResponse

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EndpointConfig,
    EvaluationPolicy,
    ExecutionCancelled,
    ExecutionControl,
    ExecutionFailed,
    GatewayConfig,
    GEPAConfig,
    ModelProfile,
    ObserverConfig,
    PredictionInput,
    PredictionStatus,
    ReviewDecision,
    RuntimeConfig,
    SampleSetPlan,
    SprintEngine,
    TargetSignal,
    Task,
)
from sprint.engine.storage import ObjectNotFoundError

PROPOSED_V1 = "先判断评论是否脱离简介自足。"
PROPOSED_V2 = "结合复核修正规则再判断评论完整性。"
PROFILE_ID = "persisted-profile-v1"
REFL_PROFILE_ID = "persisted-refl-v1"


def _load_sqlite_storage() -> type[Any]:
    storage_path = Path(__file__).resolve().parents[2] / "examples" / "sqlite_storage.py"
    spec = importlib.util.spec_from_file_location("example_sqlite_storage", storage_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SQLiteStorage


class _MockTransport:
    """Deterministic in-memory SyncTransport with optional failure injection."""

    def __init__(
        self,
        responder: Callable[[Any], dict[str, Any]],
        *,
        fail_task_on: int | None = None,
    ) -> None:
        self._responder = responder
        self._fail_task_on = fail_task_on
        self._task_count = 0

    def stream(self, request: Any) -> TransportResponse:
        if "/reflection/" not in request.url:
            self._task_count += 1
            if self._fail_task_on is not None and self._task_count == self._fail_task_on:
                raise RuntimeError("simulated model outage")
        payload = self._responder(request)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("content-type", "application/json"), ("x-request-id", "persisted-req")],
            http_version="HTTP/1.1",
            chunks=iter((raw,)),
            release=lambda _done: None,
        )


def _chat_ok(content: dict[str, Any], model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-persisted",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }


def _make_gateway(
    task_seq: str,
    reflection_instructions: list[str],
    *,
    fail_task_on: int | None = None,
) -> GatewayConfig:
    t_iter = iter(task_seq)
    r_iter = iter(reflection_instructions)

    def _respond(request: Any) -> dict[str, Any]:
        if "/reflection/" in request.url:
            return _chat_ok({"new_instruction": next(r_iter)}, "refl-model")
        return _chat_ok({"label": next(t_iter)}, "task-model")

    return GatewayConfig(
        endpoints={
            "task-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://task-gateway.example/v1",
                api_key="ephemeral-key",
                max_retries=0,
            ),
            "refl-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://reflection-gateway.example/reflection/v1",
                api_key="ephemeral-key",
                max_retries=0,
            ),
        },
        transport=_MockTransport(_respond, fail_task_on=fail_task_on),
    )


def _task_profile() -> ModelProfile:
    return ModelProfile(profile_id=PROFILE_ID, endpoint_id="task-ep", model="task-model")


def _refl_profile() -> ModelProfile:
    return ModelProfile(profile_id=REFL_PROFILE_ID, endpoint_id="refl-ep", model="refl-model")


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


def _stage_a(db_path: Path, task_id: str) -> dict[str, Any]:
    sqlite_storage_cls = _load_sqlite_storage()
    with sqlite_storage_cls(db_path) as storage:
        replay_engine = SprintEngine(storage=storage, runtime=RuntimeConfig(num_threads=1))
        replay_engine.models.register(_task_profile())
        replay_engine.models.register(_refl_profile())
        task = replay_engine.tasks.create(task_id, _build_task(), model_profile=PROFILE_ID)
        assert task.revision == 1

        preds_fam1 = (
            PredictionInput(
                "tr-1",
                dspy.Prediction(label="C"),
                PredictionStatus.VALID,
                signals={
                    "completeness": TargetSignal(
                        profile_id=PROFILE_ID,
                        probabilities={"A": 0.10, "B": 0.10, "C": 0.80},
                    )
                },
            ),
            PredictionInput(
                "tr-2",
                dspy.Prediction(label="B"),
                PredictionStatus.VALID,
                signals={
                    "completeness": TargetSignal(
                        profile_id=PROFILE_ID,
                        probabilities={"A": 0.45, "B": 0.50, "C": 0.05},
                    )
                },
            ),
            PredictionInput(
                "tr-3",
                dspy.Prediction(label="C"),
                PredictionStatus.VALID,
                signals={
                    "completeness": TargetSignal(
                        profile_id=PROFILE_ID,
                        probabilities={"A": 0.05, "B": 0.10, "C": 0.85},
                    )
                },
            ),
        )
        preds_fam2 = (
            PredictionInput("tr-1", dspy.Prediction(label="C"), PredictionStatus.VALID),
            PredictionInput("tr-2", dspy.Prediction(label="B"), PredictionStatus.VALID),
            PredictionInput("tr-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
        )
        rep1 = task.replay(preds_fam1, split="train", family_id="fam-1").execute()
        task = task.refresh()
        rep2 = task.replay(preds_fam2, split="train", family_id="fam-2").execute()
        task = task.refresh()
        assert rep1.prediction_source == "replay"
        assert rep1.runtime_statistics.task_requests == 0
        assert rep1.runtime_statistics.reflection_requests == 0

        plan = SampleSetPlan(
            split="train",
            policy=DiagnosticPolicy(
                version="diag-v1",
                min_sources=2,
                max_margin={("completeness", PROFILE_ID): 0.15},
            ),
            source_refs=(rep1.run_id, rep2.run_id),
            reference=(rep1.run_id, rep1.candidate_id),
        )

        search_seq = "AACA"
        eval_seq = "AAC" + "ABC"
        engine = SprintEngine(
            storage=storage,
            gateway=_make_gateway(search_seq + eval_seq, [PROPOSED_V1]),
            runtime=RuntimeConfig(num_threads=1, capture_search_predictions=True),
        )
        task = engine.tasks.get(task_id)
        opt = task.optimize(
            mode="run", reflection_profile=REFL_PROFILE_ID, sample_plan=plan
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
                mode="run", reflection_profile=REFL_PROFILE_ID, baseline_evaluation=None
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
                mode="run", reflection_profile=REFL_PROFILE_ID, baseline_evaluation=None
            ).execute(control=cancel_ctrl)
        except ExecutionCancelled as exc:
            assert exc.run_id == "run-cancel"
        else:
            raise AssertionError("Expected ExecutionCancelled after search phase")

        return {
            "pid": os.getpid(),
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
        low_margin = view.samples.query(ref=ss_ref, target="completeness", any_tags=("LOW_MARGIN",))
        assert [m.sample_id for m in low_margin.items] == ["tr-2"]
        assert {"LOW_MARGIN", "BOUNDARY"} <= set(low_margin.items[0].tags)

        suspected = view.samples.query(
            ref=ss_ref, target="completeness", any_tags=("SUSPECTED_LABEL",)
        )
        assert [m.sample_id for m in suspected.items] == ["tr-1"]

        union_items = _collect_pages(
            lambda c: view.samples.query(
                ref=ss_ref,
                target="completeness",
                any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"),
                cursor=c,
                limit=1,
            )
        )
        assert [m.sample_id for m in union_items] == ["tr-1", "tr-2"]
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
            ReviewDecision(
                sample_id="tr-2",
                target="completeness",
                outcome="CONFIRM",
                add_tags=("boundary-checked",),
                reason="Confirmed boundary B",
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
        tr2_v2 = next(ex for ex in ds_v2.train if ex["sample_id"] == "tr-2")
        assert "boundary-checked" in tr2_v2["metadata"]["tags_by_target"]["completeness"]
        assert (
            engine.tasks.get(task_id, revision=old_rev).definition.current_dataset_version == "v1"
        )

        opt2 = updated.optimize(
            program_id=selected_pid,
            mode="run",
            reflection_profile=REFL_PROFILE_ID,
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
    task_id = "persisted-book-review"

    out_a = _run_subprocess("a", db_path, task_id, tmp_path)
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
    engine.models.register(_task_profile())
    engine.models.register(_refl_profile())
    task = engine.tasks.create("book", _build_task(), model_profile=PROFILE_ID)
    plan = task.optimize(reflection_profile=REFL_PROFILE_ID)
    search = plan.execute(control=ExecutionControl(run_id="s:1"))
    assert search.validation_records is not None
    assert search.runtime_statistics.task_requests == 4
    offline = SprintEngine(storage=storage, runtime=runtime)
    view = offline.tasks.get("book")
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
        "book",
        program_id="prog-seed",
        expected_revision=1,
        reflection_profile=_refl_profile(),
        control=ExecutionControl(run_id="s:1"),
    )
    assert retry.validation_records == search.validation_records
    assert offline.tasks.get("book").revision == view.revision
    with pytest.raises(CommitConflictError):
        _wf_optimize(
            SprintEngine(storage=storage),
            "book",
            program_id="prog-seed",
            reflection_profile=_refl_profile(),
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
    assert view.optimize(sample_plan=diag_plan).ok is False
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
    engine.models.register(_task_profile())
    engine.models.register(_refl_profile())
    task = engine.tasks.create("book", _build_task(), model_profile=PROFILE_ID)
    plan = task.optimize(reflection_profile=REFL_PROFILE_ID)
    with pytest.raises(CommitUnconfirmed) as error:
        plan.execute(control=ExecutionControl(run_id="captured"))
    storage.offline = False
    reader = SprintEngine(storage=storage, runtime=runtime)
    assert reader.resolve_commit("book", error.value.commit_id) == reader.tasks.get("book").revision
    retry = plan.execute(control=ExecutionControl(run_id="captured"))
    assert set(retry.validation_records) == {"0", "1"}

    no_capture = SprintEngine(
        storage=storage,
        gateway=_make_gateway("BACB", [PROPOSED_V1]),
        runtime=RuntimeConfig(),
    )
    no_capture.tasks.get("book").optimize(
        reflection_profile=REFL_PROFILE_ID, baseline_evaluation=None
    ).execute(control=ExecutionControl(run_id="legacy"))
    refreshed = reader.tasks.get("book")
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
    engine.models.register(_task_profile())
    engine.models.register(_refl_profile())
    control = ExecutionControl(run_id="cancel-seal")
    task = engine.tasks.create("book", _build_task(), model_profile=PROFILE_ID)
    stage = validation.stage_validation

    def cancel(*args: Any) -> None:
        stage(*args)
        control.request_cancel()

    monkeypatch.setattr(validation, "stage_validation", cancel)
    with pytest.raises(ExecutionCancelled):
        task.optimize(reflection_profile=REFL_PROFILE_ID).execute(control=control)
    assert not Repository(storage, "book").root.get("validation_records")
    assert engine.tasks.get("book").runs.get("cancel-seal").partial.search is None


if __name__ == "__main__":
    _stage = sys.argv[1]
    _db = Path(sys.argv[2])
    _task_id = sys.argv[3]
    _handlers = {"a": _stage_a, "b": _stage_b, "c": _stage_c}
    print(json.dumps(_handlers[_stage](_db, _task_id)))
