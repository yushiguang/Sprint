"""Independent end-to-end acceptance workflow tests.

Exercises the public ``classification_engine`` entrypoints with scripted
``DummyLM`` spy backends, real ``dspy.Predict("review, synopsis -> label")``,
``dspy.JSONAdapter()``, and real ``dspy.GEPA``:
- ``engine.search(task)``: 4 task requests, 1 reflection request, 2 candidates,
  lineage, and strict no-leakage of test/private markers.
- ``evaluator.evaluate(...)``: 3 task requests, 0 reflection requests, new
  ``run_id`` with preserved provenance, accuracy 1.0, 3 unique records.
- ``evaluator.evaluate_predictions(...)``: 0 task requests, 0 reflection
  requests, accuracy 2/3, ``prediction_source == "replay"``.
- ``engine.run(task)``: 10 task requests, 1 reflection request, 2 reports,
  6 prediction records, baseline evaluated once, 1 baseline comparison
  (2 both_correct, 1 fixed, 0 regressed, 0 both_wrong), and request-level
  positive & no-leakage assertions even when DSPy history is disabled.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import dspy
from dspy.clients.engines.dummy_engine import AsyncDummyEngine, DummyEngine
from dspy.lm15 import Request
from dspy.utils import DummyLM

from classification_engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DatasetEvaluator,
    EvaluationPolicy,
    GEPAConfig,
    OptimizationEngine,
    PredictionInput,
    PredictionStatus,
    RuntimeConfig,
)

PROPOSED_INSTRUCTION = "先判断原文是否自足。"
PRIVATE_MARKER = "PRIVATE_NOTE"


class _SpyDummyEngine(DummyEngine):
    """Wraps DummyEngine.complete so every Request is captured even with disable_history=True."""

    def __init__(self, owner: DummyLM, calls: list[tuple[str, Request]], role: str):
        super().__init__(owner)
        self._calls = calls
        self._role = role

    def complete(self, request: Request):
        self._calls.append((self._role, request))
        return super().complete(request)


class SpyDummyLM(DummyLM):
    """Real DummyLM that records every backend Request across copy() and disabled history."""

    def __init__(
        self,
        answers: list[dict[str, Any]],
        *,
        calls: list[tuple[str, Request]],
        role: str,
    ):
        super().__init__(answers)
        self._calls = calls
        self._role = role
        self._engine_spec = _SpyDummyEngine(self, calls, role)
        self._async_engine_spec = AsyncDummyEngine(self._engine_spec)

    def copy(self, **kwargs: Any) -> SpyDummyLM:
        copied = super().copy(**kwargs)
        copied._calls = self._calls
        copied._role = self._role
        copied._engine_spec = _SpyDummyEngine(copied, self._calls, self._role)
        copied._async_engine_spec = AsyncDummyEngine(copied._engine_spec)
        return copied


class _ForbiddenEngine(DummyEngine):
    def complete(self, request: Request):
        raise AssertionError("LM backend must not be invoked during offline replay")


class FailIfCalledLM(DummyLM):
    """Sentinel LM that fails immediately if any inference request is attempted."""

    def __init__(self) -> None:
        super().__init__([])
        self._engine_spec = _ForbiddenEngine(self)
        self._async_engine_spec = AsyncDummyEngine(self._engine_spec)

    def copy(self, **kwargs: Any) -> FailIfCalledLM:
        copied = super().copy(**kwargs)
        copied._engine_spec = _ForbiddenEngine(copied)
        copied._async_engine_spec = AsyncDummyEngine(copied._engine_spec)
        return copied


def _request_text(request: Request) -> str:
    parts: list[str] = []
    if request.system is not None:
        parts.append(str(request.system))
    for message in request.messages:
        parts.append(str(message))
    return "\n".join(parts)


def _row(sample_id: str, review: str, label: str, synopsis: str = "") -> dspy.Example:
    return dspy.Example(
        sample_id=sample_id,
        review=review,
        synopsis=synopsis,
        label=label,
        metadata={"note": PRIVATE_MARKER},
    ).with_inputs("review", "synopsis")


def _build_acceptance_task(*, include_test: bool = True) -> ClassificationTask:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    train = [_row("train-1", "还是前一本好。", "C")]
    validation = [_row("val-1", "《山路》的插图好。", "A")]
    test = (
        [
            _row("test-1", "TEST_1 《霜林》情节紧凑。", "A"),
            _row("test-2", "TEST_2 这本值得读。", "B", "只介绍《渡口》。"),
            _row("test-3", "TEST_3 那本更好。", "C"),
        ]
        if include_test
        else None
    )
    dataset = Dataset(
        train=train,
        validation=validation,
        test=test,
        version="acceptance-v1",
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


def _candidate_instruction(program: dspy.Module) -> str:
    predictors = list(program.named_predictors())
    assert len(predictors) == 1
    return predictors[0][1].signature.instructions


def test_search_workflow_requests_lineage_and_no_leakage() -> None:
    calls: list[tuple[str, Request]] = []
    task_lm = SpyDummyLM([{"label": p} for p in "AACA"], calls=calls, role="task")
    reflection_lm = SpyDummyLM(
        [{"new_instruction": PROPOSED_INSTRUCTION}],
        calls=calls,
        role="reflection",
    )
    task = _build_acceptance_task(include_test=True)
    engine = OptimizationEngine(
        task_lm=task_lm,
        reflection_lm=reflection_lm,
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1),
    )

    search = engine.search(task)

    assert len(search.candidates) == 2
    assert search.baseline is search.candidates[0]
    assert search.baseline_id == search.candidates[0].candidate_id
    candidate_0, candidate_1 = search.candidates
    assert candidate_1.parent_ids == (search.baseline_id,)
    assert candidate_0.program is not None and candidate_1.program is not None

    instr_0 = _candidate_instruction(candidate_0.program)
    instr_1 = _candidate_instruction(candidate_1.program)
    assert instr_0 != instr_1
    assert PROPOSED_INSTRUCTION in instr_1

    task_calls = [req for role, req in calls if role == "task"]
    reflection_calls = [req for role, req in calls if role == "reflection"]
    assert len(task_calls) == 4
    assert len(reflection_calls) == 1
    assert search.runtime_statistics.task_requests == 4
    assert search.runtime_statistics.reflection_requests == 1

    all_texts = [_request_text(req) for _, req in calls]
    assert all(PRIVATE_MARKER not in text for text in all_texts)
    assert all("TEST_" not in text for text in all_texts)
    assert any("《山路》的插图好。" in _request_text(req) for req in task_calls)
    assert any("还是前一本好。" in _request_text(req) for req in task_calls)
    assert PROPOSED_INSTRUCTION in _request_text(task_calls[-1])


def test_evaluate_candidate_standalone_workflow() -> None:
    search_calls: list[tuple[str, Request]] = []
    search_task_lm = SpyDummyLM([{"label": p} for p in "AACA"], calls=search_calls, role="task")
    search_reflection_lm = SpyDummyLM(
        [{"new_instruction": PROPOSED_INSTRUCTION}],
        calls=search_calls,
        role="reflection",
    )
    task = _build_acceptance_task(include_test=True)
    engine = OptimizationEngine(
        task_lm=search_task_lm,
        reflection_lm=search_reflection_lm,
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1),
    )
    search = engine.search(task)
    candidate_1 = search.candidates[1]
    assert candidate_1.program is not None
    instr_1 = _candidate_instruction(candidate_1.program)

    eval_calls: list[tuple[str, Request]] = []
    eval_lm = SpyDummyLM([{"label": p} for p in "ABC"], calls=eval_calls, role="task")
    evaluator = DatasetEvaluator(
        targets=task.targets,
        evaluation=task.evaluation,
        task_lm=eval_lm,
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1),
    )
    testset = task.dataset.partition("test")
    report = evaluator.evaluate(
        program=candidate_1.program,
        dataset=testset,
        candidate_ref=(search.run_id, candidate_1.candidate_id),
    )

    assert report.run_id != search.run_id
    assert report.search_run_id == search.run_id
    assert report.candidate_id == candidate_1.candidate_id
    assert report.prediction_source == "program"
    assert report.split == "test"
    assert report.total_count == 3
    assert report.valid_count == 3
    assert report.invalid_count == 0
    assert math.isclose(report.exact_match_accuracy, 1.0)
    assert math.isclose(report.mean_score, 1.0)
    assert report.records is not None
    assert [record.sample_id for record in report.records] == ["test-1", "test-2", "test-3"]
    assert len({record.sample_id for record in report.records}) == 3

    assert [role for role, _ in eval_calls] == ["task", "task", "task"]
    assert report.runtime_statistics.task_requests == 3
    assert report.runtime_statistics.reflection_requests == 0

    for idx, (_, req) in enumerate(eval_calls):
        text = _request_text(req)
        assert f"TEST_{idx + 1}" in text
        assert instr_1 in text
        assert PRIVATE_MARKER not in text


def test_replay_baseline_predictions_workflow() -> None:
    task = _build_acceptance_task(include_test=True)
    testset = task.dataset.partition("test")
    evaluator = DatasetEvaluator(
        targets=task.targets,
        evaluation=task.evaluation,
        task_lm=FailIfCalledLM(),
        runtime=RuntimeConfig(num_threads=1),
    )
    baseline_outputs = (
        PredictionInput("test-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("test-2", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("test-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )

    report = evaluator.evaluate_predictions(dataset=testset, predictions=baseline_outputs)

    assert report.prediction_source == "replay"
    assert report.split == "test"
    assert report.total_count == 3
    assert report.valid_count == 3
    assert report.invalid_count == 0
    assert math.isclose(report.exact_match_accuracy, 2 / 3)
    assert math.isclose(report.mean_score, 2 / 3)
    assert report.runtime_statistics.task_requests == 0
    assert report.runtime_statistics.reflection_requests == 0

    tm = report.targets["completeness"]
    assert math.isclose(tm.label_metrics["A"].precision, 0.5)
    assert math.isclose(tm.label_metrics["A"].recall, 1.0)
    assert tm.label_metrics["B"].precision is None
    assert tm.label_metrics["B"].recall == 0.0
    assert math.isclose(tm.label_metrics["C"].precision, 1.0)
    assert math.isclose(tm.label_metrics["C"].recall, 1.0)
    assert report.records is not None
    assert [record.sample_id for record in report.records] == ["test-1", "test-2", "test-3"]


def test_run_end_to_end_workflow_requests_reports_comparison_and_no_leakage() -> None:
    calls: list[tuple[str, Request]] = []
    task_lm = SpyDummyLM(
        [{"label": p} for p in "AACA" + "AAC" + "ABC"],
        calls=calls,
        role="task",
    )
    reflection_lm = SpyDummyLM(
        [{"new_instruction": PROPOSED_INSTRUCTION}],
        calls=calls,
        role="reflection",
    )
    task = _build_acceptance_task(include_test=True)
    engine = OptimizationEngine(
        task_lm=task_lm,
        reflection_lm=reflection_lm,
        task_adapter=dspy.JSONAdapter(),
        runtime=RuntimeConfig(num_threads=1),
    )

    result = engine.run(task)

    assert len(result.search.candidates) == 2
    assert result.search.baseline is result.search.candidates[0]
    baseline_id = result.search.baseline_id
    candidate_1_id = result.search.candidates[1].candidate_id
    assert result.search.candidates[1].parent_ids == (baseline_id,)

    task_calls = [req for role, req in calls if role == "task"]
    reflection_calls = [req for role, req in calls if role == "reflection"]
    assert len(task_calls) == 10
    assert len(reflection_calls) == 1
    assert result.search.runtime_statistics.task_requests == 4
    assert result.search.runtime_statistics.reflection_requests == 1
    assert result.runtime_statistics.task_requests == 10
    assert result.runtime_statistics.reflection_requests == 1

    reports = result.evaluation.reports
    assert set(reports.keys()) == {baseline_id, candidate_1_id}
    baseline_report = reports[baseline_id]
    candidate_1_report = reports[candidate_1_id]

    assert baseline_report.prediction_source == "program"
    assert candidate_1_report.prediction_source == "program"
    assert baseline_report.runtime_statistics.task_requests == 3
    assert baseline_report.runtime_statistics.reflection_requests == 0
    assert candidate_1_report.runtime_statistics.task_requests == 3
    assert candidate_1_report.runtime_statistics.reflection_requests == 0

    assert math.isclose(baseline_report.exact_match_accuracy, 2 / 3)
    assert math.isclose(baseline_report.targets["completeness"].label_metrics["A"].precision, 0.5)
    assert math.isclose(candidate_1_report.exact_match_accuracy, 1.0)
    assert math.isclose(candidate_1_report.targets["completeness"].label_metrics["A"].precision, 1.0)

    assert baseline_report.records is not None and candidate_1_report.records is not None
    assert len(baseline_report.records) + len(candidate_1_report.records) == 6
    assert [r.sample_id for r in baseline_report.records] == ["test-1", "test-2", "test-3"]
    assert [r.sample_id for r in candidate_1_report.records] == ["test-1", "test-2", "test-3"]

    comparisons = result.evaluation.comparisons
    assert len(comparisons) == 1
    comparison = comparisons[candidate_1_id]
    assert comparison.both_correct == 2
    assert comparison.fixed == 1
    assert comparison.regressed == 0
    assert comparison.both_wrong == 0
    assert math.isclose(comparison.mean_score_delta, 1 / 3)

    instr_0 = _candidate_instruction(result.search.candidates[0].program)
    instr_1 = _candidate_instruction(result.search.candidates[1].program)
    assert instr_0 != instr_1
    assert PROPOSED_INSTRUCTION in instr_1

    assert all(PRIVATE_MARKER not in _request_text(req) for _, req in calls)
    for search_req in task_calls[:4] + reflection_calls:
        assert "TEST_" not in _request_text(search_req)

    eval_instructions = (instr_0, instr_1)
    for index, eval_req in enumerate(task_calls[4:10]):
        text = _request_text(eval_req)
        assert f"TEST_{index % 3 + 1}" in text
        assert eval_instructions[index // 3] in text


def test_concurrent_dspy_context_isolation_probe() -> None:
    gate = Barrier(2, timeout=5)
    parent_lm = dspy.settings.lm

    class _ProbeFailure(Exception):
        pass

    def _worker(run_id: str, answer: str, fail: bool) -> tuple[str, str, str]:
        previous = dspy.settings.lm
        lm = DummyLM([{"label": answer}])
        program = dspy.Predict("review -> label")
        try:
            with dspy.context(lm=lm, adapter=dspy.JSONAdapter(), disable_history=True):
                gate.wait()
                label = program(review="《山路》很好读。").label
                gate.wait()
                assert dspy.settings.lm is lm
                if fail:
                    raise _ProbeFailure()
        except _ProbeFailure:
            outcome = "interrupted"
        else:
            outcome = "returned"
        assert dspy.settings.lm is previous
        return run_id, label, outcome

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_worker, "r1", "A", False)
        second = pool.submit(_worker, "r2", "B", True)
        assert first.result(timeout=15) == ("r1", "A", "returned")
        assert second.result(timeout=15) == ("r2", "B", "interrupted")

    assert dspy.settings.lm is parent_lm
