"""Independent end-to-end acceptance workflow tests for SprintEngine v0.2.

Exercises the public ``sprint.engine`` entrypoints with built-in ``ModelGateway``
over deterministic in-memory ``MockTransport`` (zero network I/O), real
``dspy.Predict("review, synopsis -> label")``, ``dspy.JSONAdapter()``, and real
``dspy.GEPA``:
- ``task.optimize(mode="search")``: 4 task requests, 1 reflection request, 2 candidates,
  lineage, and strict no-leakage of test/private markers.
- ``task.evaluate(candidate_program_id, split="test")``: 3 task requests, 0 reflection
  requests, new ``run_id`` with preserved provenance, accuracy 1.0, 3 unique records.
- ``task.replay(..., split="test")``: 0 task requests, 0 reflection requests, accuracy
  2/3, ``prediction_source == "replay"``.
- ``task.optimize(mode="run")``: 10 task requests, 1 reflection request, 2 reports,
  6 prediction records, baseline evaluated once, 1 baseline comparison
  (2 both_correct, 1 fixed, 0 regressed, 0 both_wrong), and request-level
  positive & no-leakage assertions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from typing import Any

import dspy
from dspy._vendor.lm15.transports import TransportResponse
from dspy.utils import DummyLM

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    EndpointConfig,
    EvaluationPolicy,
    GatewayConfig,
    GEPAConfig,
    ModelProfile,
    PredictionInput,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
)
from sprint.engine.storage import MemoryTaskStorage

PROPOSED_INSTRUCTION = "先判断原文是否自足。"
PRIVATE_MARKER = "PRIVATE_NOTE"


class _MockTransport:
    """Thread-safe deterministic SyncTransport recording every outbound wire request."""

    def __init__(self, responder: Callable[[Any], dict[str, Any]]) -> None:
        self._responder = responder
        self._lock = Lock()
        self.calls: list[tuple[str, str]] = []

    def stream(self, request: Any) -> TransportResponse:
        role = "reflection" if "/reflection/" in request.url else "task"
        body_text = request.body.decode("utf-8")
        with self._lock:
            self.calls.append((role, body_text))
            payload = self._responder(request)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("content-type", "application/json"), ("x-request-id", "acc-req")],
            http_version="HTTP/1.1",
            chunks=iter((raw,)),
            release=lambda _done: None,
        )


def _chat_payload(content: dict[str, Any], model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-acc",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    }


def _make_gateway(
    task_answers: list[dict[str, Any]],
    reflection_answers: list[dict[str, Any]],
) -> tuple[GatewayConfig, _MockTransport]:
    t_iter = iter(task_answers)
    r_iter = iter(reflection_answers)

    def _respond(request: Any) -> dict[str, Any]:
        if "/reflection/" in request.url:
            return _chat_payload(next(r_iter), "refl-model")
        return _chat_payload(next(t_iter), "task-model")

    transport = _MockTransport(_respond)
    cfg = GatewayConfig(
        endpoints={
            "task-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://task-gateway.example/v1",
                api_key="ephemeral-key",
            ),
            "refl-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://reflection-gateway.example/reflection/v1",
                api_key="ephemeral-key",
            ),
        },
        transport=transport,
    )
    return cfg, transport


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


def _request_text(body_json: str) -> str:
    return body_json


def _create_engine_and_task(
    task_answers: list[dict[str, Any]],
    reflection_answers: list[dict[str, Any]],
    *,
    include_test: bool = True,
) -> tuple[SprintEngine, Any, _MockTransport]:
    storage = MemoryTaskStorage()
    gw_cfg, transport = _make_gateway(task_answers, reflection_answers)
    engine = SprintEngine(
        storage=storage,
        gateway=gw_cfg,
        runtime=RuntimeConfig(num_threads=1),
    )
    task_profile = ModelProfile(profile_id="task-p1", endpoint_id="task-ep", model="task-model")
    refl_profile = ModelProfile(profile_id="refl-p1", endpoint_id="refl-ep", model="refl-model")
    engine.models.register(task_profile)
    engine.models.register(refl_profile)
    handle = engine.tasks.create(
        "acceptance",
        _build_acceptance_task(include_test=include_test),
        model_profile="task-p1",
    )
    return engine, handle, transport


def test_search_workflow_requests_lineage_and_no_leakage() -> None:
    _, task, transport = _create_engine_and_task(
        [{"label": p} for p in "AACA"],
        [{"new_instruction": PROPOSED_INSTRUCTION}],
    )

    plan = task.optimize(mode="search", reflection_profile="refl-p1")
    assert plan.ok is True
    assert len(transport.calls) == 0  # zero LM calls during planning
    search = plan.execute()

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

    task_calls = [body for role, body in transport.calls if role == "task"]
    reflection_calls = [body for role, body in transport.calls if role == "reflection"]
    assert len(task_calls) == 4
    assert len(reflection_calls) == 1
    assert search.runtime_statistics.task_requests == 4
    assert search.runtime_statistics.reflection_requests == 1

    all_texts = [_request_text(body) for _, body in transport.calls]
    assert all(PRIVATE_MARKER not in text for text in all_texts)
    assert all("TEST_" not in text for text in all_texts)
    assert any("《山路》的插图好。" in _request_text(body) for body in task_calls)
    assert any("还是前一本好。" in _request_text(body) for body in task_calls)
    assert PROPOSED_INSTRUCTION in _request_text(task_calls[-1])


def test_evaluate_candidate_standalone_workflow() -> None:
    _, task, transport = _create_engine_and_task(
        [{"label": p} for p in "AACA" + "ABC"],
        [{"new_instruction": PROPOSED_INSTRUCTION}],
    )

    search = task.optimize(mode="search", reflection_profile="refl-p1").execute()
    candidate_1 = search.candidates[1]
    assert candidate_1.program is not None and candidate_1.program_id is not None
    instr_1 = _candidate_instruction(candidate_1.program)

    before = len(transport.calls)
    task = task.refresh()
    report = task.evaluate(candidate_1.program_id, split="test").execute()
    eval_calls = transport.calls[before:]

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

    for idx, (_, body) in enumerate(eval_calls):
        text = _request_text(body)
        assert f"TEST_{idx + 1}" in text
        assert instr_1 in text
        assert PRIVATE_MARKER not in text


def test_replay_baseline_predictions_workflow() -> None:
    storage = MemoryTaskStorage()
    engine = SprintEngine(storage=storage, runtime=RuntimeConfig(num_threads=1))
    profile = ModelProfile(profile_id="task-p1", endpoint_id="task-ep", model="task-model")
    task = engine.tasks.create("replay-acc", _build_acceptance_task(), model_profile=profile)

    baseline_outputs = (
        PredictionInput("test-1", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("test-2", dspy.Prediction(label="A"), PredictionStatus.VALID),
        PredictionInput("test-3", dspy.Prediction(label="C"), PredictionStatus.VALID),
    )

    plan = task.replay(baseline_outputs, split="test")
    assert plan.ok is True
    assert plan.estimated_task_calls == 0
    report = plan.execute()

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
    _, task, transport = _create_engine_and_task(
        [{"label": p} for p in "AACA" + "AAC" + "ABC"],
        [{"new_instruction": PROPOSED_INSTRUCTION}],
    )

    result = task.optimize(mode="run", reflection_profile="refl-p1").execute()

    assert len(result.search.candidates) == 2
    assert result.search.baseline is result.search.candidates[0]
    baseline_id = result.search.baseline_id
    candidate_1_id = result.search.candidates[1].candidate_id
    assert result.search.candidates[1].parent_ids == (baseline_id,)

    task_calls = [body for role, body in transport.calls if role == "task"]
    reflection_calls = [body for role, body in transport.calls if role == "reflection"]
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

    assert all(PRIVATE_MARKER not in _request_text(body) for _, body in transport.calls)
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
