"""Online, seed, and offline paths must agree on the same gateway completions."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import dspy
import pytest
from dspy._vendor.lm15.transports import TransportResponse

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DatasetEvaluator,
    EndpointConfig,
    EvaluationPolicy,
    ExecutionFailed,
    GatewayConfig,
    GEPAConfig,
    ModelProfile,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
)
from sprint.engine._evaluation import prediction_input_from_record
from sprint.engine._runtime import ExecutionContext
from sprint.engine.gateway import ModelCallExchange, ModelGateway
from sprint.engine.metrics import Precision
from sprint.engine.program import ClassificationProgramBuilder, ClassificationProgramSpec, InputSpec
from sprint.engine.storage import MemoryTaskStorage

_TARGET = ClassificationTarget("kind", ("1", "invalid"), gold_field="gold_only")
_PROFILE = ModelProfile("classifier", "mock", "gpt-4o-mini")
_ANSWERS = {
    "numeric": '{"label":1,"confidence":0.25}',
    "missing": "{}",
    "broken": '{"label":"1"',
    "literal": '{"label":"invalid","confidence":0.8}',
}


def _row(key: str) -> dspy.Example:
    return dspy.Example(
        sample_id=f"id-{key}", text=f"input-{key}", metadata="PRIVATE_NOTE",
        gold_only="invalid" if key == "literal" else "1",
    ).with_inputs("text")


def _task() -> ClassificationTask:
    return ClassificationTask(
        program=ClassificationProgramBuilder.build(ClassificationProgramSpec(
            instructions="Classify text.", inputs=(InputSpec("text"),), target=_TARGET,
            enable_confidence_output=True,
        )),
        targets=(_TARGET,),
        dataset=Dataset(
            train=[_row("train")], validation=[_row(k) for k in _ANSWERS], version="v1",
        ),
        evaluation=EvaluationPolicy(objectives=(Precision(_TARGET, "invalid"),)),
        optimizer=GEPAConfig(max_metric_calls=5, reflection_minibatch_size=1, use_merge=False),
    )


class _Transport:
    def __init__(self, *, barrier: Barrier | None = None, fail: bool = False) -> None:
        self.barrier = barrier
        self.fail = fail
        self.requests: list[str] = []

    def config(self) -> GatewayConfig:
        return GatewayConfig(
            endpoints={"mock": EndpointConfig(
                protocol="openai-chat", base_url="https://mock.example/v1",
                api_key="fixture", max_retries=0,
            )},
            transport=self,
        )

    def stream(self, request: Any) -> TransportResponse:
        body = request.body.decode()
        self.requests.append(body)
        if self.barrier is not None:
            self.barrier.wait()
        key = next(k for k in _ANSWERS if f"input-{k}" in body)
        content = _ANSWERS[key] if self.barrier is None else _ANSWERS["literal"]
        payload = {"error": {"message": "unavailable"}} if self.fail else {
            "id": f"chatcmpl-{key}",
            "object": "chat.completion",
            "model": _PROFILE.model,
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }],
        }
        return TransportResponse(
            status=503 if self.fail else 200, reason="Unavailable" if self.fail else "OK",
            headers=[("content-type", "application/json")], http_version="HTTP/1.1",
            chunks=iter((json.dumps(payload).encode(),)), release=lambda _done: None,
        )


def test_gateway_classification_matches_managed_fresh_reuse_and_offline_replay() -> None:
    transport = _Transport()
    task = _task()
    storage = MemoryTaskStorage()
    engine = SprintEngine(
        storage=storage, gateway=transport.config(),
        runtime=RuntimeConfig(capture_search_predictions=True),
    )
    handle = engine.tasks.create("parity", task, model_profile=_PROFILE)
    direct = DatasetEvaluator(
        task.targets, task.evaluation, gateway=transport.config(), model_profile=_PROFILE,
    ).evaluate(task.program, task.dataset.partition("validation"))
    managed = handle.evaluate("prog-seed", split="validation").execute()
    assert direct.records == managed.records
    assert managed.records is not None
    assert [r.status for r in managed.records] == [
        PredictionStatus.INVALID_LABEL, PredictionStatus.MISSING_LABEL,
        PredictionStatus.FORMAT_ERROR, PredictionStatus.VALID,
    ]
    assert managed.total_count == 4 and managed.invalid_count == 3
    assert direct.mean_score == managed.mean_score == 0.25
    assert managed.records[-1].signals["kind"].profile_id == _PROFILE.profile_id
    assert managed.records[-1].signals["kind"].confidence == 0.8
    assert len(transport.requests) == 8

    for baseline, expected_calls in ((None, 4), (managed.run_id, 0)):
        plan = handle.refresh().optimize(
            mode="search", reflection_profile=_PROFILE, baseline_evaluation=baseline,
            stop_condition=lambda snapshot: snapshot.candidate_count >= 1,
        )
        assert plan.ok, plan.errors
        result = plan.execute()
        assert result.validation_records["0"] == managed.records
        assert result.runtime_statistics.task_requests == expected_calls
        assert result.runtime_statistics.reflection_requests == 0
        assert result.baseline.validation_score == managed.mean_score

    assert len(transport.requests) == 12
    for body in transport.requests:
        assert "PRIVATE_NOTE" not in body and "gold_only" not in body and "id-" not in body
        schema = json.loads(body)["response_format"]["json_schema"]["schema"]
        assert "default" not in schema["properties"]["confidence"]
    offline = SprintEngine(storage=storage).tasks.get("parity")
    replay = offline.replay(
        tuple(prediction_input_from_record(r, task.targets) for r in reversed(managed.records)),
        split="validation", model_profile=_PROFILE,
    ).execute()
    assert replay.records == managed.records
    assert replay.records_digest == managed.records_digest
    assert replay.runtime_statistics.task_requests == 0


def test_online_profile_rejects_predictor_overrides_before_dispatch() -> None:
    transport = _Transport()
    task = _task()
    task.program.update_config(temperature=0.7)
    evaluator = DatasetEvaluator(task.targets, gateway=transport.config(), model_profile=_PROFILE)
    with pytest.raises(ValueError):
        evaluator.evaluate(task.program, task.dataset.partition("validation"))
    assert not transport.requests


@pytest.mark.parametrize("managed", [False, True])
def test_gateway_failure_aborts_classification(managed: bool) -> None:
    transport = _Transport(fail=True)
    task = _task()
    with pytest.raises(ExecutionFailed) as failure:
        if managed:
            engine = SprintEngine(storage=MemoryTaskStorage(), gateway=transport.config())
            handle = engine.tasks.create("failed", task, model_profile=_PROFILE)
            handle.evaluate("prog-seed", split="validation").execute()
        else:
            DatasetEvaluator(
                task.targets, gateway=transport.config(), model_profile=_PROFILE,
            ).evaluate(task.program, task.dataset.partition("validation"))
    assert failure.value.code == "MODEL"
    assert failure.value.partial.completed_reports == ()
    assert len(transport.requests) == 1


def test_concurrent_candidate_reports_and_both_trace_sinks_match_worker_attempts() -> None:
    transport = _Transport(barrier=Barrier(4, timeout=10))
    gateway_trace: list[ModelCallExchange] = []
    context_trace: list[ModelCallExchange] = []
    context = ExecutionContext(
        gateway=ModelGateway(transport.config(), trace_sink=gateway_trace.append),
        task_profile=_PROFILE, trace_sink=context_trace.append,
    )
    evaluator = DatasetEvaluator((_TARGET,), runtime=RuntimeConfig(evaluation_num_threads=2))
    task = _task()
    dataset = task.dataset.partition("validation")

    def evaluate(candidate: str) -> Any:
        return evaluator._evaluate(
            dataset, program=task.program.deepcopy(),
            candidate_ref=("search", candidate), context=context,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(evaluate, ("0", "1")))
    context.finish()
    overall = context.statistics()
    assert overall.task_requests == len(overall.attempts) == 8
    for report in reports:
        stats = report.runtime_statistics
        assert stats.task_requests == len(stats.attempts) == 4
        assert stats.attempts == tuple(
            r for r in overall.attempts if r.candidate_id == report.candidate_id
        )
        assert {a.sample_id for a in stats.attempts} == {row.sample_id for row in dataset.examples}
    for trace in (gateway_trace, context_trace):
        assert len(trace) == 8
        for exchange in trace:
            attempt = next(a for a in overall.attempts if a.attempt_id == exchange.attempt_id)
            assert attempt.candidate_id == exchange.candidate_id
            assert attempt.sample_id == exchange.sample_id
            assert attempt.phase == exchange.phase == "EVALUATING"
            assert attempt.role == exchange.role == "task"
            assert attempt.model_profile_id == exchange.model_profile_id == _PROFILE.profile_id
            assert attempt.sample_id.replace("id-", "input-") in str(exchange.request_body)
