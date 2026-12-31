"""Online, seed, and offline paths must agree on the same gateway completions."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from typing import Any

import dspy
import pytest
from dspy.utils import DummyLM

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
    ObserverConfig,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
)
from sprint.engine._evaluation import prediction_input_from_record
from sprint.engine._lm15_gateway import _transports
from sprint.engine._runtime import ExecutionContext
from sprint.engine.assets import SpecDefinition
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
        sample_id=f"id-{key}",
        text=f"input-{key}",
        metadata="PRIVATE_NOTE",
        gold_only="invalid" if key == "literal" else "1",
    ).with_inputs("text")


def _task() -> ClassificationTask:
    return ClassificationTask(
        program=ClassificationProgramBuilder.build(
            ClassificationProgramSpec(
                instructions="Classify text.",
                inputs=(InputSpec("text"),),
                target=_TARGET,
                enable_confidence_output=True,
            )
        ),
        targets=(_TARGET,),
        dataset=Dataset(
            train=[_row("train")],
            validation=[_row(k) for k in _ANSWERS],
            version="v1",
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
            endpoints={
                "mock": EndpointConfig(
                    protocol="openai-chat",
                    base_url="https://mock.example/v1",
                    api_key="fixture",
                    max_retries=1 if self.barrier is not None else 0,
                )
            },
            transport=self,
        )

    def stream(self, request: Any) -> Any:
        body = request.body.decode()
        self.requests.append(body)
        key = next(k for k in _ANSWERS if f"input-{k}" in body)
        if self.barrier is not None:
            # Only first sends participate; one worker retries independently.
            limited = key == "numeric" and "candidate-0" in body
            if not limited or self.requests.count(body) == 1:
                self.barrier.wait()
                if limited:
                    return _transports.TransportResponse(
                        status=429,
                        reason="Busy",
                        headers=[("content-type", "application/json"), ("retry-after", "0")],
                        http_version="HTTP/1.1",
                        chunks=iter((b'{"error":{"message":"busy"},"usage":{"prompt_tokens":3}}',)),
                        release=lambda _done: None,
                    )
        payload = (
            {"error": {"message": "unavailable"}}
            if self.fail
            else {
                "id": f"chatcmpl-{key}",
                "object": "chat.completion",
                "model": "response-alias",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": _ANSWERS[key]},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            }
        )
        return _transports.TransportResponse(
            status=503 if self.fail else 200,
            reason="Unavailable" if self.fail else "OK",
            headers=[("content-type", "application/json")],
            http_version="HTTP/1.1",
            chunks=iter((json.dumps(payload).encode(),)),
            release=lambda _done: None,
        )


def test_gateway_classification_matches_managed_fresh_reuse_and_offline_replay() -> None:
    transport = _Transport()
    task = _task()
    storage = MemoryTaskStorage()
    events = []
    engine = SprintEngine(
        storage=storage,
        gateway=transport.config(),
        runtime=RuntimeConfig(capture_search_predictions=True),
        observer=ObserverConfig(event_handler=events.append),
    )
    handle = engine.tasks.create(task)
    seed_program = handle.programs.create(handle.definition.seed_spec_id, _PROFILE)
    handle = handle.refresh()
    direct = DatasetEvaluator(
        task.targets,
        task.evaluation,
        gateway=transport.config(),
        model_profile=_PROFILE,
    ).evaluate(task.program, task.dataset.partition("validation"))
    managed = handle.evaluate(seed_program.program_id, split="validation").execute()
    assert direct.records == managed.records
    assert managed.records is not None
    assert [r.status for r in managed.records] == [
        PredictionStatus.INVALID_LABEL,
        PredictionStatus.MISSING_LABEL,
        PredictionStatus.FORMAT_ERROR,
        PredictionStatus.VALID,
    ]
    assert managed.total_count == 4 and managed.invalid_count == 3
    assert direct.mean_score == managed.mean_score == 0.25
    assert managed.records[-1].signals["kind"].profile_id == _PROFILE.profile_id
    assert managed.records[-1].signals["kind"].confidence == 0.8
    assert len(transport.requests) == 8

    snapshots = []

    def stop_on_seed(snapshot: Any) -> bool:
        snapshots.append(snapshot)
        return snapshot.candidate_count >= 1

    for baseline, expected_calls in ((None, 4), (managed.run_id, 0)):
        events.clear()
        snapshots.clear()
        plan = handle.refresh().optimize(
            seed_program.program_id,
            mode="search",
            reflection_profile=_PROFILE,
            baseline_evaluation=baseline,
            stop_condition=stop_on_seed,
        )
        assert plan.ok, plan.errors
        result = plan.execute()
        assert result.validation_records["0"] == managed.records
        assert result.runtime_statistics.task_requests == expected_calls
        assert result.runtime_statistics.reflection_requests == 0
        assert result.baseline.validation_score == managed.mean_score
        assert snapshots[0].metric_calls == expected_calls
        progress = [e.payload.search for e in events if e.kind == "PROGRESS" and e.payload.search]
        assert progress[0].metric_calls == 0
        first_seed = next(p for p in progress if p.candidate_count == 1)
        assert (first_seed.metric_calls, first_seed.max_metric_calls) == (expected_calls, 5)
        if baseline is None:
            assert {(a.candidate_id, a.sample_id) for a in result.runtime_statistics.attempts} == {
                ("0", row.sample_id) for row in task.dataset.validation
            }

    assert len(transport.requests) == 12
    for body in transport.requests:
        assert "PRIVATE_NOTE" not in body and "gold_only" not in body and "id-" not in body
        schema = json.loads(body)["response_format"]["json_schema"]["schema"]
        assert "default" not in schema["properties"]["confidence"]
    replay = DatasetEvaluator(task.targets, task.evaluation).evaluate_predictions(
        task.dataset.partition("validation"),
        predictions=tuple(
            prediction_input_from_record(r, task.targets) for r in reversed(managed.records)
        ),
        candidate_ref=(managed.run_id, managed.candidate_id),
    )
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


def test_unprofiled_lm_still_accepts_predictor_options() -> None:
    task = _task()
    task.program.update_config(temperature=0.2)
    lm = DummyLM([{"label": "1"} for _ in _ANSWERS])
    report = DatasetEvaluator(task.targets, task_lm=lm).evaluate(
        task.program, task.dataset.partition("validation")
    )
    assert report.total_count == len(_ANSWERS)
    assert report.invalid_count == 0


@pytest.mark.parametrize("path", ["direct", "managed", "search"])
@pytest.mark.parametrize(
    "options",
    [
        {"n": 2},
        {"cache": True},
        {"temperature": 0.1},
        {"seed": 42},
        {"max_tokens": 10},
        {"response_format": {"type": "json_object"}},
    ],
    ids=lambda options: next(iter(options)),
)
def test_profile_rejects_factory_call_overrides_before_dispatch(
    path: str, options: dict[str, Any]
) -> None:
    class FactoryProgram(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classify = dspy.Predict("text -> label")

        def forward(self, text: str) -> dspy.Prediction:
            return self.classify(text=text, config=options)

    transport = _Transport()
    task = replace(_task(), program=FactoryProgram())
    profile = replace(_PROFILE, temperature=0.6)
    assert task.program.classify.config == {}
    if path == "direct":
        evaluator = DatasetEvaluator(task.targets, gateway=transport.config(), model_profile=profile)

        def execute() -> Any:
            return evaluator.evaluate(task.program, task.dataset.partition("validation"))

    else:
        engine = SprintEngine(
            storage=MemoryTaskStorage(),
            gateway=transport.config(),
            factories={"classifier": FactoryProgram},
        )
        handle = engine.tasks.create(
            task,
            definition=SpecDefinition(
                "dynamic", "v1", {"kind": "v1"}, task.targets, factory_id="classifier"
            ),
        )
        seed_program = handle.programs.create(handle.definition.seed_spec_id, profile)
        handle = handle.refresh()
        plan = (
            handle.evaluate(seed_program.program_id, split="validation")
            if path == "managed"
            else handle.optimize(
                seed_program.program_id,
                mode="search",
                reflection_profile=profile,
                baseline_evaluation=None,
                stop_condition=lambda snapshot: snapshot.candidate_count >= 1,
            )
        )
        # Static predictor config is empty; only forward reveals the override.
        assert plan.ok, plan.errors
        execute = plan.execute

    with pytest.raises(ExecutionFailed, match="Predictor config cannot override ModelProfile") as failure:
        execute()
    stats = failure.value.partial.runtime_statistics
    assert stats.task_requests == stats.reflection_requests == 0
    assert stats.attempts == ()
    assert not transport.requests


@pytest.mark.parametrize("managed", [False, True])
def test_gateway_failure_aborts_classification(managed: bool) -> None:
    transport = _Transport(fail=True)
    task = _task()
    with pytest.raises(ExecutionFailed) as failure:
        if managed:
            engine = SprintEngine(storage=MemoryTaskStorage(), gateway=transport.config())
            handle = engine.tasks.create(task)
            seed_program = handle.programs.create(handle.definition.seed_spec_id, _PROFILE)
            handle = handle.refresh()
            handle.evaluate(seed_program.program_id, split="validation").execute()
        else:
            DatasetEvaluator(
                task.targets,
                gateway=transport.config(),
                model_profile=_PROFILE,
            ).evaluate(task.program, task.dataset.partition("validation"))
    assert failure.value.code == "MODEL"
    assert failure.value.candidate_id == "0"
    assert failure.value.sample_id == "id-numeric"
    assert failure.value.partial.completed_reports == ()
    assert len(transport.requests) == 1


def test_concurrent_candidate_reports_and_both_trace_sinks_match_worker_attempts() -> None:
    transport = _Transport(barrier=Barrier(4, timeout=10))
    gateway_trace: list[ModelCallExchange] = []
    context_trace: list[ModelCallExchange] = []
    context = ExecutionContext(
        gateway=ModelGateway(transport.config(), trace_sink=gateway_trace.append),
        task_profile=_PROFILE,
        trace_sink=context_trace.append,
    )
    evaluator = DatasetEvaluator((_TARGET,), runtime=RuntimeConfig(evaluation_num_threads=2))
    task = _task()
    dataset = task.dataset.partition("validation")

    def evaluate(candidate: str) -> Any:
        program = task.program.deepcopy()
        program.signature = program.signature.with_instructions(
            f"Classify for candidate-{candidate}."
        )
        return evaluator._evaluate(
            dataset,
            program=program,
            candidate_ref=("search", candidate),
            context=context,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(evaluate, ("0", "1")))
    context.finish()
    overall = context.statistics()
    assert overall.task_requests == 8
    assert len(overall.attempts) == len(transport.requests) == 9
    retry = [a for a in overall.attempts if a.candidate_id == "0" and a.sample_id == "id-numeric"]
    assert [a.http_status for a in retry] == [429, 200]
    assert retry[0].request_id == retry[1].request_id
    assert retry[0].attempt_id != retry[1].attempt_id
    assert [a.usage.input_tokens for a in retry] == [3, 5]
    assert retry[0].model == retry[1].model == _PROFILE.model
    assert retry[1].response_model == "response-alias"
    for report in reports:
        stats = report.runtime_statistics
        assert stats.task_requests == 4
        assert len(stats.attempts) == (5 if report.candidate_id == "0" else 4)
        assert stats.attempts == tuple(
            r for r in overall.attempts if r.candidate_id == report.candidate_id
        )
        assert {a.sample_id for a in stats.attempts} == {row.sample_id for row in dataset.examples}
    for trace in (gateway_trace, context_trace):
        assert len(trace) == 9
        for exchange in trace:
            attempt = next(a for a in overall.attempts if a.attempt_id == exchange.attempt_id)
            assert attempt.candidate_id == exchange.candidate_id
            assert attempt.sample_id == exchange.sample_id
            assert attempt.phase == exchange.phase == "EVALUATING"
            assert attempt.role == exchange.role == "task"
            assert attempt.model_profile_id == exchange.model_profile_id == _PROFILE.profile_id
            assert attempt.sample_id.replace("id-", "input-") in exchange.request_body
            assert f"candidate-{attempt.candidate_id}" in exchange.request_body
