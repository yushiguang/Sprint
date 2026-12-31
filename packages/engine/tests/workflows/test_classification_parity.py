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
    EvaluationPolicy,
    ExecutionFailed,
    GEPAConfig,
    InferenceSpec,
    ModelCapabilities,
    ModelGatewayError,
    ModelRequest,
    ModelResponse,
    ObserverConfig,
    PredictionStatus,
    RuntimeConfig,
    SprintEngine,
    TokenUsage,
)
from sprint.engine._evaluation import prediction_input_from_record
from sprint.engine._runtime import ExecutionContext
from sprint.engine.assets import SpecDefinition
from sprint.engine.metrics import Precision
from sprint.engine.program import ClassificationProgramBuilder, ClassificationProgramSpec, InputSpec
from sprint.engine.storage import MemoryTaskStorage

_TARGET = ClassificationTarget("kind", ("1", "invalid"), gold_field="gold_only")
_MODEL_ID = "gpt-4o-mini"
_INFERENCE = InferenceSpec()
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


class _StubGateway:
    def __init__(self, *, barrier: Barrier | None = None, fail: bool = False) -> None:
        self.barrier = barrier
        self.fail = fail
        self.requests: list[ModelRequest] = []

    def describe(self, model_id: str) -> ModelCapabilities:
        return ModelCapabilities(model_id=model_id, supports_response_schema=True, revision="r1")

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        body = json.dumps(
            [{"role": m.role, "content": str(m.content)} for m in request.messages],
            ensure_ascii=False,
        )
        key = next(k for k in _ANSWERS if f"input-{k}" in body)
        retried = False
        if self.barrier is not None:
            limited = key == "numeric" and "candidate-0" in body
            self.barrier.wait()
            retried = limited
        if self.fail:
            raise ModelGatewayError(
                "unavailable",
                error_code="HTTP_503",
                http_status=503,
            )
        return ModelResponse(
            text=_ANSWERS[key],
            usage=TokenUsage(input_tokens=8 if retried else 5, output_tokens=2),
            provider_request_id=f"chatcmpl-{key}",
            response_model="response-alias",
            http_status=200,
            attempt_count=2 if retried else 1,
        )


def test_gateway_classification_matches_managed_fresh_reuse_and_offline_replay() -> None:
    gateway = _StubGateway()
    task = _task()
    storage = MemoryTaskStorage()
    events = []
    engine = SprintEngine(
        storage=storage,
        gateway=gateway,
        runtime=RuntimeConfig(capture_search_predictions=True),
        observer=ObserverConfig(event_handler=events.append),
    )
    handle = engine.tasks.create(task)
    seed_program = handle.programs.create(
        handle.definition.seed_spec_id, _MODEL_ID, inference=_INFERENCE
    )
    handle = handle.refresh()
    direct = DatasetEvaluator(
        task.targets,
        task.evaluation,
        gateway=gateway,
        model_id=_MODEL_ID,
        inference=_INFERENCE,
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
    assert managed.records[-1].signals["kind"].profile_id == _MODEL_ID
    assert managed.records[-1].signals["kind"].confidence == 0.8
    assert len(gateway.requests) == 8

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
            reflection_model_id=_MODEL_ID,
            reflection_inference=_INFERENCE,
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

    assert len(gateway.requests) == 12
    for req in gateway.requests:
        text = str(req.messages)
        assert "PRIVATE_NOTE" not in text and "gold_only" not in text and "id-" not in text
        assert req.response_format == "json"
        assert req.response_schema is not None
        assert "default" not in req.response_schema["schema"]["properties"]["confidence"]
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
    gateway = _StubGateway()
    task = _task()
    task.program.update_config(temperature=0.7)
    evaluator = DatasetEvaluator(
        task.targets, gateway=gateway, model_id=_MODEL_ID, inference=_INFERENCE
    )
    with pytest.raises(ValueError):
        evaluator.evaluate(task.program, task.dataset.partition("validation"))
    assert not gateway.requests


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

    gateway = _StubGateway()
    task = replace(_task(), program=FactoryProgram())
    inference = InferenceSpec(temperature=0.6)
    assert task.program.classify.config == {}
    if path == "direct":
        evaluator = DatasetEvaluator(
            task.targets, gateway=gateway, model_id=_MODEL_ID, inference=inference
        )

        def execute() -> Any:
            return evaluator.evaluate(task.program, task.dataset.partition("validation"))

    else:
        engine = SprintEngine(
            storage=MemoryTaskStorage(),
            gateway=gateway,
            factories={"classifier": FactoryProgram},
        )
        handle = engine.tasks.create(
            task,
            definition=SpecDefinition(
                "dynamic", "v1", {"kind": "v1"}, task.targets, factory_id="classifier"
            ),
        )
        seed_program = handle.programs.create(
            handle.definition.seed_spec_id, _MODEL_ID, inference=inference
        )
        handle = handle.refresh()
        plan = (
            handle.evaluate(seed_program.program_id, split="validation")
            if path == "managed"
            else handle.optimize(
                seed_program.program_id,
                mode="search",
                reflection_model_id=_MODEL_ID,
                reflection_inference=inference,
                baseline_evaluation=None,
                stop_condition=lambda snapshot: snapshot.candidate_count >= 1,
            )
        )
        assert plan.ok, plan.errors
        execute = plan.execute

    with pytest.raises(
        ExecutionFailed, match="Predictor config cannot override InferenceSpec"
    ) as failure:
        execute()
    stats = failure.value.partial.runtime_statistics
    assert stats.task_requests == stats.reflection_requests == 0
    assert stats.attempts == ()
    assert not gateway.requests


@pytest.mark.parametrize("managed", [False, True])
def test_gateway_failure_aborts_classification(managed: bool) -> None:
    gateway = _StubGateway(fail=True)
    task = _task()
    with pytest.raises(ExecutionFailed) as failure:
        if managed:
            engine = SprintEngine(storage=MemoryTaskStorage(), gateway=gateway)
            handle = engine.tasks.create(task)
            seed_program = handle.programs.create(
                handle.definition.seed_spec_id, _MODEL_ID, inference=_INFERENCE
            )
            handle = handle.refresh()
            handle.evaluate(seed_program.program_id, split="validation").execute()
        else:
            DatasetEvaluator(
                task.targets,
                gateway=gateway,
                model_id=_MODEL_ID,
                inference=_INFERENCE,
            ).evaluate(task.program, task.dataset.partition("validation"))
    assert failure.value.code == "MODEL"
    assert failure.value.candidate_id == "0"
    assert failure.value.sample_id == "id-numeric"
    assert failure.value.partial.completed_reports == ()
    assert len(gateway.requests) == 1


def test_concurrent_candidate_reports_match_worker_attempts() -> None:
    gateway = _StubGateway(barrier=Barrier(2, timeout=10))
    context = ExecutionContext(
        gateway=gateway,
        task_model_id=_MODEL_ID,
        task_inference=_INFERENCE,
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
    assert len(overall.attempts) == len(gateway.requests) == 8
    retried = [a for a in overall.attempts if a.candidate_id == "0" and a.sample_id == "id-numeric"]
    assert len(retried) == 1
    assert retried[0].attempt_count == 2
    assert retried[0].usage.input_tokens == 8
    assert retried[0].model == "response-alias"
    assert retried[0].response_model == "response-alias"
    for report in reports:
        stats = report.runtime_statistics
        assert stats.task_requests == 4
        assert len(stats.attempts) == 4
        assert stats.attempts == tuple(
            r for r in overall.attempts if r.candidate_id == report.candidate_id
        )
        assert {a.sample_id for a in stats.attempts} == {row.sample_id for row in dataset.examples}
