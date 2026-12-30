"""Run a synthetic classification task using SprintEngine v0.2. No API key or network model."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import dspy
from dspy._vendor.lm15.transports import TransportResponse
from sqlite_storage import SQLiteStorage

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EndpointConfig,
    EvaluationPolicy,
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
    validate_dataset,
)


class _ScriptedTransport:
    """In-memory deterministic SyncTransport for offline demos (zero network I/O)."""

    def __init__(self, responder: Callable[[Any], dict[str, Any]]) -> None:
        self._responder = responder

    def stream(self, request: Any) -> TransportResponse:
        payload = self._responder(request)
        body = json.dumps(payload).encode("utf-8")
        return TransportResponse(
            status=200,
            reason="OK",
            headers=[("content-type", "application/json"), ("x-request-id", "offline-req")],
            http_version="HTTP/1.1",
            chunks=iter((body,)),
            release=lambda _done: None,
        )


def _chat_response(content: dict[str, Any], model: str = "demo-model") -> dict[str, Any]:
    return {
        "id": "chatcmpl-offline",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _build_gateway() -> GatewayConfig:
    task_answers = iter([{"label": label} for label in "AACA" + "AAC" + "ABC"])
    reflection_answers = iter([{"new_instruction": "先判断评论是否可以独立理解。"}])

    def _respond(request: Any) -> dict[str, Any]:
        if "/reflection/" in request.url:
            return _chat_response(next(reflection_answers), model="reflection-model")
        return _chat_response(next(task_answers), model="task-model")

    return GatewayConfig(
        endpoints={
            "task-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://task-gateway.example/v1",
                api_key="demo-key-not-persisted",
            ),
            "reflection-ep": EndpointConfig(
                protocol="openai-chat",
                base_url="https://reflection-gateway.example/reflection/v1",
                api_key="demo-key-not-persisted",
            ),
        },
        transport=_ScriptedTransport(_respond),
    )


def row(key: str, text: str, label: str) -> dspy.Example:
    return dspy.Example(
        sample_id=key,
        review=text,
        label=label,
        metadata={"trust_by_target": {"quality": "TRUSTED"}},
    ).with_inputs("review")


def main(path: Path) -> None:
    classification = ClassificationTask(
        dspy.Predict("review -> label"),
        (ClassificationTarget("quality", ("A", "B", "C")),),
        Dataset(
            train=[row("t", "还是前一本好。", "C")],
            validation=[row("v", "《山路》插图精美。", "A")],
            test=[
                row("x", "《霜林》结构紧凑。", "A"),
                row("y", "这本值得读。", "B"),
                row("z", "那本更好看。", "C"),
            ],
            version="v1",
        ),
        EvaluationPolicy(),
        GEPAConfig(max_metric_calls=4, reflection_minibatch_size=1),
    )
    quality = validate_dataset(
        classification.dataset,
        classification.targets,
        program=classification.program,
        require_test=True,
    )
    if not quality.ok:
        raise ValueError(quality.errors)

    task_profile = ModelProfile(profile_id="task-v1", endpoint_id="task-ep", model="task-model")
    reflection_profile = ModelProfile(
        profile_id="refl-v1", endpoint_id="reflection-ep", model="reflection-model"
    )

    with SQLiteStorage(path) as storage:
        engine = SprintEngine(
            storage=storage,
            gateway=_build_gateway(),
            runtime=RuntimeConfig(capture_search_predictions=True),
            observer=ObserverConfig(),
        )
        engine.models.register(task_profile)
        engine.models.register(reflection_profile)
        task = engine.tasks.create("reviews", classification, model_profile="task-v1")

        prediction = PredictionInput(
            "t",
            dspy.Prediction(label="B"),
            PredictionStatus.VALID,
            signals={"quality": TargetSignal("teacher", {"A": 0.1, "B": 0.46, "C": 0.44})},
        )
        reports = []
        for family in ("family-one", "family-two"):
            reports.append(task.replay([prediction], split="train", family_id=family).execute())
            task = task.refresh()
        plan = SampleSetPlan(
            "train",
            DiagnosticPolicy(
                "review-v1",
                max_margin={("quality", "teacher"): 0.1},
                min_support={("quality", "A"): 2},
            ),
            source_refs=tuple(r.run_id for r in reports),
            reference=(reports[0].run_id, reports[0].candidate_id),
        )
        opt_plan = task.optimize(
            mode="run",
            reflection_profile="refl-v1",
            sample_plan=plan,
        )
        assert opt_plan.ok, opt_plan.errors
        result = opt_plan.execute()
        print(
            "Scripted test accuracy:",
            {k: report.exact_match_accuracy for k, report in result.evaluation.reports.items()},
        )

    with SQLiteStorage(path) as storage:
        reader = SprintEngine(storage=storage)
        task = reader.tasks.get("reviews")
        run_id = result.search.run_id
        search = task.results.get(run_id)
        baseline = result.search.baseline_id
        print("Validation:", search.records(source="search", candidate_id=baseline).items)
        validation_plan = SampleSetPlan(
            "validation",
            DiagnosticPolicy("validation-v1"),
            source_refs=tuple(f"search:{run_id}:{c.candidate_id}" for c in result.search.candidates),
            reference=(run_id, baseline),
        )
        validation = task.diagnose(validation_plan).execute()
        print("Validation issues:", validation.output_issues)
        task = task.refresh()
        ref = search.sample_sets.ref
        page = task.samples.query(ref=ref, target="quality", any_tags=("SUSPECTED_LABEL",))
        print("Review:", [(m.sample_id, sorted(m.tags)) for m in page.items])
        print("Collect:", [r.action for r in task.diagnostics.get(ref).collection_requests])
        updated = task.datasets.apply_reviews(
            [ReviewDecision("t", "quality", "CONFIRM")],
            sample_set_ref=ref,
            new_version="v2",
        ).execute()
        print("Dataset:", updated.definition.current_dataset_version)


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        main(Path(temp) / "example.db")
