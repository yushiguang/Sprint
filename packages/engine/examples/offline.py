"""Run a synthetic classification task using SprintEngine v0.2. No API key or network model."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import dspy
from sqlite_storage import SQLiteStorage

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EvaluationPolicy,
    GEPAConfig,
    InferenceSpec,
    ModelCapabilities,
    ModelRequest,
    ModelResponse,
    ObserverConfig,
    ReviewDecision,
    RuntimeConfig,
    SampleSetPlan,
    SprintEngine,
    TokenUsage,
    validate_dataset,
)


class _StubModelGateway:
    """In-memory deterministic ModelGateway for offline demos (zero network I/O)."""

    def __init__(self, responder: Callable[[ModelRequest], str]) -> None:
        self._responder = responder

    def describe(self, model_id: str) -> ModelCapabilities:
        return ModelCapabilities(model_id=model_id, supports_response_schema=True, revision="demo")

    def complete(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            text=self._responder(request),
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            provider_request_id="offline-req",
            response_model=request.model_id,
            http_status=200,
        )


def _build_gateway() -> _StubModelGateway:
    task_answers = iter([{"label": label} for label in "BB" + "AACA" + "AAC" + "ABC"])
    reflection_answers = iter([{"new_instruction": "先判断评论是否可以独立理解。"}])

    def _respond(request: ModelRequest) -> str:
        if request.role == "reflection":
            return json.dumps(next(reflection_answers), ensure_ascii=False)
        return json.dumps(next(task_answers), ensure_ascii=False)

    return _StubModelGateway(_respond)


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

    with SQLiteStorage(path) as storage:
        engine = SprintEngine(
            storage=storage,
            gateway=_build_gateway(),
            runtime=RuntimeConfig(capture_search_predictions=True),
            observer=ObserverConfig(),
        )
        task = engine.tasks.create(classification)
        task_id = task.task_id
        seed_program = task.programs.create(
            task.definition.seed_spec_id,
            "task-model",
            inference=InferenceSpec(),
        )
        task = task.refresh()

        reports = []
        for family in ("family-one", "family-two"):
            reports.append(
                task.evaluate(seed_program.program_id, split="train", family_id=family).execute()
            )
            task = task.refresh()
        plan = SampleSetPlan(
            "train",
            DiagnosticPolicy(
                "review-v1",
                min_support={("quality", "A"): 2},
            ),
            source_refs=tuple(r.run_id for r in reports),
            reference=(reports[0].run_id, reports[0].candidate_id),
        )
        opt_plan = task.optimize(
            seed_program.program_id,
            mode="run",
            reflection_model_id="reflection-model",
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
        task = reader.tasks.get(task_id)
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
