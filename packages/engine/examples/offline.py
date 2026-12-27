"""Run a synthetic classification task. No API key, network model, or private data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import dspy
from dspy.utils import DummyLM
from sqlite_storage import SQLiteStorage

from classification_engine import (
    ClassificationTarget,
    ClassificationTask,
    Dataset,
    DiagnosticPolicy,
    EvaluationPolicy,
    GEPAConfig,
    OptimizationEngine,
    PredictionInput,
    PredictionStatus,
    ReviewDecision,
    SampleSetPlan,
    TargetSignal,
)


def row(key: str, text: str, label: str):
    return dspy.Example(
        sample_id=key,
        review=text,
        label=label,
        metadata={"trust_by_target": {"quality": "TRUSTED"}},
    ).with_inputs("review")


def main(path: Path):
    task = ClassificationTask(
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
    with SQLiteStorage(path) as storage:
        engine = OptimizationEngine(
            storage=storage,
            task_lm=DummyLM([{"label": label} for label in "AACA" + "AAC" + "ABC"]),
            reflection_lm=DummyLM([{"new_instruction": "先判断评论是否可以独立理解。"}]),
        )
        engine.create_task("reviews", task)
        prediction = PredictionInput(
            "t",
            dspy.Prediction(label="B"),
            PredictionStatus.VALID,
            signals={"quality": TargetSignal("teacher", {"A": 0.1, "B": 0.46, "C": 0.44})},
        )
        reports = [
            engine.replay_predictions(
                "reviews", split="train", family_id=family, predictions=[prediction]
            )
            for family in ("family-one", "family-two")
        ]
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
        result = engine.optimize("reviews", mode="run", sample_plan=plan)
        print(
            "Scripted test accuracy:",
            {k: report.exact_match_accuracy for k, report in result.evaluation.reports.items()},
        )

    with SQLiteStorage(path) as storage:
        reader = OptimizationEngine(storage=storage)
        view = reader.load_task("reviews")
        latest = view.runs.list().items[0]
        ref = view.results.get(latest.run_id).sample_sets.ref
        page = view.samples.query(ref=ref, target="quality", any_tags=("SUSPECTED_LABEL",))
        print("Review:", [(m.sample_id, sorted(m.tags)) for m in page.items])
        print("Collect:", [r.action for r in view.diagnostics.get(ref).collection_requests])
        # Simulated human decision, never inferred from the model votes.
        updated = reader.apply_reviews(
            "reviews",
            sample_set_ref=ref,
            expected_revision=view.revision,
            decisions=[ReviewDecision("t", "quality", "CONFIRM")],
            new_version="v2",
        )
        print("Dataset:", updated.definition.current_dataset_version)


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        main(Path(temp) / "example.db")
