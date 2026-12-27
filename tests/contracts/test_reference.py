"""Independent contract and mathematical reference tests.

Validates:
- All 1,728 exhaustive 3-sample single-target combinations through real
  ``DatasetEvaluator.evaluate_predictions`` against an independent pure-Python oracle.
- Canonical 6-row confusion matrix, undefined-denominator rules, order invariance,
  literal ``"INVALID"`` business label isolation, five-status replay validation,
  and multi-target overall-failure priority.
- Upstream DSPy 3.5.1 + GEPA 0.1.4 contract probes (empty-objective frontier and
  dual-role ``dspy.LM(engine=...)`` request routing).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import product
from statistics import mean
from typing import Any

import dspy
import pytest
from dspy.lm15 import Message, Request, Response, Usage
from dspy.teleprompt.gepa import InstructionProposer
from dspy.utils import DummyLM

from classification_engine import (
    ClassificationTarget,
    DatasetEvaluator,
    EvaluationDataset,
    EvaluationPolicy,
    PredictionInput,
    PredictionStatus,
)

LABELS = ("A", "B", "C")
OUTCOMES = LABELS + (None,)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _oracle_contributions(
    rows: tuple[tuple[str, str | None], ...],
    label: str,
) -> tuple[float | None, float | None]:
    precision_terms = [int(gold == label) for gold, pred in rows if pred == label]
    recall_terms = [int(pred == label) for gold, pred in rows if gold == label]
    return (
        mean(precision_terms) if precision_terms else None,
        mean(recall_terms) if recall_terms else None,
    )


def _oracle_report(
    rows: tuple[tuple[str, str | None], ...],
    labels: tuple[str, ...] = LABELS,
) -> dict[str, Any]:
    counts = Counter(rows)
    total = len(rows)
    invalid_by_gold = {g: counts[g, None] for g in labels}
    invalid_count = sum(invalid_by_gold.values())
    valid_count = total - invalid_count
    confusion = {g: {p: counts[g, p] for p in labels} for g in labels}
    correct = sum(confusion[label][label] for label in labels)

    label_metrics: dict[str, dict[str, Any]] = {}
    for label in labels:
        tp = confusion[label][label]
        predicted_count = sum(confusion[g][label] for g in labels)
        support = sum(confusion[label][p] for p in labels) + invalid_by_gold[label]
        fp = predicted_count - tp
        fn = support - tp
        label_metrics[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "predicted_count": predicted_count,
            "precision": _ratio(tp, predicted_count),
            "recall": _ratio(tp, support),
            "f1": _ratio(2 * tp, support + predicted_count),
        }

    all_supported = all(label_metrics[label]["support"] > 0 for label in labels)
    macro_f1 = (
        sum(label_metrics[label]["f1"] for label in labels) / len(labels)
        if all_supported
        else None
    )
    accuracy = correct / total
    valid_output_rate = valid_count / total
    return {
        "total_count": total,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "valid_output_rate": valid_output_rate,
        "exact_match_accuracy": accuracy,
        "mean_score": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": confusion,
        "invalid_by_gold": invalid_by_gold,
        "label_metrics": label_metrics,
    }


def _assert_opt_close(actual: float | None, expected: float | None, *, context: Any) -> None:
    if expected is None:
        assert actual is None, f"expected None, got {actual!r} for {context}"
    else:
        assert actual is not None, f"expected {expected!r}, got None for {context}"
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (
            f"expected {expected!r}, got {actual!r} for {context}"
        )


def _make_example(sample_id: str, label: str, *, review: str = "sample", synopsis: str = "") -> dspy.Example:
    return dspy.Example(
        sample_id=sample_id,
        review=review,
        synopsis=synopsis,
        label=label,
    ).with_inputs("review", "synopsis")


def _make_prediction_input(
    sample_id: str,
    pred: str | None,
    *,
    invalid_status: PredictionStatus = PredictionStatus.INVALID_OUTPUT,
) -> PredictionInput:
    if pred is None:
        return PredictionInput(sample_id=sample_id, prediction=None, status=invalid_status)
    return PredictionInput(
        sample_id=sample_id,
        prediction=dspy.Prediction(label=pred),
        status=PredictionStatus.VALID,
    )


def _assert_report_matches_oracle(
    report: Any,
    target_name: str,
    rows: tuple[tuple[str, str | None], ...],
    labels: tuple[str, ...] = LABELS,
) -> None:
    expected = _oracle_report(rows, labels=labels)
    assert report.prediction_source == "replay"
    assert report.total_count == expected["total_count"]
    assert report.valid_count == expected["valid_count"]
    assert report.invalid_count == expected["invalid_count"]
    _assert_opt_close(report.valid_output_rate, expected["valid_output_rate"], context=rows)
    _assert_opt_close(report.exact_match_accuracy, expected["exact_match_accuracy"], context=rows)
    _assert_opt_close(report.mean_score, expected["mean_score"], context=rows)
    assert report.runtime_statistics.task_requests == 0
    assert report.runtime_statistics.reflection_requests == 0

    tm = report.targets[target_name]
    _assert_opt_close(tm.accuracy, expected["exact_match_accuracy"], context=rows)
    _assert_opt_close(tm.mean_score, expected["mean_score"], context=rows)
    _assert_opt_close(tm.macro_f1, expected["macro_f1"], context=rows)
    assert sum(tm.invalid_by_gold.values()) == report.invalid_count

    for gold in labels:
        assert tm.invalid_by_gold[gold] == expected["invalid_by_gold"][gold], (rows, gold)
        for pred in labels:
            assert tm.confusion_matrix[gold][pred] == expected["confusion_matrix"][gold][pred], (
                rows,
                gold,
                pred,
            )

    for label in labels:
        lm = tm.label_metrics[label]
        exp_lm = expected["label_metrics"][label]
        assert lm.tp == exp_lm["tp"], (rows, label)
        assert lm.fp == exp_lm["fp"], (rows, label)
        assert lm.fn == exp_lm["fn"], (rows, label)
        assert lm.support == exp_lm["support"], (rows, label)
        assert lm.predicted_count == exp_lm["predicted_count"], (rows, label)
        _assert_opt_close(lm.precision, exp_lm["precision"], context=(rows, label, "precision"))
        _assert_opt_close(lm.recall, exp_lm["recall"], context=(rows, label, "recall"))
        _assert_opt_close(lm.f1, exp_lm["f1"], context=(rows, label, "f1"))

        contrib_p, contrib_r = _oracle_contributions(rows, label)
        _assert_opt_close(lm.precision, contrib_p, context=(rows, label, "contrib_precision"))
        _assert_opt_close(lm.recall, contrib_r, context=(rows, label, "contrib_recall"))


def test_exhaustive_1728_evaluate_predictions_against_oracle() -> None:
    target = ClassificationTarget("completeness", LABELS)
    evaluator = DatasetEvaluator(targets=(target,), evaluation=EvaluationPolicy())

    count = 0
    for rows in product(product(LABELS, OUTCOMES), repeat=3):
        examples = tuple(
            _make_example(f"s{idx}", gold, review=f"review-{idx}")
            for idx, (gold, _) in enumerate(rows)
        )
        predictions = tuple(
            _make_prediction_input(f"s{idx}", pred)
            for idx, (_, pred) in enumerate(rows)
        )
        dataset = EvaluationDataset(examples=examples, split="test", version="exhaustive-v1")
        report = evaluator.evaluate_predictions(dataset=dataset, predictions=predictions)
        _assert_report_matches_oracle(report, target.name, rows, labels=LABELS)
        count += 1

    assert count == 1728


def test_canonical_six_row_replay_and_order_invariance() -> None:
    target = ClassificationTarget("completeness", LABELS)
    evaluator = DatasetEvaluator(targets=(target,), evaluation=EvaluationPolicy())

    gold_rows = tuple(
        _make_example(sample_id, gold, review=f"review-{sample_id}")
        for sample_id, gold in zip(("r1", "r2", "r3", "r4", "r5", "r6"), "AAABCC", strict=True)
    )
    dataset = EvaluationDataset(examples=gold_rows, split="test", version="six-row-v1")

    shuffled_predictions = (
        _make_prediction_input("r3", None),
        _make_prediction_input("r2", "B"),
        _make_prediction_input("r6", "B"),
        _make_prediction_input("r1", "A"),
        _make_prediction_input("r4", "A"),
        _make_prediction_input("r5", "C"),
    )
    expected_pairs = (("A", "A"), ("A", "B"), ("A", None), ("B", "A"), ("C", "C"), ("C", "B"))

    report_a = evaluator.evaluate_predictions(dataset=dataset, predictions=shuffled_predictions)
    report_b = evaluator.evaluate_predictions(dataset=dataset, predictions=shuffled_predictions[::-1])

    _assert_report_matches_oracle(report_a, target.name, expected_pairs)
    _assert_report_matches_oracle(report_b, target.name, expected_pairs)

    tm = report_a.targets[target.name]
    assert round(tm.macro_f1, 4) == 0.3556
    assert math.isclose(report_a.exact_match_accuracy, 2 / 6)
    assert math.isclose(report_a.valid_output_rate, 5 / 6)
    assert tm.confusion_matrix["B"]["A"] == 1
    assert tm.invalid_by_gold["A"] == 1
    assert [r.sample_id for r in report_a.records] == ["r1", "r2", "r3", "r4", "r5", "r6"]
    assert [r.sample_id for r in report_b.records] == ["r1", "r2", "r3", "r4", "r5", "r6"]


def test_undefined_denominator_rules() -> None:
    target = ClassificationTarget("completeness", LABELS)
    evaluator = DatasetEvaluator(targets=(target,), evaluation=EvaluationPolicy())

    single_invalid = EvaluationDataset(examples=(_make_example("s1", "A"),), split="test")
    report_invalid = evaluator.evaluate_predictions(
        dataset=single_invalid,
        predictions=(_make_prediction_input("s1", None),),
    )
    _assert_report_matches_oracle(report_invalid, target.name, (("A", None),))
    a_metrics = report_invalid.targets[target.name].label_metrics["A"]
    assert a_metrics.precision is None
    assert a_metrics.recall == 0.0
    assert a_metrics.f1 == 0.0
    assert report_invalid.targets[target.name].macro_f1 is None

    single_fp = EvaluationDataset(examples=(_make_example("s1", "B"),), split="test")
    report_fp = evaluator.evaluate_predictions(
        dataset=single_fp,
        predictions=(_make_prediction_input("s1", "A"),),
    )
    _assert_report_matches_oracle(report_fp, target.name, (("B", "A"),))
    a_fp = report_fp.targets[target.name].label_metrics["A"]
    c_fp = report_fp.targets[target.name].label_metrics["C"]
    assert a_fp.precision == 0.0
    assert a_fp.recall is None
    assert a_fp.f1 == 0.0
    assert c_fp.precision is None and c_fp.recall is None and c_fp.f1 is None
    assert report_fp.targets[target.name].macro_f1 is None


def test_literal_invalid_business_label_does_not_collide_with_invalid_status() -> None:
    target = ClassificationTarget("validity", ("VALID", "INVALID"))
    evaluator = DatasetEvaluator(targets=(target,), evaluation=EvaluationPolicy())
    dataset = EvaluationDataset(
        examples=(
            _make_example("s1", "VALID"),
            _make_example("s2", "VALID"),
        ),
        split="test",
    )
    predictions = (
        PredictionInput("s1", dspy.Prediction(label="INVALID"), PredictionStatus.VALID),
        PredictionInput("s2", None, PredictionStatus.FORMAT_ERROR),
    )
    report = evaluator.evaluate_predictions(dataset=dataset, predictions=predictions)
    tm = report.targets[target.name]
    assert report.total_count == 2
    assert report.valid_count == 1
    assert report.invalid_count == 1
    assert tm.confusion_matrix["VALID"]["INVALID"] == 1
    assert tm.invalid_by_gold["VALID"] == 1
    assert sum(tm.invalid_by_gold.values()) == report.invalid_count


def test_replay_five_status_roundtrip_and_invalid_input_rejection() -> None:
    target = ClassificationTarget("completeness", LABELS)
    evaluator = DatasetEvaluator(targets=(target,), evaluation=EvaluationPolicy())

    invalid_statuses = (
        PredictionStatus.MISSING_LABEL,
        PredictionStatus.INVALID_LABEL,
        PredictionStatus.FORMAT_ERROR,
        PredictionStatus.INVALID_OUTPUT,
    )
    dataset = EvaluationDataset(
        examples=tuple(_make_example(f"s{i}", "A") for i in range(len(invalid_statuses))),
        split="test",
    )
    predictions = tuple(
        PredictionInput(f"s{i}", None, status)
        for i, status in enumerate(invalid_statuses)
    )
    report = evaluator.evaluate_predictions(dataset=dataset, predictions=predictions)
    assert report.valid_count == 0
    assert report.invalid_count == len(invalid_statuses)
    assert report.mean_score == 0.0
    assert [r.status for r in report.records] == list(invalid_statuses)
    assert all(r.score == 0.0 for r in report.records)

    one_row = EvaluationDataset(examples=(_make_example("s1", "A"),), split="test")
    two_rows = EvaluationDataset(
        examples=(_make_example("s1", "A"), _make_example("s2", "B")),
        split="test",
    )

    bad_cases = (
        (one_row, (PredictionInput("s1", None, PredictionStatus.VALID),)),
        (one_row, (PredictionInput("s1", dspy.Prediction(label="Z"), PredictionStatus.VALID),)),
        (one_row, (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.FORMAT_ERROR),)),
        (two_rows, (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),)),
        (
            one_row,
            (
                PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),
                PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),
            ),
        ),
        (one_row, (PredictionInput("unknown", dspy.Prediction(label="A"), PredictionStatus.VALID),)),
        (
            EvaluationDataset(examples=(_make_example("s1", "UNKNOWN"),), split="test"),
            (PredictionInput("s1", dspy.Prediction(label="A"), PredictionStatus.VALID),),
        ),
    )
    for ds, preds in bad_cases:
        with pytest.raises(ValueError):
            evaluator.evaluate_predictions(dataset=ds, predictions=preds)


def test_multitarget_overall_failure_priority() -> None:
    lang_target = ClassificationTarget(
        "language", ("zh", "en"), gold_field="language", prediction_field="language"
    )
    comp_target = ClassificationTarget(
        "completeness", LABELS, gold_field="completeness", prediction_field="completeness"
    )
    scorer_calls: list[str] = []

    def _spy_scorer(name: str):
        def _score(ctx: Any) -> float:
            scorer_calls.append(name)
            return float(ctx.gold_label == ctx.predicted_label)

        return _score

    policy = EvaluationPolicy(
        scorers={
            "language": _spy_scorer("language"),
            "completeness": _spy_scorer("completeness"),
        },
        aggregator=lambda _: pytest.fail("invalid output must skip aggregation"),
    )
    evaluator = DatasetEvaluator(targets=(lang_target, comp_target), evaluation=policy)
    example = dspy.Example(
        sample_id="m1",
        review="《山路》不错。",
        synopsis="",
        language="zh",
        completeness="A",
    ).with_inputs("review", "synopsis")
    dataset = EvaluationDataset(examples=(example,), split="test")
    partial_pred = PredictionInput(
        sample_id="m1",
        prediction=dspy.Prediction(language=None, completeness="A"),
        status=PredictionStatus.MISSING_LABEL,
    )

    report = evaluator.evaluate_predictions(dataset=dataset, predictions=(partial_pred,))
    assert report.total_count == 1
    assert report.valid_count == 0
    assert report.invalid_count == 1
    assert report.exact_match_accuracy == 0.0
    assert report.mean_score == 0.0
    assert report.targets["language"].invalid_by_gold["zh"] == 1
    assert report.targets["completeness"].invalid_by_gold["A"] == 1
    assert report.targets["completeness"].confusion_matrix["A"]["A"] == 0
    assert scorer_calls == []


def test_upstream_gepa_empty_objective_frontier_probe() -> None:
    def row(review: str, label: str, synopsis: str = "") -> dspy.Example:
        return dspy.Example(review=review, synopsis=synopsis, label=label).with_inputs(
            "review", "synopsis"
        )

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        goals = {}
        if pred.label == "A":
            goals["precision_A"] = float(gold.label == "A")
        return dspy.Prediction(
            score=float(gold.label == pred.label),
            objective_scores=goals,
            feedback=None,
        )

    def run_seed(answers: str) -> dict[str, float]:
        optimizer = dspy.GEPA(
            metric=metric,
            track_stats=True,
            use_merge=False,
            num_threads=1,
            max_metric_calls=2,
            reflection_minibatch_size=1,
            reflection_lm=DummyLM([]),
            gepa_kwargs={"frontier_type": "objective", "cache_evaluation": False},
        )
        lm = DummyLM([{"label": p} for p in answers])
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter(), disable_history=True):
            best = optimizer.compile(
                student=dspy.Predict("review, synopsis -> label"),
                trainset=[row("还是那本好。", "C")],
                valset=[
                    row("《山路》值得读。", "A"),
                    row("这本译得好。", "B", "书单唯一条目：《渡口》。"),
                ],
            )
        result = best.detailed_results
        assert result.total_metric_calls == 2 and len(result.candidates) == 1
        return result.val_aggregate_subscores[0]

    assert run_seed("AA") == {"precision_A": 0.5}
    assert run_seed("AB") == {"precision_A": 1.0}
    assert run_seed("BA") == {"precision_A": 0.0}
    with pytest.raises(ValueError, match="objective_scores"):
        run_seed("BB")


def test_upstream_gepa_dual_role_spy_engine_probe() -> None:
    calls: list[tuple[str, Request]] = []

    class _ScriptEngine:
        def __init__(self, role: str, answers: list[dict[str, str]]):
            self.role = role
            self.answers = iter(answers)

        def complete(self, request: Request) -> Response:
            calls.append((self.role, request))
            text = json.dumps(next(self.answers), ensure_ascii=False)
            return Response(
                id=None,
                model=request.model,
                message=Message.assistant(text),
                finish_reason="stop",
                usage=Usage(input_tokens=20, output_tokens=5),
            )

    proposed_instruction = "先确认短评是否自足。"
    task_lm = dspy.LM(
        "offline/review",
        cache=False,
        num_retries=0,
        engine=_ScriptEngine("task", [{"label": x} for x in "AACA"]),
    )
    reflection_lm = task_lm.copy(
        engine=_ScriptEngine("reflection", [{"new_instruction": proposed_instruction}])
    )

    def row(text: str, label: str) -> dspy.Example:
        return dspy.Example(review=text, synopsis="", label=label).with_inputs("review", "synopsis")

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        return dspy.Prediction(
            score=float(pred.label == gold.label),
            feedback=f"Expected {gold.label}",
        )

    optimizer = dspy.GEPA(
        metric=metric,
        reflection_lm=reflection_lm,
        instruction_proposer=InstructionProposer(),
        use_merge=False,
        num_threads=1,
        track_stats=True,
        max_metric_calls=4,
        reflection_minibatch_size=1,
        gepa_kwargs={"cache_evaluation": False},
    )
    with dspy.context(lm=task_lm, adapter=dspy.JSONAdapter(), disable_history=True):
        best = optimizer.compile(
            student=dspy.Predict("review, synopsis -> label"),
            trainset=[row("还是原来那本好。", "C")],
            valset=[row("《新雪》篇幅短。", "A")],
        )

    assert best.detailed_results.total_metric_calls == 4
    assert [role for role, _ in calls] == ["task", "task", "reflection", "task", "task"]
    assert all(isinstance(req, Request) for _, req in calls)
    assert proposed_instruction in str(calls[-1][1].system)
    assert not task_lm.history and not reflection_lm.history
