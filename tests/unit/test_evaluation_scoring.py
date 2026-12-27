"""Unit tests for classification_engine.scoring and SampleEvaluator."""

from __future__ import annotations

import math
from itertools import product

import dspy
import pytest

from classification_engine._contracts import ClassificationTarget, EvaluationPolicy
from classification_engine._evaluation import SampleEvaluator
from classification_engine.results import PredictionStatus, TargetSignal
from classification_engine.scoring import (
    AggregationContext,
    ExactMatchScorer,
    MatrixScorer,
    PrimaryTargetAggregator,
    ScoringContext,
    ScoringResult,
    WeightedAverageAggregator,
)

REVIEW_MATRIX = {
    "A": {"A": 1, "B": 0.6, "C": 0.4},
    "B": {"A": 0, "B": 1, "C": 0.5},
    "C": {"A": 0, "B": 0.5, "C": 1},
}


def test_exact_match_and_matrix_scorer_reference_experiment() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    scorer = MatrixScorer(REVIEW_MATRIX)
    scorer.validate_for_target(target)
    evaluator = SampleEvaluator((target,), EvaluationPolicy(scorers={target.name: scorer}))

    gold_labels = "AAAABBBCCC"
    parent_preds = "AAAAABBCCC"
    child_preds = "BBAABBBCCC"

    parent_total = sum(
        evaluator.evaluate(
            dspy.Example(sample_id=f"s{i}", label=g),
            dspy.Prediction(label=p),
        ).score
        for i, (g, p) in enumerate(zip(gold_labels, parent_preds, strict=True))
    )
    child_total = sum(
        evaluator.evaluate(
            dspy.Example(sample_id=f"s{i}", label=g),
            dspy.Prediction(label=p),
        ).score
        for i, (g, p) in enumerate(zip(gold_labels, child_preds, strict=True))
    )
    assert math.isclose(parent_total, 9.0)
    assert math.isclose(child_total, 9.2)

    exact = ExactMatchScorer()
    ctx_hit = ScoringContext(
        dspy.Example(label="A"), dspy.Prediction(label="A"), target, "A", "A"
    )
    ctx_miss = ScoringContext(
        dspy.Example(label="A"), dspy.Prediction(label="B"), target, "A", "B"
    )
    assert exact(ctx_hit) == 1.0
    assert exact(ctx_miss) == 0.0


def test_matrix_scorer_validation_and_immutability() -> None:
    raw = {
        "A": {"A": 1.0, "B": 0.5},
        "B": {"A": 0.0, "B": 1.0},
    }
    scorer = MatrixScorer(raw)
    raw["A"]["B"] = 0.0
    assert scorer.matrix["A"]["B"] == 0.5

    target_abc = ClassificationTarget("t", ("A", "B", "C"))
    with pytest.raises(ValueError, match="does not match target labels"):
        scorer.validate_for_target(target_abc)

    with pytest.raises(ValueError, match="nonempty"):
        MatrixScorer({})

    with pytest.raises(ValueError, match="exact label set"):
        MatrixScorer({"A": {"A": 1.0}, "B": {"A": 0.0, "B": 1.0}})

    with pytest.raises(ValueError, match="must return 1.0"):
        MatrixScorer({"A": {"A": 0.9, "B": 0.0}, "B": {"A": 0.0, "B": 1.0}})

    with pytest.raises(ValueError, match="strictly less than 1.0"):
        MatrixScorer({"A": {"A": 1.0, "B": 1.0}, "B": {"A": 0.0, "B": 1.0}})

    for bad_val in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises((ValueError, TypeError)):
            MatrixScorer({"A": {"A": 1.0, "B": bad_val}, "B": {"A": 0.0, "B": 1.0}})


def test_custom_scorer_uses_example_features_and_enforces_contract() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))

    def risk_aware_scorer(ctx: ScoringContext) -> float:
        if ctx.gold_label == ctx.predicted_label:
            return 1.0
        risk = ctx.example.metadata.get("risk", "normal")
        return 0.2 if risk == "high" else 0.6

    evaluator = SampleEvaluator(
        (target,), EvaluationPolicy(scorers={target.name: risk_aware_scorer})
    )
    high = evaluator.evaluate(
        dspy.Example(sample_id="r1", label="A", metadata={"risk": "high"}),
        dspy.Prediction(label="B"),
    )
    normal = evaluator.evaluate(
        dspy.Example(sample_id="r2", label="A", metadata={"risk": "normal"}),
        dspy.Prediction(label="B"),
    )
    assert high.score == 0.2
    assert normal.score == 0.6

    for bad_return in (float("nan"), float("inf"), -0.01, 1.01, True, 1.0):
        bad_eval = SampleEvaluator(
            (target,),
            EvaluationPolicy(scorers={target.name: lambda _ctx, v=bad_return: v}),
        )
        with pytest.raises((ValueError, TypeError)):
            bad_eval.evaluate(dspy.Example(sample_id="r1", label="A"), dspy.Prediction(label="B"))

    bad_diag = SampleEvaluator(
        (target,), EvaluationPolicy(scorers={target.name: lambda _ctx: 0.9})
    )
    with pytest.raises(ValueError, match="exact match"):
        bad_diag.evaluate(dspy.Example(sample_id="r1", label="A"), dspy.Prediction(label="A"))


def test_aggregators_reference_table_and_validation() -> None:
    lang = ClassificationTarget("language", ("zh", "en"), "lang", "lang")
    comp = ClassificationTarget("completeness", ("A", "B", "C"), "comp", "comp")

    with pytest.raises(ValueError, match="explicit aggregator"):
        SampleEvaluator((lang, comp), EvaluationPolicy())

    primary = PrimaryTargetAggregator(target="completeness")
    weighted_int = WeightedAverageAggregator(weights={"language": 3, "completeness": 7})
    weighted_float = WeightedAverageAggregator(weights={"language": 0.3, "completeness": 0.7})

    def cascade(ctx: AggregationContext) -> float:
        return 0.0 if ctx.scores["language"] < 1.0 else ctx.scores["completeness"]

    ex = dspy.Example(lang="zh", comp="A")
    pred = dspy.Prediction(lang="zh", comp="A")

    cases = [
        ({"language": 0.0, "completeness": 1.0}, 1.0, 0.70, 0.0),
        ({"language": 1.0, "completeness": 0.6}, 0.6, 0.72, 0.6),
        ({"language": 1.0, "completeness": 1.0}, 1.0, 1.0, 1.0),
    ]
    for scores, exp_primary, exp_weighted, exp_cascade in cases:
        ctx = AggregationContext(ex, pred, scores)
        assert math.isclose(primary(ctx), exp_primary)
        assert math.isclose(weighted_int(ctx), exp_weighted)
        assert math.isclose(weighted_float(ctx), exp_weighted)
        assert math.isclose(cascade(ctx), exp_cascade)

    with pytest.raises(ValueError, match="not in targets"):
        SampleEvaluator((lang, comp), EvaluationPolicy(aggregator=PrimaryTargetAggregator("other")))

    with pytest.raises(ValueError, match="align with targets"):
        SampleEvaluator(
            (lang, comp),
            EvaluationPolicy(aggregator=WeightedAverageAggregator({"language": 1.0})),
        )

    for bad_weights in (
        {},
        {"language": -1, "completeness": 2},
        {"language": 0, "completeness": 0},
        {"language": float("nan"), "completeness": 1},
        {"language": True, "completeness": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            WeightedAverageAggregator(bad_weights)

    bad_agg_eval = SampleEvaluator(
        (lang, comp),
        EvaluationPolicy(aggregator=lambda _ctx: float("nan")),
    )
    with pytest.raises(ValueError, match="aggregator"):
        bad_agg_eval.evaluate(
            dspy.Example(sample_id="s1", lang="zh", comp="A"),
            dspy.Prediction(lang="zh", comp="A"),
        )


def test_multitarget_failure_precedence_skips_scorer_and_aggregator() -> None:
    lang = ClassificationTarget("language", ("zh", "en"), "lang", "lang")
    comp = ClassificationTarget("completeness", ("A", "B", "C"), "comp", "comp")
    called = {"scorer": 0, "aggregator": 0}

    def tracking_scorer(ctx: ScoringContext) -> float:
        called["scorer"] += 1
        return float(ctx.gold_label == ctx.predicted_label)

    def tracking_aggregator(ctx: AggregationContext) -> float:
        called["aggregator"] += 1
        return ctx.scores["completeness"]

    evaluator = SampleEvaluator(
        (lang, comp),
        EvaluationPolicy(
            scorers={"language": tracking_scorer, "completeness": tracking_scorer},
            aggregator=tracking_aggregator,
        ),
    )

    ex = dspy.Example(sample_id="s1", lang="zh", comp="A")

    rec_missing = evaluator.evaluate(ex, dspy.Prediction(comp="A"))
    assert rec_missing.status == PredictionStatus.MISSING_LABEL
    assert rec_missing.score == 0.0
    assert dict(rec_missing.target_scores) == {"language": 0.0, "completeness": 0.0}
    assert dict(rec_missing.predicted) == {"language": None, "completeness": "A"}
    assert called == {"scorer": 0, "aggregator": 0}

    rec_invalid = evaluator.evaluate(ex, dspy.Prediction(lang="fr", comp="A"))
    assert rec_invalid.status == PredictionStatus.INVALID_LABEL
    assert rec_invalid.score == 0.0
    assert dict(rec_invalid.target_scores) == {"language": 0.0, "completeness": 0.0}
    assert dict(rec_invalid.predicted) == {"language": None, "completeness": "A"}
    assert called == {"scorer": 0, "aggregator": 0}

    rec_both_bad = evaluator.evaluate(ex, dspy.Prediction(lang=None, comp="Z"))
    assert rec_both_bad.status == PredictionStatus.MISSING_LABEL
    assert called == {"scorer": 0, "aggregator": 0}

    rec_none = evaluator.evaluate(ex, None)
    assert rec_none.status == PredictionStatus.FORMAT_ERROR
    assert dict(rec_none.predicted) == {"language": None, "completeness": None}
    assert called == {"scorer": 0, "aggregator": 0}

    rec_valid = evaluator.evaluate(ex, dspy.Prediction(lang="zh", comp="A", rationale="clear"))
    assert rec_valid.status == PredictionStatus.VALID
    assert rec_valid.score == 1.0
    assert rec_valid.rationale == "clear"
    assert called == {"scorer": 2, "aggregator": 1}


def test_five_state_normalized_roundtrip_with_literal_invalid_label() -> None:
    t1 = ClassificationTarget("t1", ("VALID", "INVALID"), "g1", "p1")
    t2 = ClassificationTarget("t2", ("VALID", "INVALID"), "g2", "p2")
    states = tuple(PredictionStatus)

    for targets in ((t1,), (t1, t2)):
        agg = PrimaryTargetAggregator("t1") if len(targets) == 2 else None
        evaluator = SampleEvaluator(targets, EvaluationPolicy(aggregator=agg))
        gold = dspy.Example(sample_id="s1", g1="VALID", g2="INVALID")

        for values in product(("VALID", "INVALID", None), repeat=len(targets)):
            pred_kwargs = {t.prediction_field: v for t, v in zip(targets, values, strict=True)}
            pred = dspy.Prediction(**pred_kwargs)
            for state in states:
                expect_ok = (state == PredictionStatus.VALID) == (None not in values)
                if expect_ok:
                    rec = evaluator.evaluate(gold, pred, status=state)
                    assert rec.status == state
                    assert tuple(rec.predicted[t.name] for t in targets) == values
                else:
                    with pytest.raises(ValueError, match="inconsistent"):
                        evaluator.evaluate(gold, pred, status=state)

        with pytest.raises(ValueError, match="not normalized"):
            evaluator.evaluate(
                gold,
                dspy.Prediction(p1="UNKNOWN", p2="VALID"),
                status=PredictionStatus.INVALID_LABEL,
            )


def test_controlled_output_status_and_auxiliary_fields() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    evaluator = SampleEvaluator((target,))
    gold = dspy.Example(
        sample_id="r73",
        entity_ids={"review_id": "73", "collection_id": "list-8"},
        review="text",
        label="A",
    ).with_inputs("review")

    rec = evaluator.evaluate(
        gold,
        dspy.Prediction(label="A", output_status="VALID", rationale="self-contained", call_ids=("c1",)),
        candidate_id="3",
    )
    assert rec.candidate_id == "3"
    assert rec.sample_id == "r73"
    assert dict(rec.entity_ids) == {"review_id": "73", "collection_id": "list-8"}
    assert rec.rationale == "self-contained"
    assert rec.call_ids == ("c1",)
    assert rec.status == PredictionStatus.VALID

    rec_non_str_rationale = evaluator.evaluate(
        gold, dspy.Prediction(label="A", rationale=12345)
    )
    assert rec_non_str_rationale.status == PredictionStatus.VALID
    assert rec_non_str_rationale.rationale is None

    rec_fmt = evaluator.evaluate(
        gold, dspy.Prediction(label=None, output_status="FORMAT_ERROR")
    )
    assert rec_fmt.status == PredictionStatus.FORMAT_ERROR
    assert rec_fmt.score == 0.0

    with pytest.raises(ValueError, match="inconsistent"):
        evaluator.evaluate(gold, dspy.Prediction(label="A", output_status="FORMAT_ERROR"))

    with pytest.raises(ValueError, match="disagrees"):
        evaluator.evaluate(
            gold,
            dspy.Prediction(label=None, output_status="FORMAT_ERROR"),
            status=PredictionStatus.MISSING_LABEL,
        )

    leaked_gold = dspy.Example(sample_id="r1", review="x", label="A").with_inputs("review", "label")
    with pytest.raises(ValueError, match="inputs"):
        evaluator.evaluate(leaked_gold, dspy.Prediction(label="A"))


def test_signal_validation_and_independent_sanitization() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    evaluator = SampleEvaluator((target,))
    gold = dspy.Example(sample_id="s1", label="A")
    pred = dspy.Prediction(label="A")

    good = evaluator.evaluate(
        gold,
        pred,
        signals={
            "completeness": TargetSignal(
                profile_id="prof-v1",
                probabilities={"A": 0.51, "B": 0.47, "C": 0.02},
                confidence=0.8,
            )
        },
    )
    assert good.score == 1.0
    assert good.signals is not None
    sig = good.signals["completeness"]
    assert sig.probabilities is not None
    assert math.isclose(sig.probabilities["A"], 0.51)
    assert sig.confidence == 0.8
    assert sig.unavailable_reason is None

    partial_bad = evaluator.evaluate(
        gold,
        pred,
        signals={
            "completeness": TargetSignal(
                profile_id="prof-v1",
                probabilities={"A": 0.5, "B": 0.5},
                confidence=0.75,
            )
        },
    )
    assert partial_bad.score == 1.0
    assert partial_bad.signals is not None
    p_sig = partial_bad.signals["completeness"]
    assert p_sig.probabilities is None
    assert p_sig.confidence == 0.75
    assert p_sig.unavailable_reason == "invalid_probabilities"

    bad_conf = evaluator.evaluate(
        gold,
        pred,
        signals={
            "completeness": TargetSignal(
                profile_id="prof-v1",
                probabilities={"A": 0.5, "B": 0.3, "C": 0.2},
                confidence=1.5,
            )
        },
    )
    assert bad_conf.signals is not None
    c_sig = bad_conf.signals["completeness"]
    assert c_sig.probabilities is not None
    assert c_sig.confidence is None
    assert c_sig.unavailable_reason == "invalid_confidence"

    with pytest.raises(ValueError, match="unknown target"):
        evaluator.evaluate(
            gold,
            pred,
            signals={"other": TargetSignal(profile_id="prof-v1")},
        )


def test_scoring_result_validation() -> None:
    res = ScoringResult(score=1.0, target_scores={"t": 1.0}, status=PredictionStatus.VALID)
    assert res.valid is True
    bad = ScoringResult(score=0.0, target_scores={"t": 0.0}, status=PredictionStatus.FORMAT_ERROR)
    assert bad.valid is False
    with pytest.raises(ValueError):
        ScoringResult(score=1.5, target_scores={"t": 0.0}, status=PredictionStatus.VALID)


def test_optional_confidence_propagated_to_normalized_signals_without_guessed_margin() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    evaluator = SampleEvaluator((target,))
    gold = dspy.Example(sample_id="s1", label="A")

    rec = evaluator.evaluate(
        gold,
        dspy.Prediction(label="A", confidence=0.45),
        profile_id="review-v1",
    )
    assert rec.status == PredictionStatus.VALID
    assert rec.score == 1.0
    assert rec.signals is not None
    sig = rec.signals["completeness"]
    assert sig.profile_id == "review-v1"
    assert sig.probabilities is None
    assert sig.confidence == 0.45
    assert sig.unavailable_reason is None

    rec_bad = evaluator.evaluate(
        gold,
        dspy.Prediction(label="A", confidence=1.5),
        profile_id="review-v1",
    )
    assert rec_bad.status == PredictionStatus.VALID
    assert rec_bad.score == 1.0
    assert rec_bad.signals is not None
    bad_sig = rec_bad.signals["completeness"]
    assert bad_sig.probabilities is None
    assert bad_sig.confidence is None
    assert bad_sig.unavailable_reason == "invalid_confidence"

    # Multi-target: un-namespaced confidence is NOT broadcast ambiguously; namespaced IS propagated
    lang = ClassificationTarget("language", ("zh", "en"), "lang", "lang")
    comp = ClassificationTarget("completeness", ("A", "B"), "comp", "comp")
    mt_eval = SampleEvaluator(
        (lang, comp), EvaluationPolicy(aggregator=PrimaryTargetAggregator("completeness"))
    )
    mt_gold = dspy.Example(sample_id="s2", lang="zh", comp="A")
    mt_ambig = mt_eval.evaluate(mt_gold, dspy.Prediction(lang="zh", comp="A", confidence=0.5))
    assert mt_ambig.signals is None

    mt_named = mt_eval.evaluate(
        mt_gold,
        dspy.Prediction(lang="zh", comp="A", completeness_confidence=0.6),
        profile_id="mt-v1",
    )
    assert mt_named.signals is not None
    assert set(mt_named.signals.keys()) == {"completeness"}
    assert mt_named.signals["completeness"].probabilities is None
    assert mt_named.signals["completeness"].confidence == 0.6
