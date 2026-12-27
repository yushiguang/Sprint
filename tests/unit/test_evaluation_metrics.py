"""Unit tests for classification_engine.metrics, objectives, and compare_reports."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from itertools import product
from statistics import mean

import dspy
import pytest
from gepa.core.state import GEPAState

from classification_engine._contracts import (
    ClassificationTarget,
    EvaluationDataset,
    EvaluationPolicy,
)
from classification_engine._evaluation import SampleEvaluator
from classification_engine.metrics import (
    F1,
    Accuracy,
    BusinessUtility,
    EvaluationAccumulator,
    EvaluationMetric,
    EvaluationReport,
    EvaluationStatistics,
    MacroF1,
    ObjectiveContext,
    ObjectiveMetric,
    Precision,
    Recall,
    ValidOutputRate,
    compare_reports,
    records_digest,
)
from classification_engine.results import (
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
    TargetSignal,
)
from classification_engine.scoring import MatrixScorer, PrimaryTargetAggregator

REVIEW_MATRIX = {
    "A": {"A": 1, "B": 0.6, "C": 0.4},
    "B": {"A": 0, "B": 1, "C": 0.5},
    "C": {"A": 0, "B": 0.5, "C": 1},
}


def _build_report_from_pairs(
    pairs: Sequence[tuple[str, str, str | None, PredictionStatus]],
    *,
    target: ClassificationTarget,
    policy: EvaluationPolicy | None = None,
    run_id: str = "run-1",
    candidate_id: str = "0",
    dataset_version: str | None = "v1",
    split: str = "test",
    keep_records: bool = True,
) -> tuple[EvaluationDataset, EvaluationReport, tuple[PredictionRecord, ...]]:
    evaluator = SampleEvaluator((target,), policy)
    examples = tuple(
        dspy.Example(sample_id=sid, review=f"r-{sid}", label=g).with_inputs("review")
        for sid, g, _p, _st in pairs
    )
    dataset = EvaluationDataset(examples=examples, split=split, version=dataset_version)
    acc = EvaluationAccumulator((target,))
    records: list[PredictionRecord] = []
    for ex, (_sid, _g, p, st) in zip(examples, pairs, strict=True):
        pred = None if p is None else dspy.Prediction(label=p)
        rec = evaluator.evaluate(ex, pred, status=st, candidate_id=candidate_id)
        acc.add(rec)
        records.append(rec)

    rec_tuple = tuple(records)
    stats = acc.finalize(records=rec_tuple if keep_records else None)
    custom = {
        m.name: m.compute(stats)
        for m in (policy.additional_metrics if policy is not None else ())
    }
    report = EvaluationReport(
        run_id=run_id,
        search_run_id=None,
        candidate_id=candidate_id,
        prediction_source="replay",
        dataset_version=dataset_version,
        split=split,
        total_count=stats.total_count,
        valid_count=stats.valid_count,
        invalid_count=stats.invalid_count,
        valid_output_rate=stats.valid_output_rate,
        mean_score=stats.mean_score,
        exact_match_accuracy=stats.exact_match_accuracy,
        targets=stats.targets,
        custom_metrics=custom,
        runtime_statistics=RuntimeStatistics(),
        records=rec_tuple if keep_records else None,
    )
    return dataset, report, rec_tuple


def test_six_sample_report_metrics_and_gepa_objective_aggregation() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    policy = EvaluationPolicy(
        scorers={target.name: MatrixScorer(REVIEW_MATRIX)},
        objectives=(
            BusinessUtility(),
            Accuracy(target),
            Precision(target, "A"),
            Recall(target, "A"),
            ValidOutputRate(),
        ),
        additional_metrics=(F1(target, "A"), MacroF1(target)),
    )
    pairs = [
        ("r1", "A", "A", PredictionStatus.VALID),
        ("r2", "A", "B", PredictionStatus.VALID),
        ("r3", "A", None, PredictionStatus.INVALID_OUTPUT),
        ("r4", "B", "A", PredictionStatus.VALID),
        ("r5", "C", "C", PredictionStatus.VALID),
        ("r6", "C", "B", PredictionStatus.VALID),
    ]
    _ds, report, records = _build_report_from_pairs(pairs, target=target, policy=policy)

    assert report.total_count == 6
    assert report.valid_count == 5
    assert report.invalid_count == 1
    assert math.isclose(report.valid_output_rate, 5 / 6)
    assert math.isclose(report.exact_match_accuracy, 2 / 6)
    assert math.isclose(report.mean_score, 3.1 / 6)

    tm = report.targets["completeness"]
    assert math.isclose(tm.accuracy, 2 / 6)
    assert math.isclose(tm.mean_score, 3.1 / 6)
    assert tm.macro_f1 is not None and math.isclose(tm.macro_f1, 16 / 45)
    assert dict(tm.invalid_by_gold) == {"A": 1, "B": 0, "C": 0}
    assert sum(tm.invalid_by_gold.values()) == report.invalid_count

    la = tm.label_metrics["A"]
    assert (la.tp, la.fp, la.fn, la.support, la.predicted_count) == (1, 1, 2, 3, 2)
    assert la.precision == 0.5
    assert la.recall is not None and math.isclose(la.recall, 1 / 3)
    assert la.f1 is not None and math.isclose(la.f1, 2 / 5)

    lb = tm.label_metrics["B"]
    assert (lb.precision, lb.recall, lb.f1) == (0.0, 0.0, 0.0)

    lc = tm.label_metrics["C"]
    assert lc.precision == 1.0
    assert lc.recall == 0.5
    assert lc.f1 is not None and math.isclose(lc.f1, 2 / 3)

    assert report.custom_metrics["f1:completeness:A"] is not None
    assert math.isclose(report.custom_metrics["f1:completeness:A"], 2 / 5)
    assert report.custom_metrics["macro_f1:completeness"] is not None
    assert math.isclose(report.custom_metrics["macro_f1:completeness"], 16 / 45)

    evaluator = SampleEvaluator((target,), policy)
    rows = {i: evaluator.objectives(rec) for i, rec in enumerate(records)}
    assert "precision:completeness:A" not in rows[1]
    assert "precision:completeness:A" not in rows[2]
    assert rows[2]["recall:completeness:A"] == 0.0
    assert "recall:completeness:A" not in rows[3]

    aggregated = GEPAState._aggregate_objective_scores(rows)
    assert math.isclose(aggregated["business_utility"], 3.1 / 6)
    assert math.isclose(aggregated["accuracy:completeness"], 2 / 6)
    assert math.isclose(aggregated["precision:completeness:A"], 1 / 2)
    assert math.isclose(aggregated["recall:completeness:A"], 1 / 3)
    assert math.isclose(aggregated["valid_output_rate"], 5 / 6)


def test_zero_denominator_and_macro_f1_undefined_rules() -> None:
    target = ClassificationTarget("t", ("A", "B", "C"))

    # A: support=2, predicted=0 -> P=None, R=0, F1=0
    # B: support=0, predicted=2 -> P=0, R=None, F1=0
    # C: support=0, predicted=0 -> P=None, R=None, F1=None
    pairs = [
        ("r1", "A", "B", PredictionStatus.VALID),
        ("r2", "A", "B", PredictionStatus.VALID),
    ]
    _ds, report, _recs = _build_report_from_pairs(pairs, target=target)
    tm = report.targets["t"]
    assert tm.macro_f1 is None

    la = tm.label_metrics["A"]
    assert (la.support, la.predicted_count, la.precision, la.recall, la.f1) == (2, 0, None, 0.0, 0.0)

    lb = tm.label_metrics["B"]
    assert (lb.support, lb.predicted_count, lb.precision, lb.recall, lb.f1) == (0, 2, 0.0, None, 0.0)

    lc = tm.label_metrics["C"]
    assert (lc.support, lc.predicted_count, lc.precision, lc.recall, lc.f1) == (0, 0, None, None, None)


def test_exhaustive_1728_three_sample_combinations_match_contributions_and_report() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    labels = target.labels
    outcomes = labels + (None,)

    objectives = tuple(
        m
        for lbl in labels
        for m in (Precision(target, lbl), Recall(target, lbl))
    )
    evaluator = SampleEvaluator((target,), EvaluationPolicy(objectives=objectives))

    count = 0
    for triple in product(product(labels, outcomes), repeat=3):
        acc = EvaluationAccumulator((target,))
        contrib_buckets: dict[str, list[float]] = {m.name: [] for m in objectives}

        for idx, (g, p) in enumerate(triple):
            ex = dspy.Example(sample_id=f"s{idx}", label=g)
            pred = None if p is None else dspy.Prediction(label=p)
            status = PredictionStatus.VALID if p is not None else PredictionStatus.INVALID_OUTPUT
            rec = evaluator.evaluate(ex, pred, status=status)
            acc.add(rec)
            for k, v in evaluator.objectives(rec).items():
                contrib_buckets[k].append(v)

        stats = acc.finalize()
        for metric in objectives:
            from_report = metric.compute(stats)
            bucket = contrib_buckets[metric.name]
            from_contrib = mean(bucket) if bucket else None
            if from_report is None:
                assert from_contrib is None, (triple, metric.name)
            else:
                assert from_contrib is not None and math.isclose(from_report, from_contrib), (
                    triple,
                    metric.name,
                    from_report,
                    from_contrib,
                )
        count += 1

    assert count == 1728


def test_business_label_named_invalid_never_collides_with_invalid_status() -> None:
    target = ClassificationTarget("status_cls", ("VALID", "INVALID"))
    pairs = [
        ("r1", "VALID", "INVALID", PredictionStatus.VALID),
        ("r2", "VALID", None, PredictionStatus.FORMAT_ERROR),
    ]
    _ds, report, _recs = _build_report_from_pairs(pairs, target=target)
    tm = report.targets["status_cls"]
    assert tm.confusion_matrix["VALID"]["INVALID"] == 1
    assert tm.invalid_by_gold["VALID"] == 1
    assert tm.label_metrics["VALID"].support == 2
    assert tm.label_metrics["INVALID"].predicted_count == 1
    assert report.invalid_count == 1


def test_f1_and_macro_f1_rejected_as_objectives_and_custom_metrics_supported() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))
    assert isinstance(Precision(target, "A"), ObjectiveMetric)
    assert isinstance(F1(target, "A"), EvaluationMetric)
    assert not isinstance(F1(target, "A"), ObjectiveMetric)
    assert isinstance(MacroF1(target), EvaluationMetric)
    assert not isinstance(MacroF1(target), ObjectiveMetric)

    with pytest.raises(TypeError, match="ObjectiveMetric"):
        SampleEvaluator((target,), EvaluationPolicy(objectives=(F1(target, "A"),)))

    with pytest.raises(TypeError, match="ObjectiveMetric"):
        SampleEvaluator((target,), EvaluationPolicy(objectives=(MacroF1(target),)))

    class SpecificityA:
        @property
        def name(self) -> str:
            return "specificity:completeness:A"

        def contribution(self, context: ObjectiveContext) -> float | None:
            assert context.record is not None
            if context.record.gold["completeness"] == "A":
                return None
            if not context.scoring_result.valid:
                return 0.0
            return 1.0 if context.record.predicted["completeness"] != "A" else 0.0

        def compute(self, statistics: EvaluationStatistics) -> float | None:
            tm = statistics.targets["completeness"]
            neg_total = tm.label_metrics["B"].support
            if neg_total == 0:
                return None
            tn = tm.confusion_matrix["B"]["B"]
            return tn / neg_total

    spec = SpecificityA()
    evaluator = SampleEvaluator(
        (target,), EvaluationPolicy(objectives=(spec,), additional_metrics=(spec,))
    )
    r1 = evaluator.evaluate(dspy.Example(sample_id="s1", label="A"), dspy.Prediction(label="A"))
    r2 = evaluator.evaluate(dspy.Example(sample_id="s2", label="B"), dspy.Prediction(label="A"))
    r3 = evaluator.evaluate(dspy.Example(sample_id="s3", label="B"), dspy.Prediction(label="B"))
    assert evaluator.objectives(r1) == {}
    assert evaluator.objectives(r2) == {"specificity:completeness:A": 0.0}
    assert evaluator.objectives(r3) == {"specificity:completeness:A": 1.0}


def test_multitarget_objectives_and_exact_match_accuracy() -> None:
    lang = ClassificationTarget("language", ("zh", "en"), "lang", "lang")
    comp = ClassificationTarget("completeness", ("A", "B"), "comp", "comp")
    policy = EvaluationPolicy(
        aggregator=PrimaryTargetAggregator("completeness"),
        objectives=(
            Accuracy(comp),
            Precision(comp, "A"),
            Recall(comp, "A"),
            ValidOutputRate(),
        ),
    )
    evaluator = SampleEvaluator((lang, comp), policy)

    # r1: both right -> exact match
    # r2: lang wrong, comp right -> VALID, comp accurate, NOT exact match
    # r3: lang missing, comp="A" -> INVALID overall, comp gets 0 and invalid_by_gold+=1
    r1 = evaluator.evaluate(
        dspy.Example(sample_id="r1", lang="zh", comp="A"),
        dspy.Prediction(lang="zh", comp="A"),
    )
    r2 = evaluator.evaluate(
        dspy.Example(sample_id="r2", lang="zh", comp="A"),
        dspy.Prediction(lang="en", comp="A"),
    )
    r3 = evaluator.evaluate(
        dspy.Example(sample_id="r3", lang="zh", comp="A"),
        dspy.Prediction(comp="A"),
    )

    assert evaluator.objectives(r3) == {
        "accuracy:completeness": 0.0,
        "recall:completeness:A": 0.0,
        "valid_output_rate": 0.0,
    }

    acc = EvaluationAccumulator((lang, comp))
    acc.update((r1, r2, r3))
    stats = acc.finalize()
    assert stats.total_count == 3
    assert stats.valid_count == 2
    assert stats.invalid_count == 1
    assert math.isclose(stats.exact_match_accuracy, 1 / 3)
    assert math.isclose(stats.targets["completeness"].accuracy, 2 / 3)
    assert math.isclose(stats.targets["language"].accuracy, 1 / 3)
    assert sum(stats.targets["language"].invalid_by_gold.values()) == 1
    assert sum(stats.targets["completeness"].invalid_by_gold.values()) == 1


def test_compare_reports_alignment_deltas_and_rejections() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    policy = EvaluationPolicy(
        scorers={target.name: MatrixScorer(REVIEW_MATRIX)},
        additional_metrics=(MacroF1(target),),
    )

    # r1: both correct (A->A vs A->A)
    # r2: fixed (B->A vs B->B)
    # r3: regressed (C->C vs C->B)
    # r4: both wrong (A->B vs A->C) -> different scores!
    base_pairs = [
        ("r1", "A", "A", PredictionStatus.VALID),
        ("r2", "B", "A", PredictionStatus.VALID),
        ("r3", "C", "C", PredictionStatus.VALID),
        ("r4", "A", "B", PredictionStatus.VALID),
    ]
    cand_pairs = [
        ("r1", "A", "A", PredictionStatus.VALID),
        ("r2", "B", "B", PredictionStatus.VALID),
        ("r3", "C", "B", PredictionStatus.VALID),
        ("r4", "A", "C", PredictionStatus.VALID),
    ]
    ds, base_report, base_recs = _build_report_from_pairs(
        base_pairs, target=target, policy=policy, run_id="run-base", candidate_id="0"
    )
    _ds2, cand_report, cand_recs = _build_report_from_pairs(
        cand_pairs, target=target, policy=policy, run_id="run-cand", candidate_id="2"
    )

    cmp_in_memory = compare_reports(base_report, cand_report, dataset=ds)
    assert cmp_in_memory.baseline == ("run-base", "0")
    assert cmp_in_memory.candidate == ("run-cand", "2")
    assert (
        cmp_in_memory.both_correct,
        cmp_in_memory.fixed,
        cmp_in_memory.regressed,
        cmp_in_memory.both_wrong,
    ) == (1, 1, 1, 1)
    assert math.isclose(
        cmp_in_memory.mean_score_delta,
        cand_report.mean_score - base_report.mean_score,
    )
    assert cmp_in_memory.metric_deltas[("targets", "completeness", "A", "recall")] == 0.0
    assert cmp_in_memory.metric_deltas[("targets", "completeness", "B", "recall")] == 1.0
    assert cmp_in_memory.metric_deltas[("targets", "completeness", "C", "recall")] == -1.0
    assert cmp_in_memory.metric_deltas[("targets", "completeness", "C", "precision")] == -1.0

    # When one side leaves a metric undefined (None), delta must also be None
    class NullableMetric:
        @property
        def name(self) -> str:
            return "nullable_metric"

        def compute(self, statistics: EvaluationStatistics) -> float | None:
            return statistics.targets["completeness"].label_metrics["C"].precision

    null_policy = EvaluationPolicy(additional_metrics=(NullableMetric(),))
    no_c_pairs = [
        ("r1", "A", "A", PredictionStatus.VALID),
        ("r2", "B", "B", PredictionStatus.VALID),
        ("r3", "C", "B", PredictionStatus.VALID),
        ("r4", "A", "B", PredictionStatus.VALID),
    ]
    ds_n, base_n, _ = _build_report_from_pairs(
        base_pairs, target=target, policy=null_policy, run_id="rn-1", candidate_id="0"
    )
    _, cand_n, _ = _build_report_from_pairs(
        no_c_pairs, target=target, policy=null_policy, run_id="rn-2", candidate_id="1"
    )
    cmp_null = compare_reports(base_n, cand_n, dataset=ds_n)
    assert cmp_null.metric_deltas[("targets", "completeness", "C", "precision")] is None
    assert cmp_null.metric_deltas[("custom_metrics", "nullable_metric")] is None

    # External records (shuffled order, report.records=None)
    base_ext = replace(base_report, records=None)
    cand_ext = replace(cand_report, records=None)
    cmp_ext = compare_reports(
        base_ext,
        cand_ext,
        dataset=ds,
        baseline_records=reversed(base_recs),
        candidate_records=reversed(cand_recs),
    )
    assert cmp_ext == cmp_in_memory

    with pytest.raises(ValueError, match="records are required"):
        compare_reports(base_ext, cand_ext, dataset=ds)

    with pytest.raises(ValueError, match="dataset_version"):
        compare_reports(replace(base_report, dataset_version="v2"), cand_report, dataset=ds)

    with pytest.raises(ValueError, match="split mismatch"):
        compare_reports(replace(base_report, split="validation"), cand_report, dataset=ds)

    with pytest.raises(ValueError, match="coverage"):
        compare_reports(base_ext, cand_ext, dataset=ds, baseline_records=base_recs[:-1], candidate_records=cand_recs)

    with pytest.raises(ValueError, match="duplicate"):
        compare_reports(
            base_ext,
            cand_ext,
            dataset=ds,
            baseline_records=base_recs[:-1] + (base_recs[0],),
            candidate_records=cand_recs,
        )

    wrong_cid = (replace(cand_recs[0], candidate_id="99"),) + cand_recs[1:]
    with pytest.raises(ValueError, match="candidate_id"):
        compare_reports(
            base_ext, cand_ext, dataset=ds, baseline_records=base_recs, candidate_records=wrong_cid
        )

    tampered = replace(cand_report, mean_score=0.9999)
    with pytest.raises(ValueError, match="mean_score does not match"):
        compare_reports(base_report, tampered, dataset=ds)


def test_multitarget_compare_reports_uses_exact_match_not_positive_score() -> None:
    lang = ClassificationTarget("language", ("zh", "en"), "lang", "lang")
    comp = ClassificationTarget("completeness", ("A", "B"), "comp", "comp")
    policy = EvaluationPolicy(aggregator=PrimaryTargetAggregator("completeness"))
    evaluator = SampleEvaluator((lang, comp), policy)

    examples = (
        dspy.Example(sample_id="r1", lang="zh", comp="A"),
        dspy.Example(sample_id="r2", lang="zh", comp="A"),
    )
    dataset = EvaluationDataset(examples=examples, split="test", version="mt-v1")

    def make_report(run_id: str, cid: str, preds: list[tuple[str, str]]) -> EvaluationReport:
        acc = EvaluationAccumulator((lang, comp))
        recs = []
        for ex, (pl, pc) in zip(examples, preds, strict=True):
            rec = evaluator.evaluate(ex, dspy.Prediction(lang=pl, comp=pc), candidate_id=cid)
            acc.add(rec)
            recs.append(rec)
        rec_t = tuple(recs)
        stats = acc.finalize(records=rec_t)
        return EvaluationReport(
            run_id=run_id,
            search_run_id=None,
            candidate_id=cid,
            prediction_source="program",
            dataset_version="mt-v1",
            split="test",
            total_count=stats.total_count,
            valid_count=stats.valid_count,
            invalid_count=stats.invalid_count,
            valid_output_rate=stats.valid_output_rate,
            mean_score=stats.mean_score,
            exact_match_accuracy=stats.exact_match_accuracy,
            targets=stats.targets,
            custom_metrics={},
            runtime_statistics=RuntimeStatistics(),
            records=rec_t,
        )

    # r1: baseline has comp=A (score=1.0) but lang=en (wrong!) -> NOT exact match; candidate fixes lang -> fixed!
    # r2: both exact match -> both_correct!
    base = make_report("r-base", "0", [("en", "A"), ("zh", "A")])
    cand = make_report("r-cand", "1", [("zh", "A"), ("zh", "A")])
    assert base.mean_score == 1.0 and cand.mean_score == 1.0
    cmp = compare_reports(base, cand, dataset=dataset, targets=(lang, comp))
    assert (cmp.both_correct, cmp.fixed, cmp.regressed, cmp.both_wrong) == (1, 1, 0, 0)
    assert cmp.mean_score_delta == 0.0


def test_policy_validation_and_bad_objective_contributions() -> None:
    target = ClassificationTarget("completeness", ("A", "B"))

    with pytest.raises(ValueError, match="unknown targets"):
        SampleEvaluator((target,), EvaluationPolicy(scorers={"other": lambda _c: 1.0}))

    with pytest.raises(ValueError, match="duplicate objective name"):
        SampleEvaluator(
            (target,),
            EvaluationPolicy(objectives=(Precision(target, "A"), Precision(target, "A"))),
        )

    with pytest.raises(ValueError, match="duplicate additional metric name"):
        SampleEvaluator(
            (target,),
            EvaluationPolicy(additional_metrics=(MacroF1(target), MacroF1(target))),
        )

    with pytest.raises(ValueError, match="unknown target"):
        SampleEvaluator((target,), EvaluationPolicy(objectives=(Precision("other", "A"),)))

    with pytest.raises(ValueError, match="not in target"):
        SampleEvaluator((target,), EvaluationPolicy(objectives=(Recall("completeness", "Z"),)))

    class BadObjective:
        def __init__(self, value: object) -> None:
            self._value = value

        @property
        def name(self) -> str:
            return "bad_obj"

        def contribution(self, context: ObjectiveContext) -> object:
            return self._value

        def compute(self, statistics: EvaluationStatistics) -> float | None:
            return 0.0

    for bad_val in (float("nan"), float("inf"), -0.1, 1.1, True):
        ev = SampleEvaluator((target,), EvaluationPolicy(objectives=(BadObjective(bad_val),)))
        rec = ev.evaluate(dspy.Example(sample_id="s1", label="A"), dspy.Prediction(label="A"))
        with pytest.raises((ValueError, TypeError), match="bad_obj"):
            ev.objectives(rec)


def test_compare_reports_requires_explicit_targets_when_gold_unresolved() -> None:
    custom = ClassificationTarget("completeness", ("A", "B"), gold_field="truth_code", prediction_field="pred_code")
    evaluator = SampleEvaluator((custom,))
    examples = (
        dspy.Example(sample_id="s1", truth_code="A"),
        dspy.Example(sample_id="s2", truth_code="B"),
    )
    ds = EvaluationDataset(examples=examples, split="test", version="v1")

    def build(run_id: str, cid: str, preds: tuple[str, str]) -> EvaluationReport:
        acc = EvaluationAccumulator((custom,))
        recs = tuple(
            evaluator.evaluate(ex, dspy.Prediction(pred_code=p), candidate_id=cid)
            for ex, p in zip(examples, preds, strict=True)
        )
        acc.update(recs)
        stats = acc.finalize(records=recs)
        return EvaluationReport(
            run_id=run_id,
            search_run_id=None,
            candidate_id=cid,
            prediction_source="replay",
            dataset_version="v1",
            split="test",
            total_count=stats.total_count,
            valid_count=stats.valid_count,
            invalid_count=stats.invalid_count,
            valid_output_rate=stats.valid_output_rate,
            mean_score=stats.mean_score,
            exact_match_accuracy=stats.exact_match_accuracy,
            targets=stats.targets,
            custom_metrics={},
            runtime_statistics=RuntimeStatistics(),
            records=recs,
            records_digest=acc.records_digest(),
        )

    base = build("r1", "0", ("A", "A"))
    cand = build("r2", "1", ("A", "B"))

    with pytest.raises(ValueError, match="pass explicit targets"):
        compare_reports(base, cand, dataset=ds)

    cmp = compare_reports(base, cand, dataset=ds, targets=(custom,))
    assert (cmp.both_correct, cmp.fixed, cmp.regressed, cmp.both_wrong) == (1, 1, 0, 0)

    # Multi-target with custom gold_fields also refuses to skip
    lang = ClassificationTarget("language", ("zh", "en"), "lang_gt", "lang")
    comp = ClassificationTarget("completeness", ("A", "B"), "comp_gt", "comp")
    mt_ev = SampleEvaluator((lang, comp), EvaluationPolicy(aggregator=PrimaryTargetAggregator("completeness")))
    mt_ex = (dspy.Example(sample_id="s1", lang_gt="zh", comp_gt="A"),)
    mt_ds = EvaluationDataset(examples=mt_ex, split="test", version="v1")
    mt_rec = mt_ev.evaluate(mt_ex[0], dspy.Prediction(lang="zh", comp="A"))
    mt_acc = EvaluationAccumulator((lang, comp))
    mt_acc.add(mt_rec)
    mt_stats = mt_acc.finalize(records=(mt_rec,))
    mt_rep = EvaluationReport(
        run_id="mt1",
        search_run_id=None,
        candidate_id="0",
        prediction_source="replay",
        dataset_version="v1",
        split="test",
        total_count=mt_stats.total_count,
        valid_count=mt_stats.valid_count,
        invalid_count=mt_stats.invalid_count,
        valid_output_rate=mt_stats.valid_output_rate,
        mean_score=mt_stats.mean_score,
        exact_match_accuracy=mt_stats.exact_match_accuracy,
        targets=mt_stats.targets,
        custom_metrics={},
        runtime_statistics=RuntimeStatistics(),
        records=(mt_rec,),
        records_digest=mt_acc.records_digest(),
    )
    with pytest.raises(ValueError, match="pass explicit targets"):
        compare_reports(mt_rep, mt_rep, dataset=mt_ds)
    assert compare_reports(mt_rep, mt_rep, dataset=mt_ds, targets=(lang, comp)).both_correct == 1


def test_records_digest_order_independent_includes_signals_and_checked_by_compare_reports() -> None:
    target = ClassificationTarget("completeness", ("A", "B", "C"))
    evaluator = SampleEvaluator((target,))
    e1 = dspy.Example(sample_id="s1", label="A")
    e2 = dspy.Example(sample_id="s2", label="B")
    ds = EvaluationDataset(examples=(e1, e2), split="test", version="v1")

    sig1 = {"completeness": TargetSignal(profile_id="p1", probabilities={"A": 0.7, "B": 0.2, "C": 0.1}, confidence=0.7)}
    sig1_alt = {"completeness": TargetSignal(profile_id="p1", probabilities={"A": 0.6, "B": 0.3, "C": 0.1}, confidence=0.7)}
    r1 = evaluator.evaluate(e1, dspy.Prediction(label="A", rationale="ok"), signals=sig1)
    r1_alt = evaluator.evaluate(e1, dspy.Prediction(label="A", rationale="ok"), signals=sig1_alt)
    r2 = evaluator.evaluate(e2, dspy.Prediction(label="B"))

    d_forward = records_digest((r1, r2))
    d_reverse = records_digest((r2, r1))
    d_altered_signal = records_digest((r1_alt, r2))

    assert len(d_forward) == 64
    assert d_forward == d_reverse
    assert d_forward != d_altered_signal

    with pytest.raises(ValueError, match="duplicate sample_id"):
        records_digest((r1, r1))

    acc = EvaluationAccumulator((target,))
    acc.update((r1, r2))
    stats = acc.finalize(records=None)
    assert acc.records_digest() == d_forward

    report = EvaluationReport(
        run_id="r1",
        search_run_id=None,
        candidate_id="0",
        prediction_source="replay",
        dataset_version="v1",
        split="test",
        total_count=stats.total_count,
        valid_count=stats.valid_count,
        invalid_count=stats.invalid_count,
        valid_output_rate=stats.valid_output_rate,
        mean_score=stats.mean_score,
        exact_match_accuracy=stats.exact_match_accuracy,
        targets=stats.targets,
        custom_metrics={},
        runtime_statistics=RuntimeStatistics(),
        records=None,
        records_digest=d_forward,
    )

    # Matching records (even reversed) pass digest check
    assert compare_reports(
        report, report, dataset=ds, baseline_records=(r2, r1), candidate_records=(r1, r2)
    ).both_correct == 2

    # Tampered signal (same gold/pred/scores!) rejected via records_digest
    with pytest.raises(ValueError, match="records_digest mismatch"):
        compare_reports(
            report, report, dataset=ds, baseline_records=(r1, r2), candidate_records=(r1_alt, r2)
        )
