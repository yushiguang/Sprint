"""Unit tests for offline dataset diagnostics."""

from __future__ import annotations

import random
from dataclasses import replace
from math import isclose, log
from typing import Any

import dspy
import pytest

from sprint.engine import metrics as metrics_mod
from sprint.engine._contracts import ClassificationTarget, EvaluationDataset
from sprint.engine.data import ContrastGroup, ContrastLibrary
from sprint.engine.diagnostics import (
    CollectionRequestKind,
    DiagnosticPolicy,
    EvidenceSource,
    ReviewReason,
    compute_margin_from_logprobs,
    compute_margin_from_probabilities,
    diagnose_dataset,
)
from sprint.engine.metrics import EvaluationAccumulator, EvaluationReport
from sprint.engine.results import (
    PredictionRecord,
    PredictionStatus,
    RuntimeStatistics,
    TargetSignal,
)
from sprint.engine.sample_sets import TrustStatus

TARGET = ClassificationTarget(name="completeness", labels=("A", "B", "C"))


def _ex(
    sample_id: str,
    *,
    review: str = "r",
    synopsis: str = "s",
    label: str = "B",
    entity_ids: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
    with_inputs: bool = True,
    **extra: Any,
) -> dspy.Example:
    fields: dict[str, Any] = {
        "sample_id": sample_id,
        "entity_ids": entity_ids or {"review_id": sample_id},
        "review": review,
        "synopsis": synopsis,
        "label": label,
    }
    if metadata is not None:
        fields["metadata"] = metadata
    fields.update(extra)
    example = dspy.Example(**fields)
    if with_inputs:
        example = example.with_inputs("review", "synopsis")
    return example


def _rec(
    candidate_id: str,
    sample_id: str,
    gold: dict[str, str],
    predicted: dict[str, str | None],
    *,
    status: PredictionStatus = PredictionStatus.VALID,
    signals: dict[str, TargetSignal] | None = None,
) -> PredictionRecord:
    is_valid = status == PredictionStatus.VALID
    return PredictionRecord(
        candidate_id=candidate_id,
        sample_id=sample_id,
        entity_ids={"review_id": sample_id},
        gold=gold,
        predicted=predicted,
        status=status,
        score=1.0 if (is_valid and gold == predicted) else 0.0,
        target_scores={
            k: (1.0 if (is_valid and predicted.get(k) == v) else 0.0) for k, v in gold.items()
        },
        signals=signals,
    )


def _report(
    run_id: str,
    candidate_id: str,
    records: list[PredictionRecord],
    *,
    dataset_version: str | None = "v1",
    split: str = "development",
    targets: tuple[ClassificationTarget, ...] = (TARGET,),
    external: bool = False,
) -> EvaluationReport:
    acc = EvaluationAccumulator(targets)
    acc.update(records)
    stats = acc.finalize(records=None if external else tuple(records))
    return EvaluationReport(
        run_id=run_id,
        search_run_id=None,
        candidate_id=candidate_id,
        prediction_source="program",
        dataset_version=dataset_version,
        split=split,
        total_count=stats.total_count,
        valid_count=stats.valid_count,
        invalid_count=stats.invalid_count,
        valid_output_rate=stats.valid_output_rate,
        mean_score=stats.mean_score,
        exact_match_accuracy=stats.exact_match_accuracy,
        targets=stats.targets,
        custom_metrics={},
        runtime_statistics=RuntimeStatistics(),
        records=None if external else tuple(records),
        records_digest=metrics_mod.records_digest(records) if external else None,
    )


def test_margin_helpers_match_documented_offline_experiment() -> None:
    labels = ("A", "B", "C")
    near = compute_margin_from_logprobs(dict(zip(labels, map(log, (0.51, 0.47, 0.02)))), labels)
    far = compute_margin_from_logprobs(dict(zip(labels, map(log, (0.51, 0.25, 0.24)))), labels)
    assert near is not None and isclose(near, 0.04, abs_tol=1e-9)
    assert far is not None and isclose(far, 0.26, abs_tol=1e-9)
    assert compute_margin_from_logprobs({"A": log(0.51), "B": log(0.47)}, labels) is None
    assert compute_margin_from_logprobs({"A": 0.1, "B": -1.0, "C": -1.0}, labels) is None

    prob_res = compute_margin_from_probabilities({"A": 0.51, "B": 0.47, "C": 0.02}, labels)
    assert prob_res is not None
    gap, top2 = prob_res
    assert isclose(gap, 0.04, abs_tol=1e-9)
    assert top2 == ("A", "B")
    assert compute_margin_from_probabilities({"A": 0.5, "B": 0.2, "C": 0.1}, labels) is None


def test_policy_validation() -> None:
    with pytest.raises(ValueError, match="min_sources"):
        DiagnosticPolicy(version="p1", min_sources=1)
    with pytest.raises(ValueError, match="review_limit"):
        DiagnosticPolicy(version="p1", review_limit=0)
    with pytest.raises(ValueError, match="min_confusions"):
        DiagnosticPolicy(version="p1", min_confusions=0)
    with pytest.raises(ValueError, match="duplicate unordered"):
        DiagnosticPolicy(
            version="p1",
            min_contrasts={
                ("completeness", "B", "C", "tag"): 1,
                ("completeness", "C", "B", "tag"): 2,
            },
        )
    with pytest.raises(ValueError, match="max_margin"):
        DiagnosticPolicy(version="p1", max_margin={("completeness", "prof"): 1.5})


def test_gold_only_conflict_uses_shared_normalization_and_reports_unavailable() -> None:
    dataset = EvaluationDataset(
        examples=(
            _ex("s1", review="same", synopsis="one", label="B"),
            _ex("s2", review=" same ", synopsis="one\r\n", label="C"),
            _ex("s3", review="same", synopsis="two", label="C"),
        ),
        split="development",
        version="dev-v1",
    )
    policy = DiagnosticPolicy(
        version="p1",
        min_support={("completeness", "A"): 2},
        min_contrasts={("completeness", "B", "C", "唯一指代"): 2},
    )
    report = diagnose_dataset(dataset=dataset, targets=(TARGET,), policy=policy)

    assert len(report.review_items) == 2
    assert {item.sample_id for item in report.review_items} == {"s1", "s2"}
    for item in report.review_items:
        assert item.priority == 1
        assert item.reasons == (ReviewReason.CONFLICT.value,)
        assert item.conflict_sample_ids == ("s1", "s2")
        assert item.conflict_group_id is not None

    assert report.review_counts_by_priority == {1: 2, 2: 0, 3: 0}
    assert report.output_issues == ()
    assert any("source_disagreement" in msg for msg in report.unavailable_checks)
    assert any("confusion_analysis" in msg for msg in report.unavailable_checks)
    assert any("contrast_gaps" in msg for msg in report.unavailable_checks)

    kinds = [req.kind for req in report.collection_requests]
    assert kinds == [CollectionRequestKind.SUPPORT_GAP]
    assert report.collection_requests[0].suggested_count == 2
    assert report.collection_requests[0].unit == "samples"

    assert report.sample_sets.counts == {("completeness", "SUSPECTED_LABEL"): 2}
    assert report.sample_sets.unique_samples == 2


def test_missing_inputs_not_grouped_and_verified_fingerprint_works() -> None:
    dataset = EvaluationDataset(
        examples=(
            _ex("m1", label="A", with_inputs=False),
            _ex("m2", label="B", with_inputs=False),
            _ex("f1", label="B", with_inputs=False, metadata={"input_fingerprint": "fp-1"}),
            _ex("f2", label="C", with_inputs=False, metadata={"input_fingerprint": "fp-1"}),
        ),
        split="train",
        version="v1",
    )
    report = diagnose_dataset(dataset=dataset, targets=(TARGET,), policy=DiagnosticPolicy("p1"))

    assert {item.sample_id for item in report.review_items} == {"f1", "f2"}
    assert report.sample_sets.coverage[("completeness", "same_input_conflict")] == (2, 2)
    assert any("same_input_conflict" in msg for msg in report.unavailable_checks)


def test_rejects_blind_and_heldout_splits_and_bad_versions() -> None:
    ex = (_ex("s1", label="A"),)
    policy = DiagnosticPolicy("p1")
    for bad_split in ("validation", "test", "blind"):
        with pytest.raises(ValueError, match="split"):
            diagnose_dataset(
                dataset=EvaluationDataset(ex, bad_split, "v1"),
                targets=(TARGET,),
                policy=policy,
            )
    with pytest.raises(ValueError, match="dataset.version"):
        diagnose_dataset(
            dataset=EvaluationDataset(ex, "development", None),
            targets=(TARGET,),
            policy=policy,
        )


def test_source_alignment_and_summary_recomputation_rejections() -> None:
    dataset = EvaluationDataset(
        examples=(_ex("s1", label="A"), _ex("s2", label="B")),
        split="development",
        version="v1",
    )
    policy = DiagnosticPolicy("p1")
    r1 = _rec("c1", "s1", {"completeness": "A"}, {"completeness": "A"})
    r2 = _rec("c1", "s2", {"completeness": "B"}, {"completeness": "B"})
    good = _report("run1", "c1", [r1, r2])

    # Non-EvaluationReport rejected
    with pytest.raises(TypeError, match="EvaluationReport"):
        EvidenceSource(report=object(), family_id="f1")  # type: ignore[arg-type]

    # Duplicate report
    with pytest.raises(ValueError, match="duplicate evidence report"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            policy,
            sources=(EvidenceSource(good, "f1"), EvidenceSource(good, "f2")),
            reference=("run1", "c1"),
        )

    # Wrong version
    bad_ver = _report("run1", "c1", [r1, r2], dataset_version="v2")
    with pytest.raises(ValueError, match="dataset_version"):
        diagnose_dataset(dataset, (TARGET,), policy, sources=(EvidenceSource(bad_ver, "f1"),))

    # Wrong split
    bad_split = _report("run1", "c1", [r1, r2], split="test")
    with pytest.raises(ValueError, match="split"):
        diagnose_dataset(dataset, (TARGET,), policy, sources=(EvidenceSource(bad_split, "f1"),))

    # External report without records
    ext = _report("run1", "c1", [r1, r2], external=True)
    with pytest.raises(ValueError, match="records=None"):
        diagnose_dataset(dataset, (TARGET,), policy, sources=(EvidenceSource(ext, "f1"),))

    # External records with tampered predictions failing core summary recomputation
    tampered_r2 = _rec("c1", "s2", {"completeness": "B"}, {"completeness": "C"})
    with pytest.raises(ValueError, match="records_digest mismatch"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            policy,
            sources=(EvidenceSource(ext, "f1", records=[r1, tampered_r2]),),
        )

    # Mixed candidate_id
    mixed = _rec("c2", "s2", {"completeness": "B"}, {"completeness": "B"})
    with pytest.raises(ValueError, match="records_digest mismatch"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            policy,
            sources=(EvidenceSource(ext, "f1", records=[r1, mixed]),),
        )

    # Gold mismatch
    bad_gold = _rec("c1", "s2", {"completeness": "C"}, {"completeness": "B"})
    bad_gold_rep = _report("run1", "c1", [r1, bad_gold])
    with pytest.raises(ValueError, match="gold mismatch"):
        diagnose_dataset(dataset, (TARGET,), policy, sources=(EvidenceSource(bad_gold_rep, "f1"),))

    # Multi-source without reference
    good2 = _report(
        "run2",
        "c2",
        [
            _rec("c2", "s1", {"completeness": "A"}, {"completeness": "A"}),
            _rec("c2", "s2", {"completeness": "B"}, {"completeness": "B"}),
        ],
    )
    with pytest.raises(ValueError, match="reference"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            policy,
            sources=(EvidenceSource(good, "f1"), EvidenceSource(good2, "f2")),
        )


def test_external_records_digest_rejects_swapped_records_across_runs() -> None:
    """Even when two runs have identical aggregate counts, records_digest rejects swapped records."""
    dataset = EvaluationDataset(
        examples=(
            _ex("s1", review="r1", synopsis="x", label="A"),
            _ex("s2", review="r2", synopsis="y", label="A"),
        ),
        split="development",
        version="v1",
    )
    # Run A gets s1 right and s2 wrong (A->B); Run B gets s1 wrong (A->B) and s2 right.
    # Both have identical aggregate accuracy, confusion_matrix, mean_score, valid_count!
    run_a_recs = [
        _rec("c1", "s1", {"completeness": "A"}, {"completeness": "A"}),
        _rec("c1", "s2", {"completeness": "A"}, {"completeness": "B"}),
    ]
    run_b_recs = [
        _rec("c1", "s1", {"completeness": "A"}, {"completeness": "B"}),
        _rec("c1", "s2", {"completeness": "A"}, {"completeness": "A"}),
    ]

    digested = _report("run-a", "c1", run_a_recs, external=True)
    with pytest.raises(ValueError, match="requires records_digest"):
        diagnose_dataset(
            dataset, (TARGET,), DiagnosticPolicy("p1"),
            sources=(EvidenceSource(replace(digested, records_digest=None), "f1", records=run_b_recs),),
        )

    # Matching records succeed
    ok = diagnose_dataset(
        dataset,
        (TARGET,),
        DiagnosticPolicy("p1"),
        sources=(EvidenceSource(digested, "f1", records=run_a_recs),),
    )
    assert [i.sample_id for i in ok.review_items] == ["s2"]

    # Swapped records from run-b are rejected by records_digest
    with pytest.raises(ValueError, match="records_digest mismatch"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            DiagnosticPolicy("p1"),
            sources=(EvidenceSource(digested, "f1", records=run_b_recs),),
        )


def test_family_voting_ranking_truncation_and_output_issues() -> None:
    dataset = EvaluationDataset(
        examples=(
            _ex("s1", review="dup", synopsis="syn", label="B"),
            _ex("s2", review="dup", synopsis="syn", label="C"),
            _ex("s3", review="r3", synopsis="s3", label="B"),
            _ex("s4", review="r4", synopsis="s4", label="B"),
            _ex("s5", review="r5", synopsis="s5", label="B"),
            _ex("s6", review="r6", synopsis="s6", label="A"),
        ),
        split="development",
        version="v1",
    )
    recs_f1_a = [
        _rec("c1", "s1", {"completeness": "B"}, {"completeness": "B"}),
        _rec("c1", "s2", {"completeness": "C"}, {"completeness": "C"}),
        _rec("c1", "s3", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c1", "s4", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c1", "s5", {"completeness": "B"}, {"completeness": "B"}),
        _rec("c1", "s6", {"completeness": "A"}, {"completeness": "A"}),
    ]
    recs_f1_b = [
        _rec("c2", "s1", {"completeness": "B"}, {"completeness": "B"}),
        _rec("c2", "s2", {"completeness": "C"}, {"completeness": "C"}),
        _rec("c2", "s3", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c2", "s4", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c2", "s5", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c2", "s6", {"completeness": "A"}, {"completeness": "A"}),
    ]
    recs_f2 = [
        _rec("c3", "s1", {"completeness": "B"}, {"completeness": "B"}),
        _rec("c3", "s2", {"completeness": "C"}, {"completeness": "C"}),
        _rec("c3", "s3", {"completeness": "B"}, {"completeness": "C"}),
        _rec(
            "c3",
            "s4",
            {"completeness": "B"},
            {"completeness": None},
            status=PredictionStatus.FORMAT_ERROR,
        ),
        _rec("c3", "s5", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c3", "s6", {"completeness": "A"}, {"completeness": "A"}),
    ]
    sources = (
        EvidenceSource(
            _report("r1", "c1", recs_f1_a),
            family_id="fam-a",
            seen_sample_ids=frozenset({"s3"}),
        ),
        EvidenceSource(_report("r1", "c2", recs_f1_b), family_id="fam-a"),
        EvidenceSource(_report("r2", "c3", recs_f2), family_id="fam-b"),
    )
    policy = DiagnosticPolicy(version="p1", review_limit=3, min_sources=2)
    report = diagnose_dataset(
        dataset=dataset,
        targets=(TARGET,),
        policy=policy,
        sources=sources,
        reference=("r1", "c1"),
    )

    assert report.review_counts_by_priority == {1: 2, 2: 1, 3: 2}
    assert [item.sample_id for item in report.review_items] == ["s1", "s2", "s3"]
    assert report.review_items[2].priority == 2
    assert report.review_items[2].supporting_family_count == 2
    assert any(v.seen_in_training for v in report.review_items[2].source_votes)

    assert len(report.output_issues) == 1
    assert report.output_issues[0].status == PredictionStatus.FORMAT_ERROR
    assert report.output_issues[0].sample_ids == ("s4",)

    assert report.sample_sets.counts == {
        ("completeness", "DISAGREEMENT"): 2,
        ("completeness", "SUSPECTED_LABEL"): 3,
    }
    assert report.sample_sets.unique_samples == 5


def test_memory_external_parity_and_order_shuffling() -> None:
    examples = [
        _ex("s1", review="r1", synopsis="x", label="B"),
        _ex("s2", review="r2", synopsis="x", label="B"),
        _ex("s3", review="r3", synopsis="x", label="C"),
    ]
    recs1 = [
        _rec("c1", "s1", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c1", "s2", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c1", "s3", {"completeness": "C"}, {"completeness": "C"}),
    ]
    recs2 = [
        _rec("c2", "s1", {"completeness": "B"}, {"completeness": "C"}),
        _rec("c2", "s2", {"completeness": "B"}, {"completeness": "B"}),
        _rec("c2", "s3", {"completeness": "C"}, {"completeness": "C"}),
    ]
    policy = DiagnosticPolicy(version="p1", min_confusions=2)

    mem_report = diagnose_dataset(
        EvaluationDataset(tuple(examples), "development", "v1"),
        (TARGET,),
        policy,
        sources=(
            EvidenceSource(_report("r1", "c1", recs1), "f1"),
            EvidenceSource(_report("r2", "c2", recs2), "f2"),
        ),
        reference=("r1", "c1"),
    )

    rng = random.Random(42)
    shuffled_examples = list(examples)
    shuffled_recs1 = list(recs1)
    shuffled_recs2 = list(recs2)
    rng.shuffle(shuffled_examples)
    rng.shuffle(shuffled_recs1)
    rng.shuffle(shuffled_recs2)

    ext_report = diagnose_dataset(
        EvaluationDataset(tuple(shuffled_examples), "development", "v1"),
        (TARGET,),
        policy,
        sources=(
            EvidenceSource(_report("r2", "c2", recs2, external=True), "f2", records=shuffled_recs2),
            EvidenceSource(_report("r1", "c1", recs1, external=True), "f1", records=shuffled_recs1),
        ),
        reference=("r1", "c1"),
    )
    assert mem_report == ext_report


def test_low_margin_low_confidence_and_boundary_recall() -> None:
    dataset = EvaluationDataset(
        examples=(
            _ex("s1", review="r1", synopsis="x", label="A"),
            _ex("s2", review="r2", synopsis="x", label="A"),
            _ex("s3", review="r3", synopsis="x", label="A"),
            _ex("s4", review="r4", synopsis="x", label="A"),
        ),
        split="development",
        version="v1",
    )
    records = [
        _rec(
            "c1",
            "s1",
            {"completeness": "A"},
            {"completeness": "A"},
            signals={
                "completeness": TargetSignal(
                    profile_id="prof-1",
                    probabilities={"A": 0.51, "B": 0.47, "C": 0.02},
                    confidence=0.51,
                )
            },
        ),
        _rec(
            "c1",
            "s2",
            {"completeness": "A"},
            {"completeness": "A"},
            signals={
                "completeness": TargetSignal(
                    profile_id="prof-1",
                    probabilities={"A": 0.51, "B": 0.25, "C": 0.24},
                    confidence=0.51,
                )
            },
        ),
        _rec(
            "c1",
            "s3",
            {"completeness": "A"},
            {"completeness": "A"},
            signals={
                "completeness": TargetSignal(
                    profile_id="other-prof",
                    probabilities={"A": 0.51, "B": 0.49, "C": 0.0},
                    confidence=0.3,
                )
            },
        ),
        _rec(
            "c1",
            "s4",
            {"completeness": "A"},
            {"completeness": None},
            status=PredictionStatus.INVALID_OUTPUT,
            signals={
                "completeness": TargetSignal(
                    profile_id="prof-1",
                    probabilities={"A": 0.5, "B": 0.5, "C": 0.0},
                    confidence=0.2,
                )
            },
        ),
    ]
    policy = DiagnosticPolicy(
        version="p1",
        max_margin={("completeness", "prof-1"): 0.10},
        max_confidence={("completeness", "prof-1"): 0.60},
    )
    report = diagnose_dataset(
        dataset,
        (TARGET,),
        policy,
        sources=(EvidenceSource(_report("r1", "c1", records), "f1"),),
    )

    assert report.review_items == ()
    assert report.signal_coverage == {
        ("completeness", "low_confidence"): (2, 2),
        ("completeness", "low_margin"): (2, 2),
    }
    assert report.signal_unavailable_reasons[("completeness", "low_margin")] == {
        "invalid_prediction": 1,
        "profile_mismatch": 1,
    }

    members = {m.sample_id: m for m in report.sample_sets.members or ()}
    assert members["s1"].tags == frozenset({"LOW_MARGIN", "BOUNDARY", "LOW_CONFIDENCE"})
    assert members["s2"].tags == frozenset({"LOW_CONFIDENCE"})
    assert "s3" not in members and "s4" not in members

    boundary_reqs = [
        r for r in report.collection_requests if r.kind == CollectionRequestKind.BOUNDARY_RECALL
    ]
    assert len(boundary_reqs) == 2
    lm_req = next(r for r in boundary_reqs if r.evidence["signal"] == "low_margin")
    lc_req = next(r for r in boundary_reqs if r.evidence["signal"] == "low_confidence_only")
    assert lm_req.sample_ids == ("s1",)
    assert lm_req.evidence["label_pair"] == ("A", "B")
    assert lc_req.sample_ids == ("s2",)


def test_contrast_gaps_with_real_contrast_library_and_type_check() -> None:
    dataset = EvaluationDataset(examples=(_ex("s1", label="B"),), split="train", version="v1")
    policy = DiagnosticPolicy(
        version="p1",
        min_contrasts={("completeness", "B", "C", "唯一指代"): 2},
        collection_hints={
            ("completeness", "B", "C", "唯一指代"): "Keep review fixed; vary candidate books."
        },
    )

    # Non-ContrastLibrary rejected
    with pytest.raises(TypeError, match="ContrastLibrary"):
        diagnose_dataset(dataset, (TARGET,), policy, contrast_library=object())  # type: ignore[arg-type]

    # Confirmed empty real ContrastLibrary -> reports missing 2 groups
    empty_rep = diagnose_dataset(
        dataset, (TARGET,), policy, contrast_library=ContrastLibrary(groups=[], version="cl-0")
    )
    assert len(empty_rep.collection_requests) == 1
    req = empty_rep.collection_requests[0]
    assert req.kind == CollectionRequestKind.CONTRAST_GAP
    assert req.suggested_count == 2
    assert req.unit == "groups"
    assert req.action == "Keep review fixed; vary candidate books."

    # Real ContrastGroup instances with source="train" / "derived" / "synthetic"
    g1 = ContrastGroup(
        group_id="g1",
        target="completeness",
        examples=[_ex("s1", label="B"), _ex("c2", label="C")],
        source="derived",
        explanation="one book vs two books",
        tags=("唯一指代",),
    )
    g2 = ContrastGroup(
        group_id="g2",
        target="completeness",
        examples=[_ex("c3", label="B")],
        source="synthetic",
        tags=("唯一指代",),
    )
    g3 = ContrastGroup(
        group_id="g3",
        target="completeness",
        examples=[
            _ex("c4", label="B"),
            _ex(
                "c5",
                label="C",
                metadata={"trust_by_target": {"completeness": TrustStatus.SUSPECT}},
            ),
        ],
        source="train",
        tags=("唯一指代",),
    )
    partial_rep = diagnose_dataset(
        dataset,
        (TARGET,),
        policy,
        contrast_library=ContrastLibrary(groups=(g1, g1, g2, g3), version="cl-1"),
    )
    assert len(partial_rep.collection_requests) == 1
    assert partial_rep.collection_requests[0].suggested_count == 1
    assert partial_rep.collection_requests[0].group_ids == ("g1",)


def test_empty_result_and_manual_vs_machine_tags() -> None:
    dataset = EvaluationDataset(
        examples=(
            _ex(
                "s1",
                review="clean",
                synopsis="clean",
                label="A",
                metadata={
                    "trust_by_target": {"completeness": "TRUSTED"},
                    "tags_by_target": {"completeness": ["HARD", "SUSPECTED_LABEL"]},
                },
            ),
        ),
        split="train",
        version="v1",
    )
    rec = _rec("c1", "s1", {"completeness": "A"}, {"completeness": "A"})
    report = diagnose_dataset(
        dataset,
        (TARGET,),
        DiagnosticPolicy("p1"),
        sources=(EvidenceSource(_report("r1", "c1", [rec], split="train"), "f1"),),
    )
    assert report.review_items == ()
    assert report.output_issues == ()
    assert report.collection_requests == ()
    assert report.sample_sets.members is not None
    assert len(report.sample_sets.members) == 1
    assert report.sample_sets.members[0].tags == frozenset({"HARD"})
    assert report.sample_sets.members[0].trust == TrustStatus.TRUSTED


def test_evidence_source_provenance_alignment() -> None:
    dataset = EvaluationDataset(
        examples=(_ex("s1", label="A"),),
        split="development",
        version="v1",
    )
    rec = _rec("c1", "s1", {"completeness": "A"}, {"completeness": "A"})
    rep1 = _report("r1", "c1", [rec], split="development")
    rep2 = _report("r2", "c1", [rec], split="development")

    with pytest.raises(ValueError, match="program_id"):
        EvidenceSource(rep1, "f1", program_id="   ")
    with pytest.raises(ValueError, match="model_profile_digest"):
        EvidenceSource(rep1, "f1", model_profile_digest="")

    s1 = EvidenceSource(rep1, "f1", program_id="prog-1", model_profile_digest="digest-1")
    s2 = EvidenceSource(rep2, "f2", program_id="prog-2", model_profile_digest="digest-2")

    # Without expected provenance, multi-family diagnostics accepts distinct programs.
    mixed = diagnose_dataset(
        dataset,
        (TARGET,),
        DiagnosticPolicy("p1"),
        sources=(s1, s2),
        reference=("r1", "c1"),
    )
    assert mixed.dataset_version == "v1"

    # With expected provenance, matching source succeeds and mismatch/missing fails closed.
    matched = diagnose_dataset(
        dataset,
        (TARGET,),
        DiagnosticPolicy("p1"),
        sources=(s1,),
        expected_program_id="prog-1",
        expected_model_profile_digest="digest-1",
    )
    assert matched.source_refs == ("r1:c1",)

    with pytest.raises(ValueError, match="program_id"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            DiagnosticPolicy("p1"),
            sources=(s1, s2),
            reference=("r1", "c1"),
            expected_program_id="prog-1",
        )
    with pytest.raises(ValueError, match="model_profile_digest"):
        diagnose_dataset(
            dataset,
            (TARGET,),
            DiagnosticPolicy("p1"),
            sources=(EvidenceSource(rep1, "f1", program_id="prog-1"),),
            expected_program_id="prog-1",
            expected_model_profile_digest="digest-1",
        )
