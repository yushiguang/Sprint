"""Unit tests for sample sets, filtering, and prepare_next_snapshot."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import dspy
import pytest

from classification_engine._contracts import ClassificationTarget, Dataset
from classification_engine.diagnostics import DiagnosticPolicy
from classification_engine.sample_sets import (
    ReviewDecision,
    ReviewOutcome,
    SampleMembership,
    SampleSetPlan,
    SampleSetResult,
    TagEvidence,
    TrustStatus,
    filter_members,
    prepare_next_snapshot,
)

TARGET = ClassificationTarget(name="completeness", labels=("A", "B", "C"))
TARGET_2 = ClassificationTarget(
    name="sentiment",
    labels=("POS", "NEG"),
    gold_field="sentiment",
    prediction_field="sentiment",
)


def _ex(
    sample_id: str,
    *,
    review: str,
    synopsis: str = "syn",
    label: str = "B",
    sentiment: str = "POS",
    entity_ids: dict[str, str] | None = None,
    trust: dict[str, str] | None = None,
    tags: dict[str, list[str]] | None = None,
    extra_meta: dict[str, Any] | None = None,
    with_inputs: bool = True,
) -> dspy.Example:
    meta: dict[str, Any] = {}
    if trust is not None:
        meta["trust_by_target"] = trust
    if tags is not None:
        meta["tags_by_target"] = tags
    if extra_meta:
        meta.update(extra_meta)
    ex = dspy.Example(
        sample_id=sample_id,
        entity_ids=entity_ids or {"collection_id": f"col-{sample_id}"},
        review=review,
        synopsis=synopsis,
        label=label,
        sentiment=sentiment,
        metadata=meta,
    )
    if with_inputs:
        ex = ex.with_inputs("review", "synopsis")
    return ex


def _sample_sets(
    members: tuple[SampleMembership, ...],
    *,
    snapshot_ref: str = "v1",
    split: str = "train",
    ref: str | None = "ss-1",
) -> SampleSetResult:
    counts: dict[tuple[str, str], int] = {}
    for m in members:
        for t in m.tags:
            counts[(m.target, t)] = counts.get((m.target, t), 0) + 1
    return SampleSetResult(
        snapshot_ref=snapshot_ref,
        split=split,
        policy_version="p1",
        source_refs=(),
        counts=counts,
        unique_samples=len({m.sample_id for m in members}),
        coverage={},
        unavailable_checks=(),
        members=members,
        ref=ref,
    )


def test_sample_set_plan_validation() -> None:
    policy = DiagnosticPolicy("p1")
    plan = SampleSetPlan(split="train", policy=policy, source_refs=("ref-1",), reference=("r1", "c1"))
    assert plan.split == "train"
    assert plan.source_refs == ("ref-1",)
    assert plan.reference == ("r1", "c1")

    with pytest.raises(ValueError, match="split"):
        SampleSetPlan(split="test", policy=policy)
    with pytest.raises(ValueError, match="duplicate source_ref"):
        SampleSetPlan(split="train", policy=policy, source_refs=("ref-1", "ref-1"))
    with pytest.raises(ValueError, match="reference"):
        SampleSetPlan(split="train", policy=policy, reference=("r1", ""))


def test_filter_members_union_intersection_and_order() -> None:
    sets = _sample_sets(
        (
            SampleMembership(
                sample_id="r2",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"LOW_MARGIN", "BOUNDARY"}),
                reasons=(),
            ),
            SampleMembership(
                sample_id="r1",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"SUSPECTED_LABEL", "LOW_MARGIN", "BOUNDARY"}),
                reasons=(),
            ),
        )
    )
    assert [m.sample_id for m in filter_members(sets, target="completeness", any_tags=("LOW_MARGIN", "SUSPECTED_LABEL"))] == [
        "r1",
        "r2",
    ]
    assert [m.sample_id for m in filter_members(sets, target="completeness", all_tags=("LOW_MARGIN", "SUSPECTED_LABEL"))] == [
        "r1",
    ]
    assert [m.sample_id for m in filter_members(sets, target="completeness")] == ["r1", "r2"]


def test_prepare_next_snapshot_isolates_pending_and_applies_reviews_purely() -> None:
    r1 = _ex("r1", review="rev-1", label="B", trust={"completeness": "TRUSTED"})
    r2 = _ex("r2", review="rev-2", label="C", trust={"completeness": "TRUSTED"})
    r3 = _ex("r3", review="rev-3", label="A", trust={"completeness": "TRUSTED"})
    val = _ex("v1", review="val-1", label="A", trust={"completeness": "TRUSTED"})
    test = _ex("t1", review="test-1", label="B", trust={"completeness": "TRUSTED"})
    dataset = Dataset(
        train=[r1, r2, r3],
        validation=[val],
        test=[test],
        version="v1",
        group_by=("collection_id",),
    )
    original_snapshot = deepcopy(dataset)

    sets = _sample_sets(
        (
            SampleMembership(
                sample_id="r1",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"SUSPECTED_LABEL", "LOW_MARGIN", "BOUNDARY"}),
                reasons=(TagEvidence(tag="SUSPECTED_LABEL", reason_code="CONSISTENT_DISAGREEMENT"),),
            ),
            SampleMembership(
                sample_id="r2",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"LOW_MARGIN", "BOUNDARY"}),
                reasons=(),
            ),
        ),
        snapshot_ref="v1",
    )

    # Without decisions: r1 is isolated (pending SUSPECTED_LABEL), r2 (LOW_MARGIN only) & r3 stay.
    isolated = prepare_next_snapshot(dataset, (TARGET,), sets, (), version="v2")
    assert [ex["sample_id"] for ex in isolated.train] == ["r2", "r3"]
    assert isolated.version == "v2"
    # Validation & test untouched
    assert [ex["sample_id"] for ex in isolated.validation] == ["v1"]
    assert isolated.test is not None and [ex["sample_id"] for ex in isolated.test] == ["t1"]

    # With RELABEL decision on r1: r1 enters next_train with updated label and review history.
    decision = ReviewDecision(
        sample_id="r1",
        target="completeness",
        outcome=ReviewOutcome.RELABEL,
        new_label="C",
        reason="synopsis lists two books without disambiguation",
        reviewer="alice",
        decided_at="2026-12-27T00:00:00Z",
        sample_set_ref="ss-1",
        snapshot_ref="v1",
        add_tags=("BOUNDARY",),
    )
    resolved = prepare_next_snapshot(dataset, (TARGET,), sets, (decision,), version="v2")
    assert [ex["sample_id"] for ex in resolved.train] == ["r1", "r2", "r3"]
    assert resolved.train[0]["label"] == "C"
    history = resolved.train[0]["metadata"]["review_history"]
    assert len(history) == 1
    assert history[0]["previous_label"] == "B"
    assert history[0]["new_label"] == "C"
    assert history[0]["reason"] == "synopsis lists two books without disambiguation"
    assert resolved.train[0]["metadata"]["tags_by_target"]["completeness"] == ["BOUNDARY"]

    # Original dataset was NOT mutated.
    assert dataset.train[0]["label"] == original_snapshot.train[0]["label"] == "B"
    assert "review_history" not in dataset.train[0]["metadata"]


def test_prepare_next_snapshot_isolates_pending_groups_and_incomplete_contrast_groups() -> None:
    # g-conflict links r1 and r2; g-contrast links r3 and r4; r5 is independent.
    r1 = _ex("r1", review="dup", label="B", trust={"completeness": "TRUSTED"})
    r2 = _ex("r2", review="dup", label="C", trust={"completeness": "TRUSTED"})
    r3 = _ex(
        "r3",
        review="rev-3",
        label="B",
        trust={"completeness": "TRUSTED"},
        extra_meta={"contrast_group_ids": ["cg-1"]},
    )
    r4 = _ex(
        "r4",
        review="rev-4",
        label="C",
        trust={"completeness": "SUSPECT"},
        extra_meta={"contrast_group_ids": ["cg-1"]},
    )
    r5 = _ex("r5", review="rev-5", label="A", trust={"completeness": "TRUSTED"})
    val = _ex("v1", review="val-1", label="A", trust={"completeness": "TRUSTED"})
    dataset = Dataset(train=[r1, r2, r3, r4, r5], validation=[val], version="v1")

    sets = _sample_sets(
        (
            SampleMembership(
                sample_id="r1",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"SUSPECTED_LABEL"}),
                reasons=(),
                group_ids=("conflict:completeness:abc",),
            ),
            SampleMembership(
                sample_id="r2",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"SUSPECTED_LABEL"}),
                reasons=(),
                group_ids=("conflict:completeness:abc",),
            ),
        ),
        snapshot_ref="v1",
    )

    # Confirming only r1 leaves r2 pending in conflict group -> both r1 and r2 isolated;
    # cg-1 has untrusted r4 -> both r3 and r4 isolated; only r5 remains.
    partial = prepare_next_snapshot(
        dataset,
        (TARGET,),
        sets,
        (ReviewDecision(sample_id="r1", target="completeness", outcome=ReviewOutcome.CONFIRM),),
        version="v2",
    )
    assert [ex["sample_id"] for ex in partial.train] == ["r5"]

    # Resolving both r1 (CONFIRM) and r2 (INVALID) resolves the conflict group -> r1 enters train.
    resolved = prepare_next_snapshot(
        dataset,
        (TARGET,),
        sets,
        (
            ReviewDecision(sample_id="r1", target="completeness", outcome=ReviewOutcome.CONFIRM),
            ReviewDecision(sample_id="r2", target="completeness", outcome=ReviewOutcome.INVALID),
        ),
        version="v2",
    )
    assert [ex["sample_id"] for ex in resolved.train] == ["r1", "r5"]


def test_prepare_next_snapshot_multi_target_and_validation_checks() -> None:
    r1 = _ex(
        "r1",
        review="rev-1",
        label="A",
        sentiment="POS",
        trust={"completeness": "TRUSTED", "sentiment": "PENDING"},
    )
    r2 = _ex(
        "r2",
        review="rev-2",
        label="B",
        sentiment="NEG",
        trust={"completeness": "TRUSTED", "sentiment": "TRUSTED"},
    )
    val = _ex(
        "v1",
        review="val-1",
        label="A",
        sentiment="POS",
        trust={"completeness": "TRUSTED", "sentiment": "TRUSTED"},
    )
    dataset = Dataset(train=[r1, r2], validation=[val], version="v1", group_by=("collection_id",))

    # r1 is PENDING on sentiment -> excluded; r2 stays.
    out = prepare_next_snapshot(dataset, (TARGET, TARGET_2), None, (), version="v2")
    assert [ex["sample_id"] for ex in out.train] == ["r2"]

    # Reusing same version when changes happened is rejected.
    with pytest.raises(ValueError, match="version must be updated"):
        prepare_next_snapshot(dataset, (TARGET, TARGET_2), None, (), version="v1")

    # Reusing same version when NO changes happened is allowed.
    clean_ds = Dataset(train=[r2], validation=[val], version="v1", group_by=("collection_id",))
    reused = prepare_next_snapshot(clean_ds, (TARGET, TARGET_2), None, (), version="v1")
    assert reused.version == "v1"
    assert [ex["sample_id"] for ex in reused.train] == ["r2"]

    # Empty next train rejected.
    only_pending = Dataset(train=[r1], validation=[val], version="v1")
    with pytest.raises(ValueError, match="empty"):
        prepare_next_snapshot(only_pending, (TARGET, TARGET_2), None, (), version="v2")

    # Decision targeting validation sample rejected.
    with pytest.raises(ValueError, match="held-out"):
        prepare_next_snapshot(
            clean_ds,
            (TARGET,),
            None,
            (ReviewDecision(sample_id="v1", target="completeness", outcome=ReviewOutcome.CONFIRM),),
            version="v2",
        )

    # Stale snapshot_ref on decision rejected.
    with pytest.raises(ValueError, match="snapshot_ref"):
        prepare_next_snapshot(
            clean_ds,
            (TARGET,),
            None,
            (
                ReviewDecision(
                    sample_id="r2",
                    target="completeness",
                    outcome=ReviewOutcome.CONFIRM,
                    snapshot_ref="v0",
                ),
            ),
            version="v2",
        )

    # Cross-split group_by leak rejected.
    leaked_val = _ex(
        "v-leak",
        review="val-leak",
        label="A",
        entity_ids={"collection_id": "col-r2"},
        trust={"completeness": "TRUSTED", "sentiment": "TRUSTED"},
    )
    leaked_ds = Dataset(train=[r2], validation=[leaked_val], version="v1", group_by=("collection_id",))
    with pytest.raises(ValueError, match="leaks across splits"):
        prepare_next_snapshot(leaked_ds, (TARGET, TARGET_2), None, (), version="v1")


def test_prepare_next_snapshot_normalized_input_leak_rejected() -> None:
    """train 'same' vs validation ' same ' must be caught via shared data.normalize_input_fingerprint."""
    train_ex = _ex("r1", review="same", synopsis="ctx", label="A", trust={"completeness": "TRUSTED"})
    val_ex = _ex("v1", review=" same ", synopsis="ctx\r\n", label="A", trust={"completeness": "TRUSTED"})
    dataset = Dataset(train=[train_ex], validation=[val_ex], version="v1")
    with pytest.raises(ValueError, match="duplicate input across splits"):
        prepare_next_snapshot(dataset, (TARGET,), None, (), version="v1")


def test_prepare_next_snapshot_requires_decision_membership_in_supplied_train_set() -> None:
    """Empty or unrelated sample_sets must reject decisions not belonging to that frozen train set."""
    r1 = _ex("r1", review="rev-1", label="B", trust={"completeness": "TRUSTED"})
    r2 = _ex("r2", review="rev-2", label="C", trust={"completeness": "TRUSTED"})
    val = _ex("v1", review="val-1", label="A", trust={"completeness": "TRUSTED"})
    dataset = Dataset(train=[r1, r2], validation=[val], version="v1")

    empty_sets = _sample_sets((), snapshot_ref="v1", split="train", ref="ss-empty")
    relabel_r1 = ReviewDecision(
        sample_id="r1",
        target="completeness",
        outcome=ReviewOutcome.RELABEL,
        new_label="C",
    )
    with pytest.raises(ValueError, match="does not belong to supplied sample_sets"):
        prepare_next_snapshot(dataset, (TARGET,), empty_sets, (relabel_r1,), version="v2")

    # Membership for r2 only -> decision targeting r1 must be rejected.
    r2_only_sets = _sample_sets(
        (
            SampleMembership(
                sample_id="r2",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"LOW_MARGIN"}),
                reasons=(),
            ),
        ),
        snapshot_ref="v1",
        split="train",
        ref="ss-r2",
    )
    with pytest.raises(ValueError, match="does not belong to supplied sample_sets"):
        prepare_next_snapshot(dataset, (TARGET,), r2_only_sets, (relabel_r1,), version="v2")

    # Development split sample_sets cannot authorize train relabels.
    dev_sets = _sample_sets(
        (
            SampleMembership(
                sample_id="r1",
                target="completeness",
                trust=TrustStatus.TRUSTED,
                tags=frozenset({"SUSPECTED_LABEL"}),
                reasons=(),
            ),
        ),
        snapshot_ref="v1",
        split="development",
        ref="ss-dev",
    )
    with pytest.raises(ValueError, match="sample_sets.split == 'train'"):
        prepare_next_snapshot(dataset, (TARGET,), dev_sets, (relabel_r1,), version="v2")

    # Unversioned dataset rejected when sample_sets is supplied.
    unversioned = Dataset(train=[r1, r2], validation=[val], version=None)
    with pytest.raises(ValueError, match="dataset.version is required"):
        prepare_next_snapshot(unversioned, (TARGET,), r2_only_sets, (), version="v2")
