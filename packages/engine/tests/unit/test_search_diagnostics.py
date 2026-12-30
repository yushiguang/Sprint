from dataclasses import replace

import dspy
import pytest

from sprint.engine._contracts import ClassificationTarget, Dataset, EvaluationDataset
from sprint.engine.diagnostics import DiagnosticPolicy, SearchEvidence, diagnose_dataset
from sprint.engine.results import PredictionRecord, PredictionStatus
from sprint.engine.sample_sets import SampleSetPlan, prepare_next_snapshot

TARGETS = (ClassificationTarget(name="kind", labels=("A", "B")),)
POLICY = DiagnosticPolicy("policy")
ROWS = tuple(
    dspy.Example(sample_id=sid, entity_ids={"id": sid}, text=sid, label="A").with_inputs("text")
    for sid in ("v1", "v2")
)
VALIDATION = EvaluationDataset(ROWS, "validation", "snapshot")


def _source(candidate: str) -> SearchEvidence:
    records = tuple(
        PredictionRecord(
            candidate_id=candidate,
            sample_id=row.sample_id,
            entity_ids=row.entity_ids,
            gold={"kind": "A"},
            predicted={"kind": "B"},
            status=PredictionStatus.VALID,
            score=0.0,
            target_scores={"kind": 0.0},
        )
        for row in reversed(ROWS)
    )
    return SearchEvidence(
        "task:run", candidate, "snapshot", records, f"search:task:run:{candidate}"
    )


@pytest.mark.parametrize(
    "refs",
    [
        (),
        ("evaluation:run:c",),
        ("search:run",),
        ("search::c",),
        ("search:run: ",),
        ("search:run:c", "evaluation:run:d"),
        ("search:run:c", "search:run:c"),
    ],
)
def test_validation_plan_requires_explicit_search_refs(refs: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        SampleSetPlan(split="validation", source_refs=refs, policy=POLICY)


@pytest.mark.parametrize("source, reference", [
    ("eval-run", ("run", "0")),
    ("search:run:0", "search:run:0"),
])
def test_validation_error_explains_both_reference_formats(source, reference):
    with pytest.raises(ValueError) as error:
        SampleSetPlan(split="validation", source_refs=(source,), reference=reference, policy=POLICY)
    assert "source_refs entries of the form 'search:<run_id>:<candidate_id>'" in str(error.value)
    assert "2-tuple (run_id, candidate_id) without the 'search:' prefix" in str(error.value)


@pytest.mark.parametrize("split", ["train", "development", "test", "feedback"])
def test_search_is_validation_only(split: str) -> None:
    source = _source("c")
    with pytest.raises(ValueError, match="split"):
        SampleSetPlan(split=split, source_refs=(source.source_ref,), policy=POLICY)
    with pytest.raises(ValueError, match="split"):
        diagnose_dataset(replace(VALIDATION, split=split), TARGETS, POLICY, (source,))


def test_search_reference_and_related_votes() -> None:
    a, b = _source("a"), _source("b")
    plan = SampleSetPlan(
        split="validation",
        policy=POLICY,
        source_refs=(a.source_ref, b.source_ref),
        reference=("task:run", "b"),
    )
    with pytest.raises(ValueError, match="reference"):
        diagnose_dataset(VALIDATION, TARGETS, POLICY, (a, b))
    report = diagnose_dataset(VALIDATION, TARGETS, POLICY, (b, a), reference=plan.reference)
    assert report.reference == plan.reference
    assert report.source_refs == report.sample_sets.source_refs == plan.source_refs
    assert report.sample_sets.split == "validation"
    assert [item.sample_id for item in report.review_items] == ["v1", "v2"]
    for item in report.review_items:
        assert item.reasons == ("DISAGREEMENT",)
        assert item.supporting_family_count == 1
        assert len(item.source_votes) == 2
    with pytest.raises(ValueError, match="unsupported sample_sets split"):
        prepare_next_snapshot(
            Dataset([ROWS[0]], [ROWS[1]], version="snapshot"),
            TARGETS,
            report.sample_sets,
            (),
            "next",
        )


def test_search_identity_and_coverage() -> None:
    source = _source("a")
    with pytest.raises(ValueError, match="source_ref"):
        replace(source, source_ref="search:task:run:b")
    with pytest.raises(ValueError, match="dataset_version"):
        diagnose_dataset(VALIDATION, TARGETS, POLICY, (replace(source, dataset_version="old"),))
    with pytest.raises(ValueError, match="duplicate"):
        diagnose_dataset(VALIDATION, TARGETS, POLICY, (source, source))
    with pytest.raises(ValueError, match="expected 2"):
        diagnose_dataset(
            VALIDATION, TARGETS, POLICY, (replace(source, records=source.records[:1]),)
        )


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"candidate_id": "b"}, "candidate_id"),
        ({"sample_id": "other"}, "unknown sample_id"),
        ({"sample_id": "v2"}, "duplicate prediction"),
        ({"entity_ids": {}}, "entity_ids"),
        ({"gold": {"kind": "B"}}, "gold mismatch"),
        ({"predicted": {}}, "missing predicted"),
        ({"predicted": {"kind": "X"}}, "illegal label"),
        ({"target_scores": {}}, "target_scores"),
    ],
)
def test_search_record_alignment(changes: dict, error: str) -> None:
    source = _source("a")
    first, second = source.records
    bad = replace(source, records=(first, replace(second, **changes)))
    with pytest.raises(ValueError, match=error):
        diagnose_dataset(VALIDATION, TARGETS, POLICY, (bad,))


def test_search_evidence_provenance_alignment() -> None:
    source = _source("a")
    with pytest.raises(ValueError, match="program_id"):
        replace(source, program_id="  ")
    with pytest.raises(ValueError, match="model_profile_digest"):
        replace(source, model_profile_digest="")

    stamped = replace(source, program_id="prog-a", model_profile_digest="mpd-a")
    report = diagnose_dataset(
        VALIDATION,
        TARGETS,
        POLICY,
        (stamped,),
        expected_program_id="prog-a",
        expected_model_profile_digest="mpd-a",
    )
    assert report.source_refs == (stamped.source_ref,)

    with pytest.raises(ValueError, match="program_id"):
        diagnose_dataset(
            VALIDATION,
            TARGETS,
            POLICY,
            (stamped,),
            expected_program_id="prog-b",
        )
    with pytest.raises(ValueError, match="model_profile_digest"):
        diagnose_dataset(
            VALIDATION,
            TARGETS,
            POLICY,
            (source,),
            expected_model_profile_digest="mpd-a",
        )
