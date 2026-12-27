"""Unit tests for dataset validation, fingerprinting, isolation and contrast libraries."""

from __future__ import annotations

from dataclasses import dataclass

import dspy
import pytest

from classification_engine._contracts import ClassificationTarget, Dataset, EvaluationDataset
from classification_engine.data import (
    ContrastGroup,
    ContrastLibrary,
    DatasetValidationError,
    normalize_input_fingerprint,
    validate_dataset,
    validate_evaluation_dataset,
)
from classification_engine.program import (
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
)


def _target() -> ClassificationTarget:
    return ClassificationTarget("completeness", ("A", "B", "C"))


def _ex(
    sample_id: str,
    review: str,
    synopsis: str,
    label: str,
    *,
    entity_ids: dict[str, str] | None = None,
    metadata: dict[str, object] | None = None,
) -> dspy.Example:
    kwargs: dict[str, object] = {
        "sample_id": sample_id,
        "review": review,
        "synopsis": synopsis,
        "label": label,
    }
    if entity_ids is not None:
        kwargs["entity_ids"] = entity_ids
    if metadata is not None:
        kwargs["metadata"] = metadata
    return dspy.Example(**kwargs).with_inputs("review", "synopsis")


def _clean_dataset(*, with_test: bool = True, group_by: tuple[str, ...] = ("collection_id",)) -> Dataset:
    train = [
        _ex(
            "t1",
            "Ferry translation is great.",
            "",
            "A",
            entity_ids={"review_id": "r1", "collection_id": "c1", "author_id": "u1"},
            metadata={"language": "en"},
        ),
        _ex(
            "t2",
            "This edition reads smoothly.",
            "Only lists Ferry.",
            "B",
            entity_ids={"review_id": "r2", "collection_id": "c1", "author_id": "u2"},
            metadata={"language": "en"},
        ),
        _ex(
            "t3",
            "That one is better.",
            "Lists Ferry and Old Town.",
            "C",
            entity_ids={"review_id": "r3", "collection_id": "c2", "author_id": "u3"},
            metadata={"language": "zh"},
        ),
    ]
    val = [
        _ex(
            "v1",
            "Mountain Road has lovely illustrations.",
            "",
            "A",
            entity_ids={"review_id": "r4", "collection_id": "c3", "author_id": "u4"},
            metadata={"language": "en"},
        ),
        _ex(
            "v2",
            "Its prose shines.",
            "Only lists Distant Lamp.",
            "B",
            entity_ids={"review_id": "r5", "collection_id": "c4", "author_id": "u5"},
            metadata={"language": "en"},
        ),
    ]
    test = (
        [
            _ex(
                "te1",
                "Frost Forest is tightly plotted.",
                "",
                "A",
                entity_ids={"review_id": "r6", "collection_id": "c5", "author_id": "u6"},
                metadata={"language": "en"},
            ),
            _ex(
                "te2",
                "Worth reading.",
                "Lists multiple novels.",
                "C",
                entity_ids={"review_id": "r7", "collection_id": "c6", "author_id": "u7"},
                metadata={"language": "zh"},
            ),
        ]
        if with_test
        else None
    )
    return Dataset(train=train, validation=val, test=test, version="reviews-v3", group_by=group_by)


def test_validate_dataset_happy_path_and_statistics() -> None:
    ds = _clean_dataset(with_test=True)
    report = validate_dataset(ds, (_target(),), require_test=True)

    assert set(report.splits.keys()) == {"train", "validation", "test"}
    assert report.splits["train"].count == 3
    assert report.splits["train"].label_counts["completeness"] == {"A": 1, "B": 1, "C": 1}
    assert report.splits["train"].empty_input_counts["synopsis"] == 1
    assert report.splits["train"].group_counts == {"collection_id": 2}
    assert report.splits["train"].language_counts == {"en": 2, "zh": 1}
    assert report.expected_input_fields == ("review", "synopsis")

    # Search mode allows test=None
    ds_no_test = _clean_dataset(with_test=False)
    report_search = validate_dataset(ds_no_test, (_target(),), require_test=False)
    assert set(report_search.splits.keys()) == {"train", "validation"}


def test_validate_dataset_rejects_missing_or_empty_partitions() -> None:
    ds = _clean_dataset(with_test=False)
    with pytest.raises(DatasetValidationError, match="Dataset.test"):
        validate_dataset(ds, (_target(),), require_test=True)

    with pytest.raises(DatasetValidationError, match="Dataset.validation"):
        validate_dataset(Dataset(train=ds.train, validation=[]), (_target(),))

    with pytest.raises(DatasetValidationError, match="Dataset.train"):
        validate_dataset(Dataset(train=[], validation=ds.validation), (_target(),))


def test_validate_dataset_rejects_sample_id_and_label_boundary_violations() -> None:
    ds = _clean_dataset(with_test=False, group_by=())

    # Missing sample_id
    bad_no_id = dspy.Example(review="No id.", synopsis="", label="A").with_inputs("review", "synopsis")
    with pytest.raises(DatasetValidationError, match="sample_id"):
        validate_dataset(Dataset(train=[bad_no_id], validation=ds.validation), (_target(),))

    # Duplicate sample_id across splits
    dup_val = [_ex("t1", "Different text.", "", "A")]
    with pytest.raises(DatasetValidationError, match="Duplicate sample_id"):
        validate_dataset(Dataset(train=ds.train, validation=dup_val), (_target(),))

    # Label leaked into inputs
    leaked = dspy.Example(sample_id="x1", review="Leak", synopsis="", label="A").with_inputs(
        "review", "synopsis", "label"
    )
    with pytest.raises(DatasetValidationError, match="leaks gold label"):
        validate_dataset(Dataset(train=[leaked], validation=ds.validation), (_target(),))

    # Out-of-bounds gold label
    bad_label = _ex("x2", "Out of bounds.", "", "D")
    with pytest.raises(DatasetValidationError, match="invalid gold label"):
        validate_dataset(Dataset(train=[bad_label], validation=ds.validation), (_target(),))

    # Missing input field (distinct from empty string "")
    missing_field = dspy.Example(sample_id="x3", review="No synopsis key", label="A").with_inputs("review")
    with pytest.raises(DatasetValidationError, match="input fields mismatch"):
        validate_dataset(Dataset(train=[*ds.train, missing_field], validation=ds.validation), (_target(),))


def test_validate_dataset_enforces_per_key_group_isolation_and_input_fingerprints() -> None:
    # Per-key isolation: composite (collection_id, author_id) differs, but author_id overlaps!
    train = [
        _ex("t1", "Unique train 1", "", "A", entity_ids={"collection_id": "c1", "author_id": "shared_author"})
    ]
    val = [
        _ex("v1", "Unique val 1", "", "A", entity_ids={"collection_id": "c2", "author_id": "shared_author"})
    ]
    with pytest.raises(DatasetValidationError, match="Group isolation violation for key 'author_id'"):
        validate_dataset(
            Dataset(train=train, validation=val, group_by=("collection_id", "author_id")),
            (_target(),),
        )

    # Missing required group_by key
    train_missing_g = [_ex("t1", "Unique train 1", "", "A", entity_ids={"collection_id": "c1"})]
    with pytest.raises(DatasetValidationError, match="missing required group_by"):
        validate_dataset(
            Dataset(train=train_missing_g, validation=val, group_by=("collection_id", "author_id")),
            (_target(),),
        )

    # Cross-split normalized input leakage (different sample_id, different whitespace/gold/metadata)
    t_row = _ex("t1", "Same review text.", "  Same synopsis  ", "A", metadata={"source": "a"})
    v_row = _ex("v1", "  Same review text. ", "Same synopsis", "B", metadata={"source": "b"})
    assert normalize_input_fingerprint(t_row) == normalize_input_fingerprint(v_row)
    with pytest.raises(DatasetValidationError, match="Normalized input leakage"):
        validate_dataset(Dataset(train=[t_row], validation=[v_row]), (_target(),))


def test_validate_dataset_checks_input_specs_program_and_recall_objectives() -> None:
    target = _target()
    spec = ClassificationProgramSpec(
        instructions="Classify.",
        inputs=(InputSpec("review", str), InputSpec("score", int)),
        target=target,
    )
    program = ClassificationProgramBuilder.build(spec)

    # bool is NOT a valid int!
    bad_train = [dspy.Example(sample_id="t1", review="hi", score=True, label="A").with_inputs("review", "score")]
    good_val = [dspy.Example(sample_id="v1", review="hello", score=2, label="A").with_inputs("review", "score")]
    with pytest.raises(DatasetValidationError, match="incompatible"):
        validate_dataset(
            Dataset(train=bad_train, validation=good_val),
            (target,),
            program=program,
            input_specs=spec.inputs,
        )

    # Recall objective with 0 validation support rejected before search
    @dataclass(frozen=True)
    class Recall:
        target: ClassificationTarget
        label: str

    good_train = [dspy.Example(sample_id="t1", review="hi", score=1, label="C").with_inputs("review", "score")]
    with pytest.raises(DatasetValidationError, match="zero support in validation"):
        validate_dataset(
            Dataset(train=good_train, validation=good_val),
            (target,),
            program=program,
            input_specs=spec.inputs,
            objectives=(Recall(target=target, label="C"),),
        )

    # Recall for label A (support=1 in val) passes
    report = validate_dataset(
        Dataset(train=good_train, validation=good_val),
        (target,),
        program=program,
        input_specs=spec.inputs,
        objectives=(Recall(target=target, label="A"),),
    )
    assert report.splits["validation"].label_counts["completeness"]["A"] == 1


def test_validate_dataset_warnings_for_same_split_conflicts_and_missing_group_by() -> None:
    train = [
        _ex("t1", "Duplicate text", "", "A", entity_ids={"collection_id": "c1"}),
        _ex("t2", "Duplicate text", "", "B", entity_ids={"collection_id": "c2"}),
    ]
    val = [_ex("v1", "Val text", "", "A", entity_ids={"collection_id": "c3"})]
    report = validate_dataset(Dataset(train=train, validation=val, group_by=()), (_target(),))
    joined = "\n".join(report.warnings)
    assert "duplicate normalized input" in joined
    assert "conflicting labels" in joined
    assert "group_by is empty" in joined


def test_validate_contrast_library_sources_and_isolation() -> None:
    ds = _clean_dataset(with_test=True, group_by=("collection_id",))
    target = _target()

    valid_lib = ContrastLibrary(
        version="contrast-v1",
        groups=[
            ContrastGroup(
                group_id="g-train",
                target=target.name,
                examples=[ds.train[0]],
                source="train",
            ),
            ContrastGroup(
                group_id="g-derived",
                target=target.name,
                examples=[
                    _ex(
                        "der-1",
                        "Derived review variation.",
                        "",
                        "A",
                        entity_ids={"collection_id": "c1"},
                    )
                ],
                source="derived",
            ),
            ContrastGroup(
                group_id="g-synth",
                target=target.name,
                examples=[_ex("syn-1", "Synthetic boundary case.", "Only Ferry.", "B")],
                source="synthetic",
            ),
        ],
    )
    validate_dataset(ds, (target,), require_test=True, contrast_library=valid_lib)

    # Synthetic leaking validation input rejected
    leaking_synth = ContrastLibrary(
        groups=[
            ContrastGroup(
                group_id="g-leak",
                target=target.name,
                examples=[_ex("syn-leak", "Mountain Road has lovely illustrations.", "", "A")],
                source="synthetic",
            )
        ]
    )
    with pytest.raises(DatasetValidationError, match="overlaps validation/test input"):
        validate_dataset(ds, (target,), require_test=True, contrast_library=leaking_synth)

    # Train reference with altered label rejected
    altered_train = ContrastLibrary(
        groups=[
            ContrastGroup(
                group_id="g-bad-train",
                target=target.name,
                examples=[
                    _ex("t1", "Ferry translation is great.", "", "C", entity_ids={"collection_id": "c1"})
                ],
                source="train",
            )
        ]
    )
    with pytest.raises(DatasetValidationError, match="label does not match train row"):
        validate_dataset(ds, (target,), require_test=True, contrast_library=altered_train)

    # Derived reusing validation group_by rejected
    leaking_derived = ContrastLibrary(
        groups=[
            ContrastGroup(
                group_id="g-bad-der",
                target=target.name,
                examples=[_ex("der-leak", "New text.", "", "A", entity_ids={"collection_id": "c3"})],
                source="derived",
            )
        ]
    )
    with pytest.raises(DatasetValidationError, match="overlaps validation/test"):
        validate_dataset(ds, (target,), require_test=True, contrast_library=leaking_derived)


def test_validate_evaluation_dataset_and_manifest_isolation() -> None:
    ds = _clean_dataset(with_test=True, group_by=("collection_id",))
    train_report = validate_dataset(ds, (_target(),), require_test=False)
    eval_ds = EvaluationDataset(tuple(ds.test or ()), split="test", version=ds.version, group_by=ds.group_by)

    eval_report = validate_evaluation_dataset(
        eval_ds,
        (_target(),),
        forbidden_sample_ids=train_report.sample_ids_by_split["train"],
        forbidden_fingerprints=train_report.input_fingerprints_by_split["train"],
        forbidden_groups=train_report.group_values_by_split["train"],
    )
    assert eval_report.splits["test"].count == 2

    # Overlapping fingerprint against forbidden manifest rejected
    bad_eval = EvaluationDataset(
        (_ex("eval-leak", "Ferry translation is great.", "", "A", entity_ids={"collection_id": "c99"}),),
        split="test",
        group_by=("collection_id",),
    )
    with pytest.raises(DatasetValidationError, match="overlaps forbidden isolation manifest"):
        validate_evaluation_dataset(
            bad_eval,
            (_target(),),
            forbidden_fingerprints=train_report.input_fingerprints_by_split["train"],
        )


def test_validate_evaluation_dataset_enforces_forbidden_groups_without_dataset_group_by() -> None:
    target = _target()

    # Forbidden group value must be rejected even when EvaluationDataset.group_by is empty
    overlapping = EvaluationDataset(
        (_ex("e1", "Unique test text.", "", "A", entity_ids={"book": "shared"}),),
        split="test",
        group_by=(),
    )
    with pytest.raises(DatasetValidationError, match="isolation key 'book'='shared' overlaps"):
        validate_evaluation_dataset(
            overlapping,
            (target,),
            forbidden_groups={"book": {"shared"}},
        )

    # Missing manifest key must be rejected rather than bypassed
    missing_key = EvaluationDataset(
        (_ex("e2", "Another unique test text.", "", "B"),),
        split="test",
        group_by=(),
    )
    with pytest.raises(DatasetValidationError, match="missing required group_by isolation key 'book'"):
        validate_evaluation_dataset(
            missing_key,
            (target,),
            forbidden_groups={"book": {"shared"}},
        )

    # Distinct manifest key value passes and records group coverage
    isolated = EvaluationDataset(
        (_ex("e3", "Disjoint test text.", "", "C", entity_ids={"book": "distinct"}),),
        split="test",
        group_by=(),
    )
    report = validate_evaluation_dataset(
        isolated,
        (target,),
        forbidden_groups={"book": {"shared"}},
    )
    assert report.group_values_by_split["test"]["book"] == frozenset({"distinct"})
