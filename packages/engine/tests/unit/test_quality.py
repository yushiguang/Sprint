import dspy
import pytest

from sprint.engine import (
    ClassificationTarget,
    ClassificationTask,
    DataQualityReport,
    Dataset,
    EvaluationPolicy,
    GEPAConfig,
    ModelProfile,
    ReviewDecision,
    SprintEngine,
    validate_dataset,
)
from sprint.engine.assets import SpecDefinition
from sprint.engine.data import (
    ContrastGroup,
    ContrastLibrary,
    DatasetValidationError,
    same_input_conflicts,
)
from sprint.engine.data import validate_dataset as gate
from sprint.engine.metrics import Recall
from sprint.engine.program import ClassificationProgramBuilder, ClassificationProgramSpec, InputSpec
from sprint.engine.sample_sets import ReviewOutcome
from sprint.engine.storage import MemoryTaskStorage, ObjectNotFoundError

TARGET = ClassificationTarget("topic", ("a", "b"))
TARGETS = (TARGET,)


def row(sid, text, label="a", *, rule="1", group=None):
    return dspy.Example(
        sample_id=sid,
        text=text,
        metadata={"rule_version": rule},
        entity_ids={"book": group or sid},
        label=label,
    ).with_inputs("text")


def test_preflight_accumulates_boundary_errors_without_weakening_execution():
    train = [
        row("one", " text ", group="common"),
        row("two", "bad", "unknown"),
        row("three", "leak").with_inputs("text", "label"),
        dspy.Example(sample_id="four", text="unmarked", label="a"),
    ]
    validation = [row("one", "text", group="common")]
    dataset = Dataset(train, validation, group_by=("book",))
    report = validate_dataset(
        dataset, TARGETS, require_test=True, objectives=(Recall(TARGET, "b"),)
    )
    assert isinstance(report, DataQualityReport)
    assert not report.ok
    for message in (
        "Dataset.test",
        "train[1]",
        "leaks gold",
        "with_inputs",
        "Duplicate sample_id",
        "Group isolation",
        "Normalized input leakage",
        "zero support",
    ):
        assert any(message in error for error in report.errors), report.errors
    assert report.splits["train"].count == 1
    assert any("3 invalid" in check for check in report.unavailable_checks)
    with pytest.raises(DatasetValidationError, match="invalid gold"):
        gate(dataset, TARGETS)
    for invalid in train[1:]:
        with pytest.raises(DatasetValidationError):
            gate(Dataset([invalid], validation), TARGETS)
    with pytest.raises(DatasetValidationError, match="Group isolation"):
        gate(Dataset(train[:1], [row("v", "other", group="common")], group_by=("book",)), TARGETS)
    with pytest.raises(DatasetValidationError, match="Normalized input leakage"):
        gate(Dataset(train[:1], [row("v", "text")]), TARGETS)


def test_invalid_gold_does_not_mask_isolation_errors_on_the_same_row():
    dataset = Dataset(
        [row("t", "text", "unknown", group="shared")],
        [row("v", " text ", group="shared")],
        group_by=("book",),
    )
    report = validate_dataset(dataset, TARGETS)
    assert any("invalid gold" in error for error in report.errors)
    assert any("Group isolation" in error for error in report.errors)
    assert any("sample_ids 't' and 'v'" in error for error in report.errors)


def test_empty_splits_and_multiple_bad_contrasts():
    report = validate_dataset(Dataset([], []), TARGETS, require_test=True)
    assert len(report.errors) == 3
    dataset = Dataset([row("t", "train")], [row("v", "val")])
    library = ContrastLibrary(
        [
            ContrastGroup("unknown", "missing", dataset.train, "train"),
            ContrastGroup("changed", "topic", [row("t", "train", "b")], "train"),
            ContrastGroup("overlap", "topic", [row("s", " val ")], "synthetic"),
        ]
    )
    report = validate_dataset(dataset, TARGETS, contrast_library=library)
    assert len(report.errors) == 3
    for group in library.groups:
        assert any(group.group_id in error for error in report.errors)
    with pytest.raises(DatasetValidationError, match="unknown target"):
        gate(dataset, TARGETS, contrast_library=library)


def test_distribution_and_conflicts_are_rule_scoped_and_nonfatal():
    rows = [row("z", "same"), row("a", " same ", "b"), row("c", "same", rule="2")]
    dataset = Dataset(rows, [row(str(i), str(i)) for i in range(5)])
    report = validate_dataset(dataset, TARGETS)
    assert report.ok
    assert report.splits["train"].label_counts["topic"] == {"a": 2, "b": 1}
    assert report.splits["validation"].label_ratios["topic"] == {"a": 1.0, "b": 0.0}
    for message in ("duplicate normalized", "low support", "heavily skewed"):
        assert any(message in warning for warning in report.warnings)
    assert any("entity isolation" in check for check in report.unavailable_checks)
    assert any("contrast" in check for check in report.unavailable_checks)
    assert report.warnings == gate(dataset, TARGETS).warnings
    conflicts = [warning for warning in report.warnings if "conflicting labels" in warning]
    assert len(conflicts) == 1 and "('a', 'z')" in conflicts[0]
    assert [ex.label for ex in rows] == ["a", "b", "a"]
    other = validate_dataset(Dataset(rows[1:], dataset.validation), TARGETS)
    assert not any("conflicting labels" in warning for warning in other.warnings)


def test_diagnostic_conflicts_preserve_verified_fingerprint_fallback():
    examples = {
        "b": dspy.Example(metadata={"input_fingerprint": "verified"}, label="a"),
        "a": dspy.Example(metadata={"input_fingerprint": "verified"}, label="b"),
        "c": dspy.Example(label="a"),
    }
    conflicts, missing = same_input_conflicts(examples, TARGETS)
    assert missing == 1
    assert len(conflicts) == 1
    assert conflicts[0].sample_ids == ("a", "b")
    assert conflicts[0].distinct_gold_labels == ("a", "b")
    assert conflicts[0].rule_version is None


def test_persisted_inspection_is_read_only_and_uses_versioned_contrasts():
    spec = ClassificationProgramSpec(
        instructions="Classify.", inputs=(InputSpec("text", str),), target=TARGET
    )
    definition = SpecDefinition("classifier", "f1", {"topic": "1"}, TARGETS, spec=spec)
    dataset = Dataset([row("t", "train")], [row("v", "val")], version="v1")
    task = ClassificationTask(
        ClassificationProgramBuilder.build(spec),
        TARGETS,
        dataset,
        EvaluationPolicy(),
        GEPAConfig(max_metric_calls=5),
        ContrastLibrary([ContrastGroup("original", "topic", dataset.train, "train")]),
    )
    profile = ModelProfile(profile_id="p-quality", endpoint_id="ep-q", model="gpt-4o-mini")
    storage = MemoryTaskStorage()
    engine = SprintEngine(storage=storage)
    handle = engine.tasks.create("check", task, model_profile=profile, definition=definition)
    updated = handle.datasets.apply_reviews(
        [
            ReviewDecision("t", "topic", ReviewOutcome.RELABEL, new_label="b", reason="fixed")
        ],
    ).execute()
    reader = SprintEngine(storage=storage).tasks.get("check")
    current = reader.datasets.validate()
    original = reader.datasets.validate(dataset_version="v1")
    assert current.ok and original.ok
    assert current.dataset_version == "v2"
    assert original.dataset_version == "v1"
    assert current.splits["train"].label_counts["topic"]["b"] == 1
    assert original.splits["train"].label_counts["topic"]["b"] == 0
    assert not reader.datasets.validate(require_test=True).ok
    with pytest.raises(ObjectNotFoundError):
        reader.datasets.validate(dataset_version="absent")
    assert SprintEngine(storage=storage).tasks.get("check").revision == updated.revision
