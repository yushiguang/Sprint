"""Dataset snapshot validation, input fingerprinting, isolation checks and contrast libraries."""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import dspy

from ._contracts import ClassificationTarget, Dataset, EvaluationDataset
from .program import (
    RESERVED_DATASET_FIELDS,
    RESERVED_OUTPUT_STATUS_FIELD,
    InputSpec,
    ProgramContractError,
    is_value_compatible_with_type,
    validate_program_inputs,
)

LOW_SUPPORT_THRESHOLD = 5
SKEW_WARNING_THRESHOLD = 0.9


class DatasetValidationError(ValueError):
    """Raised when a dataset, evaluation split, or contrast library violates boundary rules."""


@dataclass
class _Inspection:
    collect: bool
    errors: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)

    def error(self, message: str) -> None:
        if not self.collect:
            raise DatasetValidationError(message)
        self.errors.append(message)


@dataclass(frozen=True)
class ContrastGroup:
    """Group of contrast examples supplied to reflection only (never scored as a split)."""

    group_id: str
    target: str
    examples: list[dspy.Example] | tuple[dspy.Example, ...]
    source: Literal["train", "derived", "synthetic"]
    explanation: str | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id.strip():
            raise DatasetValidationError("ContrastGroup.group_id must be a nonblank string")
        if not isinstance(self.target, str) or not self.target.strip():
            raise DatasetValidationError("ContrastGroup.target must be a nonblank string")
        if self.source not in ("train", "derived", "synthetic"):
            raise DatasetValidationError(
                f"ContrastGroup.source must be 'train', 'derived', or 'synthetic', got {self.source!r}"
            )
        if not isinstance(self.examples, (list, tuple)) or not self.examples:
            raise DatasetValidationError("ContrastGroup.examples must be a non-empty list or tuple")
        if not all(isinstance(ex, dspy.Example) for ex in self.examples):
            raise DatasetValidationError("ContrastGroup.examples must contain only dspy.Example instances")
        if self.explanation is not None and not isinstance(self.explanation, str):
            raise DatasetValidationError("ContrastGroup.explanation must be a string or None")
        if not isinstance(self.tags, tuple) or not all(isinstance(t, str) for t in self.tags):
            raise DatasetValidationError("ContrastGroup.tags must be a tuple of strings")


@dataclass(frozen=True)
class ContrastLibrary:
    """Collection of contrast groups used strictly for reflection feedback."""

    groups: list[ContrastGroup] | tuple[ContrastGroup, ...]
    version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.groups, (list, tuple)):
            raise DatasetValidationError("ContrastLibrary.groups must be a list or tuple")
        if not all(isinstance(g, ContrastGroup) for g in self.groups):
            raise DatasetValidationError("ContrastLibrary.groups must contain only ContrastGroup instances")
        if self.version is not None and (not isinstance(self.version, str) or not self.version.strip()):
            raise DatasetValidationError("ContrastLibrary.version must be a nonblank string or None")


@dataclass(frozen=True)
class SplitStatistics:
    """Summary statistics computed for a validated dataset partition."""

    split: str
    count: int
    label_counts: Mapping[str, Mapping[str, int]]
    label_ratios: Mapping[str, Mapping[str, float]]
    group_counts: Mapping[str, int]
    empty_input_counts: Mapping[str, int]
    language_counts: Mapping[str, int]
    length_stats: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class DatasetValidationReport:
    """Validation outcome containing non-fatal warnings, per-split stats, and isolation fingerprints."""

    warnings: tuple[str, ...]
    splits: Mapping[str, SplitStatistics]
    sample_ids_by_split: Mapping[str, tuple[str, ...]]
    input_fingerprints_by_split: Mapping[str, frozenset[str]]
    group_values_by_split: Mapping[str, Mapping[str, frozenset[str]]]
    expected_input_fields: tuple[str, ...]


def _canonicalize_value(value: Any, *, field_path: str) -> Any:
    if value is None:
        return ["null"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        return ["int", value]
    if type(value) is float:
        if not math.isfinite(value):
            raise DatasetValidationError(f"Non-finite float value in input {field_path!r}")
        return ["float", 0.0 if value == 0.0 else value]
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n").strip()
        return ["str", normalized]
    if isinstance(value, dspy.Image):
        url = getattr(value, "url", None)
        if not isinstance(url, str) or not url.strip():
            raise DatasetValidationError(
                f"dspy.Image in input {field_path!r} must have a stable nonblank content reference"
            )
        return ["dspy.Image", url.strip()]
    if isinstance(value, (list, tuple)):
        return ["seq", [_canonicalize_value(v, field_path=f"{field_path}[]") for v in value]]
    if isinstance(value, Mapping):
        items = []
        for k in sorted(value.keys(), key=str):
            if not isinstance(k, str):
                raise DatasetValidationError(
                    f"Mapping keys in input {field_path!r} must be strings, got {type(k).__name__}"
                )
            items.append([k, _canonicalize_value(value[k], field_path=f"{field_path}.{k}")])
        return ["map", items]
    raise DatasetValidationError(
        f"Unsupported input value type {type(value).__name__} in field {field_path!r}"
    )


def normalize_input_fingerprint(
    example: dspy.Example,
    *,
    input_fields: Sequence[str] | None = None,
    feature_version: str | None = None,
) -> str:
    """Compute a stable SHA-256 fingerprint over normalized task inputs only.

    Excludes sample_id, entity_ids, metadata, gold labels, and historical predictions.
    """
    if not isinstance(example, dspy.Example):
        raise DatasetValidationError(f"Expected dspy.Example, got {type(example).__name__}")
    try:
        raw_inputs = dict(example.inputs())
    except ValueError as exc:
        raise DatasetValidationError("Example has no input fields marked via .with_inputs(...)") from exc
    keys = tuple(input_fields) if input_fields is not None else tuple(sorted(raw_inputs.keys()))
    if not keys:
        raise DatasetValidationError("Example has no input fields marked via .with_inputs(...)")

    payload_inputs: list[list[Any]] = []
    for key in sorted(keys):
        if key not in raw_inputs:
            raise DatasetValidationError(f"Missing input field {key!r} while computing fingerprint")
        payload_inputs.append([key, _canonicalize_value(raw_inputs[key], field_path=key)])

    envelope = {
        "feature_version": feature_version,
        "inputs": payload_inputs,
    }
    encoded = json.dumps(envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _example_input_keys(example: dspy.Example) -> tuple[str, ...]:
    try:
        return tuple(sorted(example.inputs().keys()))
    except ValueError:
        return ()


def compute_input_fingerprint(example: dspy.Example) -> str | None:
    """Return a deterministic SHA-256 fingerprint for an example's inputs.

    Uses shared `data.normalize_input_fingerprint` when `example.inputs()` is
    present, or falls back to a verified `metadata["input_fingerprint"]`.
    Returns `None` if neither is available.
    """
    metadata = example.get("metadata") if isinstance(example.get("metadata"), Mapping) else {}
    input_keys = _example_input_keys(example)
    if input_keys:
        raw_fv = metadata.get("feature_version")
        feature_version = raw_fv if isinstance(raw_fv, str) else None
        return normalize_input_fingerprint(
            example,
            input_fields=input_keys,
            feature_version=feature_version,
        )

    verified = metadata.get("input_fingerprint")
    if isinstance(verified, str) and verified.strip():
        return verified.strip()
    return None


@dataclass(frozen=True)
class InputConflict:
    target: str
    group_id: str
    rule_version: str | None
    sample_ids: tuple[str, ...]
    distinct_gold_labels: tuple[str, ...]


def same_input_conflicts(
    examples_by_id: Mapping[str, dspy.Example],
    targets: Sequence[ClassificationTarget],
) -> tuple[tuple[InputConflict, ...], int]:
    """Group validated gold by rule and input, retaining diagnostic group identities."""
    groups: dict[tuple[str | None, str], list[str]] = defaultdict(list)
    missing = 0
    for sid in sorted(examples_by_id):
        example = examples_by_id[sid]
        fp = compute_input_fingerprint(example)
        if fp is None:
            missing += 1
            continue
        metadata = example.get("metadata")
        rule = metadata.get("rule_version") if isinstance(metadata, Mapping) else None
        version = rule if isinstance(rule, str) and rule.strip() else None
        groups[version, fp].append(sid)

    conflicts = []
    repeated = [key for key, ids in groups.items() if len(ids) > 1]
    repeated.sort(key=lambda key: (key[0] or "", key[1]))
    for target in targets:
        for version, fp in repeated:
            ids = groups[version, fp]
            labels = {examples_by_id[sid][target.gold_field] for sid in ids}
            if len(labels) > 1:
                digest = hashlib.sha256(f"{target.name}:{version or ''}:{fp}".encode()).hexdigest()[
                    :12
                ]
                conflicts.append(
                    InputConflict(
                        target.name,
                        f"conflict:{target.name}:{digest}",
                        version,
                        tuple(ids),
                        tuple(sorted(labels)),
                    )
                )
    return tuple(conflicts), missing


def _validate_targets(targets: Sequence[ClassificationTarget]) -> tuple[ClassificationTarget, ...]:
    if not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)) or not targets:
        raise DatasetValidationError("targets must be a non-empty sequence of ClassificationTarget")
    seen_names: set[str] = set()
    validated: list[ClassificationTarget] = []
    for target in targets:
        if not isinstance(target, ClassificationTarget):
            raise DatasetValidationError(
                f"Every target must be a ClassificationTarget, got {type(target).__name__}"
            )
        if target.name in seen_names:
            raise DatasetValidationError(f"Duplicate target name: {target.name!r}")
        seen_names.add(target.name)
        validated.append(target)
    return tuple(validated)


def _validate_group_by(group_by: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(group_by, (tuple, list)):
        raise DatasetValidationError("group_by must be a tuple or list of nonblank strings")
    result: list[str] = []
    seen: set[str] = set()
    for key in group_by:
        if not isinstance(key, str) or not key.strip():
            raise DatasetValidationError(f"group_by key must be a nonblank string, got {key!r}")
        if key in seen:
            raise DatasetValidationError(f"Duplicate group_by key: {key!r}")
        seen.add(key)
        result.append(key)
    return tuple(result)


def _extract_example_store(example: dspy.Example) -> Mapping[str, Any]:
    return example._store


def _extract_sample_id(example: dspy.Example, *, split: str, index: int) -> str:
    store = _extract_example_store(example)
    if "sample_id" not in store:
        raise DatasetValidationError(f"{split}[{index}] is missing required field 'sample_id'")
    sample_id = store["sample_id"]
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise DatasetValidationError(
            f"{split}[{index}].sample_id must be a nonblank string, got {sample_id!r}"
        )
    return sample_id


def _extract_entity_ids(example: dspy.Example, *, split: str, index: int) -> Mapping[str, Any]:
    store = _extract_example_store(example)
    if "entity_ids" not in store or store["entity_ids"] is None:
        return {}
    entity_ids = store["entity_ids"]
    if not isinstance(entity_ids, Mapping):
        raise DatasetValidationError(
            f"{split}[{index}].entity_ids must be a mapping when present, got {type(entity_ids).__name__}"
        )
    return entity_ids


def _extract_group_value(
    example: dspy.Example,
    key: str,
    *,
    split: str,
    index: int,
    required: bool,
) -> str | None:
    entity_ids = _extract_entity_ids(example, split=split, index=index)
    store = _extract_example_store(example)

    found = False
    raw_val: Any = None
    if key in entity_ids:
        found = True
        raw_val = entity_ids[key]
    elif key in store and key not in RESERVED_DATASET_FIELDS:
        found = True
        raw_val = store[key]

    if not found or raw_val is None:
        if required:
            raise DatasetValidationError(
                f"{split}[{index}] is missing required group_by isolation key {key!r}"
            )
        return None

    if isinstance(raw_val, str):
        if not raw_val.strip():
            if required:
                raise DatasetValidationError(
                    f"{split}[{index}] has blank group_by isolation key {key!r}"
                )
            return None
        return raw_val.strip()
    if type(raw_val) is int:
        return str(raw_val)
    raise DatasetValidationError(
        f"{split}[{index}] group_by key {key!r} must be a nonblank string or int, got {type(raw_val).__name__}"
    )


def _validate_example_inputs_and_gold(
    example: dspy.Example,
    *,
    split: str,
    index: int,
    targets: Sequence[ClassificationTarget],
    expected_input_fields: tuple[str, ...] | None,
    input_spec_map: Mapping[str, InputSpec],
    program: dspy.Module | None,
    feature_version: str | None,
    inspection: _Inspection | None = None,
) -> tuple[str, dict[str, Any], dict[str, str], str]:
    if not isinstance(example, dspy.Example):
        raise DatasetValidationError(f"{split}[{index}] must be a dspy.Example, got {type(example).__name__}")

    sample_id = _extract_sample_id(example, split=split, index=index)
    # In collection mode invalid labels must not hide input or entity leakage.
    gold_map = _validate_gold(example, targets, split, index, sample_id, inspection)
    try:
        raw_inputs = dict(example.inputs())
    except ValueError:
        raw_inputs = {}
    if not raw_inputs:
        raise DatasetValidationError(
            f"{split}[{index}] (sample_id={sample_id!r}) has no input fields marked via .with_inputs(...)"
        )

    gold_fields = {t.gold_field for t in targets}
    leaked_gold = set(raw_inputs.keys()) & gold_fields
    if leaked_gold:
        raise DatasetValidationError(
            f"{split}[{index}] (sample_id={sample_id!r}) leaks gold label field(s) into inputs: "
            f"{sorted(leaked_gold)}"
        )

    leaked_reserved = set(raw_inputs.keys()) & (RESERVED_DATASET_FIELDS | {RESERVED_OUTPUT_STATUS_FIELD})
    if leaked_reserved:
        raise DatasetValidationError(
            f"{split}[{index}] (sample_id={sample_id!r}) places reserved field(s) into inputs: "
            f"{sorted(leaked_reserved)}"
        )

    input_keys = tuple(sorted(raw_inputs.keys()))
    if expected_input_fields is not None and input_keys != expected_input_fields:
        missing = sorted(set(expected_input_fields) - set(input_keys))
        extra = sorted(set(input_keys) - set(expected_input_fields))
        raise DatasetValidationError(
            f"{split}[{index}] (sample_id={sample_id!r}) input fields mismatch: "
            f"missing={missing}, extra={extra}"
        )

    for field_name, spec in input_spec_map.items():
        if field_name not in raw_inputs:
            raise DatasetValidationError(
                f"{split}[{index}] (sample_id={sample_id!r}) missing required InputSpec field {field_name!r}"
            )
        if not is_value_compatible_with_type(raw_inputs[field_name], spec.dtype):
            raise DatasetValidationError(
                f"{split}[{index}] (sample_id={sample_id!r}) input {field_name!r} has incompatible type "
                f"{type(raw_inputs[field_name]).__name__} for expected {spec.dtype!r}"
            )

    if program is not None:
        try:
            validate_program_inputs(program, raw_inputs)
        except ProgramContractError as exc:
            raise DatasetValidationError(
                f"{split}[{index}] (sample_id={sample_id!r}) inputs incompatible with program: {exc}"
            ) from exc

    try:
        fingerprint = normalize_input_fingerprint(
            example, input_fields=input_keys, feature_version=feature_version,
        )
    except DatasetValidationError as exc:
        raise DatasetValidationError(f"{split}[{index}] (sample_id={sample_id!r}): {exc}") from exc
    return sample_id, raw_inputs, gold_map, fingerprint


def _validate_gold(
    example: dspy.Example,
    targets: Sequence[ClassificationTarget],
    split: str,
    index: int,
    sample_id: str,
    inspection: _Inspection | None,
) -> dict[str, str]:
    store = _extract_example_store(example)
    gold_map: dict[str, str] = {}
    for target in targets:
        if target.gold_field not in store:
            message = (
                f"{split}[{index}] (sample_id={sample_id!r}) is missing gold field "
                f"{target.gold_field!r} for target {target.name!r}"
            )
        else:
            gold_val = store[target.gold_field]
            if isinstance(gold_val, str) and gold_val in target.labels:
                gold_map[target.name] = gold_val
                continue
            message = (
                f"{split}[{index}] (sample_id={sample_id!r}) has invalid gold label {gold_val!r} "
                f"for target {target.name!r} (allowed: {target.labels!r})"
            )
        if inspection is None:
            raise DatasetValidationError(message)
        inspection.error(message)
    return gold_map


def _compute_split_stats(
    split: str,
    examples: Sequence[dspy.Example],
    targets: Sequence[ClassificationTarget],
    group_by: Sequence[str],
    group_values: Mapping[str, frozenset[str]],
    input_fields: Sequence[str],
) -> SplitStatistics:
    count = len(examples)
    label_counts: dict[str, dict[str, int]] = {
        t.name: {lbl: 0 for lbl in t.labels} for t in targets
    }
    empty_inputs: dict[str, int] = {name: 0 for name in input_fields}
    str_lengths: dict[str, list[int]] = {name: [] for name in input_fields}
    language_counts: Counter[str] = Counter()

    for ex in examples:
        store = _extract_example_store(ex)
        for target in targets:
            label_counts[target.name][store[target.gold_field]] += 1

        inputs = dict(ex.inputs())
        for name in input_fields:
            val = inputs.get(name)
            if val is None or (isinstance(val, str) and val == ""):
                empty_inputs[name] += 1
            if isinstance(val, str):
                str_lengths[name].append(len(val))

        metadata = store.get("metadata")
        if isinstance(metadata, Mapping):
            lang = metadata.get("language")
            if isinstance(lang, str) and lang.strip():
                language_counts[lang.strip()] += 1

    label_ratios: dict[str, dict[str, float]] = {
        t.name: {
            lbl: (label_counts[t.name][lbl] / count if count else 0.0)
            for lbl in t.labels
        }
        for t in targets
    }
    group_counts = {key: len(group_values.get(key, frozenset())) for key in group_by}
    length_stats: dict[str, dict[str, float]] = {}
    for name, lengths in str_lengths.items():
        if lengths:
            length_stats[name] = {
                "min": float(min(lengths)),
                "max": float(max(lengths)),
                "mean": float(sum(lengths) / len(lengths)),
            }

    return SplitStatistics(
        split=split,
        count=count,
        label_counts=label_counts,
        label_ratios=label_ratios,
        group_counts=group_counts,
        empty_input_counts=empty_inputs,
        language_counts=dict(language_counts),
        length_stats=length_stats,
    )


def _collect_split_warnings(
    split: str,
    stats: SplitStatistics,
    targets: Sequence[ClassificationTarget],
    fp_to_examples: Mapping[str, list[dspy.Example]],
    has_entity_ids: bool,
    group_by: Sequence[str],
) -> list[str]:
    warnings: list[str] = []

    duplicates = [entries for entries in fp_to_examples.values() if len(entries) > 1]
    if duplicates:
        warnings.append(
            f"Split {split!r} contains {len(duplicates)} duplicate normalized input group(s)"
        )
        conflicts, _ = same_input_conflicts(
            {ex.sample_id: ex for entries in duplicates for ex in entries}, targets
        )
        for conflict in conflicts:
            warnings.append(
                f"Split {split!r} target {conflict.target!r} rule_version={conflict.rule_version!r} "
                f"has identical inputs with conflicting labels {conflict.distinct_gold_labels!r} "
                f"for sample_ids={conflict.sample_ids!r}"
            )
    if has_entity_ids and not group_by:
        warnings.append(
            f"Split {split!r} provides entity_ids but group_by is empty; entity isolation is not enforced"
        )

    for target in targets:
        counts = stats.label_counts[target.name]
        ratios = stats.label_ratios[target.name]
        for label in target.labels:
            support = counts[label]
            if support < LOW_SUPPORT_THRESHOLD:
                warnings.append(
                    f"Split {split!r} target {target.name!r} label {label!r} has low support ({support})"
                )
        if len(target.labels) > 1 and stats.count >= LOW_SUPPORT_THRESHOLD:
            max_label, max_ratio = max(ratios.items(), key=lambda kv: kv[1])
            if max_ratio >= SKEW_WARNING_THRESHOLD:
                warnings.append(
                    f"Split {split!r} target {target.name!r} is heavily skewed toward {max_label!r} ({max_ratio:.1%})"
                )

    if len(stats.language_counts) > 1 and stats.count >= LOW_SUPPORT_THRESHOLD:
        total_lang = sum(stats.language_counts.values())
        max_lang, max_cnt = max(stats.language_counts.items(), key=lambda kv: kv[1])
        if total_lang and (max_cnt / total_lang) >= SKEW_WARNING_THRESHOLD:
            warnings.append(
                f"Split {split!r} language distribution is heavily skewed toward {max_lang!r} "
                f"({max_cnt / total_lang:.1%})"
            )

    return warnings


def _check_recall_objectives(
    objectives: Sequence[Any],
    validation_stats: SplitStatistics,
    targets: Sequence[ClassificationTarget],
) -> None:
    target_by_name = {t.name: t for t in targets}
    for obj in objectives:
        cls_name = type(obj).__name__.lower()
        kind = str(getattr(obj, "kind", "") or getattr(obj, "metric_type", "")).lower()
        is_recall = cls_name == "recall" or "recall" in cls_name or kind == "recall"
        if not is_recall:
            continue

        raw_target = getattr(obj, "target", None)
        target_name: str | None = None
        if isinstance(raw_target, ClassificationTarget):
            target_name = raw_target.name
        elif isinstance(raw_target, str):
            target_name = raw_target
        elif len(targets) == 1:
            target_name = targets[0].name

        label = getattr(obj, "label", None)
        if label is None:
            label = getattr(obj, "positive_label", None)

        if target_name is None or label is None:
            continue
        if target_name not in target_by_name:
            raise DatasetValidationError(
                f"Recall objective references unknown target {target_name!r}"
            )
        if label not in target_by_name[target_name].labels:
            raise DatasetValidationError(
                f"Recall objective references unknown label {label!r} for target {target_name!r}"
            )
        support = validation_stats.label_counts[target_name].get(label, 0)
        if support <= 0:
            raise DatasetValidationError(
                f"Recall objective for target {target_name!r} label {label!r} has zero support in validation split"
            )


def _validate_contrast_library(
    library: ContrastLibrary,
    *,
    inspection: _Inspection,
    targets: Sequence[ClassificationTarget],
    group_by: Sequence[str],
    expected_input_fields: tuple[str, ...] | None,
    input_spec_map: Mapping[str, InputSpec],
    program: dspy.Module | None,
    feature_version: str | None,
    train_index: Mapping[str, tuple[str, dict[str, str], dict[str, str | None]]],
    all_dataset_sample_ids: set[str],
    val_and_test_fps: set[str],
    val_and_test_groups: Mapping[str, set[str]],
) -> None:
    if not isinstance(library, ContrastLibrary):
        inspection.error(f"contrast_library must be a ContrastLibrary, got {type(library).__name__}")
        return

    target_by_name = {t.name: t for t in targets}
    seen_group_ids: set[str] = set()
    derived_or_synth_ids: set[str] = set()

    for group in library.groups:
        if group.group_id in seen_group_ids:
            inspection.error(f"Duplicate ContrastGroup.group_id: {group.group_id!r}")
        seen_group_ids.add(group.group_id)
        if group.target not in target_by_name:
            inspection.error(
                f"ContrastGroup {group.group_id!r} references unknown target {group.target!r}"
            )
            continue
        group_target = target_by_name[group.target]

        for idx, ex in enumerate(group.examples):
            split_label = f"contrast[{group.group_id}]"
            try:
                sample_id, _inputs, gold_map, fp = _validate_example_inputs_and_gold(
                    ex,
                    split=split_label,
                    index=idx,
                    targets=(group_target,),
                    expected_input_fields=expected_input_fields,
                    input_spec_map=input_spec_map,
                    program=program,
                    feature_version=feature_version,
                )
            except DatasetValidationError as exc:
                inspection.error(str(exc))
                continue

            if fp in val_and_test_fps:
                inspection.error(
                    f"ContrastGroup {group.group_id!r} sample {sample_id!r} overlaps validation/test input"
                )

            if group.source == "train":
                if sample_id not in train_index:
                    inspection.error(
                        f"ContrastGroup {group.group_id!r} (source='train') references unknown train sample_id {sample_id!r}"
                    )
                    continue
                train_fp, train_gold, train_groups = train_index[sample_id]
                if fp != train_fp:
                    inspection.error(
                        f"ContrastGroup {group.group_id!r} sample {sample_id!r} input does not match train row"
                    )
                if group_target.name in train_gold and gold_map[group_target.name] != train_gold[group_target.name]:
                    inspection.error(
                        f"ContrastGroup {group.group_id!r} sample {sample_id!r} label does not match train row"
                    )
            else:
                if sample_id in all_dataset_sample_ids:
                    requirement = "a new" if group.source == "derived" else "an independent"
                    inspection.error(
                        f"ContrastGroup {group.group_id!r} (source={group.source!r}) must use {requirement} sample_id, "
                        f"got existing {sample_id!r}"
                    )
                if sample_id in derived_or_synth_ids:
                    inspection.error(
                        f"Duplicate derived/synthetic contrast sample_id: {sample_id!r}"
                    )
                derived_or_synth_ids.add(sample_id)
            for key in group_by:
                try:
                    val = _extract_group_value(
                        ex, key, split=split_label, index=idx, required=group.source != "synthetic"
                    )
                except DatasetValidationError as exc:
                    inspection.error(str(exc))
                    continue
                if group.source == "train":
                    if val != train_groups[key]:
                        inspection.error(
                            f"ContrastGroup {group.group_id!r} sample {sample_id!r} isolation key {key!r} "
                            f"does not match train row"
                        )
                elif val is not None and val in val_and_test_groups.get(key, set()):
                    inspection.error(
                        f"ContrastGroup {group.group_id!r} sample {sample_id!r} isolation key "
                        f"{key!r}={val!r} overlaps validation/test"
                    )


def validate_dataset(
    dataset: Dataset,
    targets: Sequence[ClassificationTarget],
    *,
    require_test: bool = False,
    program: dspy.Module | None = None,
    input_specs: Sequence[InputSpec] | None = None,
    contrast_library: ContrastLibrary | None = None,
    objectives: Sequence[Any] = (),
    feature_version: str | None = None,
) -> DatasetValidationReport:
    """Validate a train/validation[/test] Dataset before search or full run.

    Enforces required partitions, unique sample_ids, input/gold boundary rules,
    per-key group_by isolation, cross-split normalized input fingerprint isolation,
    optional ContrastLibrary consistency, and Recall objective support in validation.
    """
    return _inspect_dataset(
        dataset, targets, inspection=_Inspection(collect=False), require_test=require_test,
        program=program, input_specs=input_specs, contrast_library=contrast_library,
        objectives=objectives, feature_version=feature_version,
    )


def _inspect_dataset(
    dataset: Dataset,
    targets: Sequence[ClassificationTarget],
    *,
    inspection: _Inspection,
    require_test: bool,
    program: dspy.Module | None,
    input_specs: Sequence[InputSpec] | None,
    contrast_library: ContrastLibrary | None,
    objectives: Sequence[Any],
    feature_version: str | None,
) -> DatasetValidationReport:
    if not isinstance(dataset, Dataset):
        raise DatasetValidationError(f"dataset must be a Dataset, got {type(dataset).__name__}")

    validated_targets = _validate_targets(targets)
    try:
        group_by = _validate_group_by(dataset.group_by)
    except DatasetValidationError as exc:
        inspection.error(str(exc))
        group_by = ()
    if not group_by:
        inspection.unavailable.append(
            "entity isolation: no valid group_by keys; only sample IDs and normalized inputs checked"
        )

    all_warnings: list[str] = []
    present_splits: list[tuple[str, Sequence[dspy.Example]]] = []
    for name in ("train", "validation", "test"):
        rows = getattr(dataset, name)
        if isinstance(rows, (list, tuple)) and rows:
            present_splits.append((name, rows))
        elif name != "test":
            suffix = " (empty validation must not fall back to train)" if name == "validation" else ""
            inspection.error(f"Dataset.{name} must be a non-empty list of dspy.Example{suffix}")
        elif require_test:
            inspection.error("Dataset.test must be non-empty when require_test=True")
        elif isinstance(rows, (list, tuple)):
            all_warnings.append("Dataset.test was provided as an empty list and ignored because require_test=False")
        elif rows is not None:
            inspection.error("Dataset.test must be a list of dspy.Example or None")

    input_spec_map: dict[str, InputSpec] = {}
    expected_input_fields: tuple[str, ...] | None = None
    if input_specs is not None:
        for spec in input_specs:
            if not isinstance(spec, InputSpec):
                inspection.error(f"input_specs items must be InputSpec, got {type(spec).__name__}")
                continue
            input_spec_map[spec.name] = spec
        expected_input_fields = tuple(sorted(input_spec_map.keys()))

    seen_sample_ids: dict[str, str] = {}
    sample_ids_by_split: dict[str, tuple[str, ...]] = {}
    fingerprints_by_split: dict[str, frozenset[str]] = {}
    example_ids_by_fp: dict[str, dict[str, str]] = {}
    group_values_by_split: dict[str, dict[str, frozenset[str]]] = {}
    stats_by_split: dict[str, SplitStatistics] = {}
    train_index: dict[str, tuple[str, dict[str, str], dict[str, str | None]]] = {}

    for split_name, examples in present_splits:
        split_ids: list[str] = []
        first_id_by_fp: dict[str, str] = {}
        split_groups: dict[str, set[str]] = {k: set() for k in group_by}
        fp_to_examples: dict[str, list[dspy.Example]] = defaultdict(list)
        usable: list[dspy.Example] = []
        has_entity_ids = False

        for idx, ex in enumerate(examples):
            try:
                sample_id, inputs, gold_map, fp = _validate_example_inputs_and_gold(
                    ex,
                    split=split_name,
                    index=idx,
                    targets=validated_targets,
                    expected_input_fields=expected_input_fields,
                    input_spec_map=input_spec_map,
                    program=program,
                    feature_version=feature_version,
                    inspection=inspection,
                )
            except DatasetValidationError as exc:
                inspection.error(str(exc))
                continue
            if expected_input_fields is None:
                expected_input_fields = tuple(sorted(inputs))
            if len(gold_map) == len(validated_targets):
                usable.append(ex)
                fp_to_examples[fp].append(ex)

            if sample_id in seen_sample_ids:
                prev_split = seen_sample_ids[sample_id]
                inspection.error(
                    f"Duplicate sample_id {sample_id!r} found in {split_name!r} "
                    f"(already seen in {prev_split!r}) at index {idx}"
                )
            seen_sample_ids[sample_id] = split_name
            split_ids.append(sample_id)
            first_id_by_fp.setdefault(fp, sample_id)

            try:
                entity_ids = _extract_entity_ids(ex, split=split_name, index=idx)
            except DatasetValidationError as exc:
                inspection.error(str(exc))
                continue
            has_entity_ids |= bool(entity_ids)

            row_groups: dict[str, str | None] = {}
            for key in group_by:
                try:
                    gval = _extract_group_value(ex, key, split=split_name, index=idx, required=True)
                except DatasetValidationError as exc:
                    inspection.error(str(exc))
                    row_groups[key] = None
                    continue
                assert gval is not None
                split_groups[key].add(gval)
                row_groups[key] = gval

            if split_name == "train":
                train_index[sample_id] = (fp, gold_map, row_groups)

        if len(usable) != len(examples):
            inspection.unavailable.append(
                f"{split_name}: label statistics and same_input_conflict exclude "
                f"{len(examples) - len(usable)} invalid row(s)"
            )
        if len(split_ids) != len(examples):
            inspection.unavailable.append(
                f"{split_name}: isolation excludes {len(examples) - len(split_ids)} invalid row(s)"
            )
        frozen_groups = {k: frozenset(v) for k, v in split_groups.items()}
        sample_ids_by_split[split_name] = tuple(split_ids)
        example_ids_by_fp[split_name] = first_id_by_fp
        fingerprints_by_split[split_name] = frozenset(first_id_by_fp)
        group_values_by_split[split_name] = frozen_groups

        split_stats = _compute_split_stats(
            split_name,
            usable,
            validated_targets,
            group_by,
            frozen_groups,
            expected_input_fields or (),
        )
        stats_by_split[split_name] = split_stats
        all_warnings.extend(
            _collect_split_warnings(
                split_name,
                split_stats,
                validated_targets,
                fp_to_examples,
                has_entity_ids,
                group_by,
            )
        )

    # Cross-split isolation checks: per-key group_by and normalized input fingerprints
    split_names = [name for name, _ in present_splits]
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]

            for key in group_by:
                overlap_groups = group_values_by_split[s1][key] & group_values_by_split[s2][key]
                if overlap_groups:
                    sample_val = min(overlap_groups)
                    inspection.error(
                        f"Group isolation violation for key {key!r} between {s1!r} and {s2!r}: "
                        f"{len(overlap_groups)} overlapping value(s), e.g. {sample_val!r}"
                    )

            overlap_fps = fingerprints_by_split[s1] & fingerprints_by_split[s2]
            if overlap_fps:
                shared = min(overlap_fps)
                inspection.error(
                    f"Normalized input leakage between {s1!r} and {s2!r}: "
                    f"{len(overlap_fps)} identical input(s) cross splits, e.g. sample_ids "
                    f"{example_ids_by_fp[s1][shared]!r} and {example_ids_by_fp[s2][shared]!r}"
                )

    # Recall objective validation support pre-check
    if objectives and "validation" not in stats_by_split:
        inspection.unavailable.append("objective support: missing validation split")
    else:
        for objective in objectives:
            try:
                _check_recall_objectives((objective,), stats_by_split["validation"], validated_targets)
            except DatasetValidationError as exc:
                inspection.error(str(exc))

    # ContrastLibrary validation
    if contrast_library is not None:
        val_test_fps: set[str] = set()
        val_test_groups: dict[str, set[str]] = {k: set() for k in group_by}
        for split in ("validation", "test"):
            val_test_fps.update(fingerprints_by_split.get(split, ()))
            for key, values in group_values_by_split.get(split, {}).items():
                val_test_groups[key].update(values)

        _validate_contrast_library(
            contrast_library,
            inspection=inspection,
            targets=validated_targets,
            group_by=group_by,
            expected_input_fields=expected_input_fields,
            input_spec_map=input_spec_map,
            program=program,
            feature_version=feature_version,
            train_index=train_index,
            all_dataset_sample_ids=set(seen_sample_ids.keys()),
            val_and_test_fps=val_test_fps,
            val_and_test_groups=val_test_groups,
        )

    else:
        inspection.unavailable.append("contrast integrity: contrast_library not provided")

    return DatasetValidationReport(
        warnings=tuple(all_warnings),
        splits=stats_by_split,
        sample_ids_by_split=sample_ids_by_split,
        input_fingerprints_by_split=fingerprints_by_split,
        group_values_by_split=group_values_by_split,
        expected_input_fields=expected_input_fields or (),
    )


def validate_evaluation_dataset(
    dataset: EvaluationDataset,
    targets: Sequence[ClassificationTarget],
    *,
    program: dspy.Module | None = None,
    input_specs: Sequence[InputSpec] | None = None,
    forbidden_sample_ids: Iterable[str] = (),
    forbidden_fingerprints: Iterable[str] = (),
    forbidden_groups: Mapping[str, Iterable[str]] | None = None,
    feature_version: str | None = None,
) -> DatasetValidationReport:
    """Validate a single-split EvaluationDataset for standalone evaluation or replay."""
    if not isinstance(dataset, EvaluationDataset):
        raise DatasetValidationError(
            f"dataset must be an EvaluationDataset, got {type(dataset).__name__}"
        )
    if not isinstance(dataset.split, str) or not dataset.split.strip():
        raise DatasetValidationError("EvaluationDataset.split must be a nonblank string")
    if not isinstance(dataset.examples, (tuple, list)) or len(dataset.examples) == 0:
        raise DatasetValidationError("EvaluationDataset.examples must be non-empty")

    validated_targets = _validate_targets(targets)
    group_by = _validate_group_by(dataset.group_by)

    input_spec_map: dict[str, InputSpec] = {}
    expected_input_fields: tuple[str, ...] | None = None
    if input_specs is not None:
        for spec in input_specs:
            if not isinstance(spec, InputSpec):
                raise DatasetValidationError(f"input_specs items must be InputSpec, got {type(spec).__name__}")
            input_spec_map[spec.name] = spec
        expected_input_fields = tuple(sorted(input_spec_map.keys()))

    forbid_ids = set(forbidden_sample_ids)
    forbid_fps = set(forbidden_fingerprints)
    forbid_groups: dict[str, set[str]] = {}
    for raw_key, raw_vals in (forbidden_groups or {}).items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise DatasetValidationError(
                f"forbidden_groups key must be a nonblank string, got {raw_key!r}"
            )
        forbid_groups[raw_key] = {str(v).strip() for v in raw_vals}

    required_group_keys = tuple(dict.fromkeys((*group_by, *forbid_groups.keys())))

    seen_ids: set[str] = set()
    split_ids: list[str] = []
    split_fps: set[str] = set()
    split_groups: dict[str, set[str]] = {k: set() for k in required_group_keys}
    fp_to_examples: dict[str, list[dspy.Example]] = defaultdict(list)
    has_entity_ids = False

    for idx, ex in enumerate(dataset.examples):
        sample_id, inputs, _gold_map, fp = _validate_example_inputs_and_gold(
            ex,
            split=dataset.split,
            index=idx,
            targets=validated_targets,
            expected_input_fields=expected_input_fields,
            input_spec_map=input_spec_map,
            program=program,
            feature_version=feature_version,
        )
        if expected_input_fields is None:
            expected_input_fields = tuple(sorted(inputs))
        if sample_id in seen_ids:
            raise DatasetValidationError(
                f"Duplicate sample_id {sample_id!r} in evaluation split {dataset.split!r}"
            )
        if sample_id in forbid_ids:
            raise DatasetValidationError(
                f"Evaluation sample_id {sample_id!r} overlaps forbidden isolation manifest"
            )
        if fp in forbid_fps:
            raise DatasetValidationError(
                f"Evaluation sample {sample_id!r} normalized input overlaps forbidden isolation manifest"
            )
        seen_ids.add(sample_id)
        split_ids.append(sample_id)
        split_fps.add(fp)
        fp_to_examples[fp].append(ex)

        entity_ids = _extract_entity_ids(ex, split=dataset.split, index=idx)
        if entity_ids:
            has_entity_ids = True

        for key in required_group_keys:
            gval = _extract_group_value(ex, key, split=dataset.split, index=idx, required=True)
            assert gval is not None
            if gval in forbid_groups.get(key, set()):
                raise DatasetValidationError(
                    f"Evaluation sample {sample_id!r} isolation key {key!r}={gval!r} "
                    f"overlaps forbidden isolation manifest"
                )
            split_groups[key].add(gval)

    assert expected_input_fields is not None
    frozen_groups = {k: frozenset(v) for k, v in split_groups.items()}
    split_stats = _compute_split_stats(
        dataset.split,
        dataset.examples,
        validated_targets,
        required_group_keys,
        frozen_groups,
        expected_input_fields,
    )
    warnings = _collect_split_warnings(
        dataset.split,
        split_stats,
        validated_targets,
        fp_to_examples,
        has_entity_ids,
        required_group_keys,
    )
    return DatasetValidationReport(
        warnings=tuple(warnings),
        splits={dataset.split: split_stats},
        sample_ids_by_split={dataset.split: tuple(split_ids)},
        input_fingerprints_by_split={dataset.split: frozenset(split_fps)},
        group_values_by_split={dataset.split: frozen_groups},
        expected_input_fields=expected_input_fields,
    )


__all__ = [
    "ContrastGroup",
    "ContrastLibrary",
    "DatasetValidationError",
    "DatasetValidationReport",
    "SplitStatistics",
    "normalize_input_fingerprint",
    "validate_dataset",
    "validate_evaluation_dataset",
]
