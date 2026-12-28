"""Offline checks for classification snapshots and diagnostic label conflicts."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import dspy

from ._contracts import ClassificationTarget, Dataset
from .data import (
    ContrastLibrary,
    DatasetValidationError,
    SplitStatistics,
    _inspect_dataset,
    _Inspection,
)
from .program import InputSpec
from .sample_sets import compute_input_fingerprint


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


@dataclass(frozen=True)
class DataQualityReport:
    """Split statistics cover usable rows; exclusions are listed in unavailable_checks."""

    dataset_version: str | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    splits: Mapping[str, SplitStatistics]
    unavailable_checks: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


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
) -> DataQualityReport:
    """Inspect a snapshot without invoking a program or stopping at the first invalid row."""
    inspection = _Inspection(collect=True)
    try:
        report = _inspect_dataset(
            dataset,
            targets,
            inspection=inspection,
            require_test=require_test,
            program=program,
            input_specs=input_specs,
            contrast_library=contrast_library,
            objectives=objectives,
            feature_version=feature_version,
        )
    except DatasetValidationError as exc:
        # A missing dataset or target schema prevents any meaningful row checks.
        inspection.error(str(exc))
        inspection.unavailable.append("dataset checks: invalid dataset or target schema")
        report = None
    return DataQualityReport(
        dataset_version=dataset.version if isinstance(dataset, Dataset) else None,
        errors=tuple(inspection.errors),
        warnings=report.warnings if report else (),
        splits=report.splits if report else {},
        unavailable_checks=tuple(inspection.unavailable),
    )
