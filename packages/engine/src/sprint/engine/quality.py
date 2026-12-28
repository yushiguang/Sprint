"""Offline checks for classification snapshots and diagnostic label conflicts."""

from __future__ import annotations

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
