"""Values shared by evaluation, search and task persistence."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import dspy


@dataclass(frozen=True)
class ClassificationTarget:
    name: str
    labels: tuple[str, ...]
    gold_field: str = "label"
    prediction_field: str = "label"

    def __post_init__(self):
        if not self.labels or len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be nonempty and unique")
        if not all(
            isinstance(k, str) and k.strip()
            for k in (self.name, self.gold_field, self.prediction_field, *self.labels)
        ):
            raise ValueError("target names, fields and labels must be nonblank strings")


@dataclass(frozen=True)
class EvaluationDataset:
    examples: tuple[dspy.Example, ...]
    split: str
    version: str | None = None
    group_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Dataset:
    train: list[dspy.Example]
    validation: list[dspy.Example]
    test: list[dspy.Example] | None = None
    version: str | None = None
    group_by: tuple[str, ...] = ()

    def partition(self, split: str) -> EvaluationDataset:
        if split not in ("train", "validation", "test") or not getattr(self, split):
            raise ValueError(f"missing or empty partition: {split}")
        return EvaluationDataset(tuple(getattr(self, split)), split, self.version, self.group_by)


@dataclass(frozen=True)
class EvaluationPolicy:
    scorers: Mapping[str, Any] = field(default_factory=dict)
    aggregator: Any = None
    objectives: tuple[Any, ...] = ()
    feedback: Any = None
    additional_metrics: tuple[Any, ...] = ()


@dataclass(frozen=True)
class GEPAConfig:
    max_metric_calls: int
    reflection_minibatch_size: int = 3
    candidate_selection_strategy: str = "pareto"
    frontier_type: str = "instance"
    component_selector: str = "round_robin"
    use_merge: bool = False
    max_merge_invocations: int = 5
    reflection: Any = None
    seed: int = 0


@dataclass(frozen=True)
class ClassificationTask:
    program: dspy.Module
    targets: tuple[ClassificationTarget, ...]
    dataset: Dataset
    evaluation: EvaluationPolicy
    optimizer: GEPAConfig
    contrast_library: Any = None


@dataclass(frozen=True)
class RuntimeConfig:
    num_threads: int = 1
    evaluation_num_threads: int | None = None
    capture_search_predictions: bool = False

    def __post_init__(self):
        if type(self.capture_search_predictions) is not bool:
            raise TypeError("capture_search_predictions must be a bool")
        for n in (self.num_threads, self.evaluation_num_threads):
            if n is not None and (type(n) is not int or n < 1):
                raise ValueError("thread counts must be positive integers")
        if self.num_threads != 1:
            raise ValueError("parallel search disabled until slow-task isolation is verified")
