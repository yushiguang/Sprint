"""Values shared by evaluation, search and task persistence."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import dspy

_MODEL_FIELDS = (
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning_effort",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "stop",
)
_REASONING_EFFORTS = frozenset({"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"})


def _require_nonblank_str(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _validate_predictor_options(config: Mapping[str, Any]) -> None:
    """DSPy merges predictor kwargs over LM defaults, even for cache and fan-out."""
    if not isinstance(config, Mapping) or config:
        raise ValueError("Predictor config cannot override InferenceSpec settings")


def _model_setting(name: str, value: Any, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


def _normalize_stop(value: Any) -> tuple[str, ...]:
    stops = (value,) if type(value) is str else value
    if not isinstance(stops, (tuple, list)) or not stops or any(
        type(item) is not str or not item or "://" in item or item.startswith("//")
        for item in stops
    ):
        raise ValueError("stop must contain non-empty, non-URL strings")
    return tuple(stops)


@dataclass(frozen=True)
class InferenceSpec:
    """Immutable pure-JSON decoding specification owned by the engine."""

    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    seed: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.temperature is not None:
            object.__setattr__(
                self, "temperature", _model_setting("temperature", self.temperature, 0, 2)
            )
        if self.top_p is not None:
            object.__setattr__(self, "top_p", _model_setting("top_p", self.top_p, 0, 1))
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer or None")
        if self.reasoning_effort is not None:
            _require_nonblank_str("reasoning_effort", self.reasoning_effort)
            if self.reasoning_effort not in _REASONING_EFFORTS:
                raise ValueError("Unsupported reasoning_effort")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")
        if self.frequency_penalty is not None:
            object.__setattr__(
                self,
                "frequency_penalty",
                _model_setting("frequency_penalty", self.frequency_penalty, -2, 2),
            )
        if self.presence_penalty is not None:
            object.__setattr__(
                self,
                "presence_penalty",
                _model_setting("presence_penalty", self.presence_penalty, -2, 2),
            )
        if self.stop is not None:
            object.__setattr__(self, "stop", _normalize_stop(self.stop))

    def _canonical_dict(self) -> dict[str, Any]:
        """Return non-None fields with canonicalized reasoning_effort and float zero."""
        options = {k: getattr(self, k) for k in _MODEL_FIELDS if getattr(self, k) is not None}
        if options.get("reasoning_effort") == "none":
            options["reasoning_effort"] = "off"
        for name in ("temperature", "top_p", "frequency_penalty", "presence_penalty"):
            if name in options and options[name] == 0:
                options[name] = 0.0
        return options

    def _generation_options(self) -> dict[str, Any]:
        return self._canonical_dict()


@dataclass(frozen=True)
class Program:
    """Immutable executable unit binding a ClassificationSpec, model_id, and InferenceSpec."""

    program_id: str
    spec_id: str
    spec_digest: str
    model_id: str
    inference: InferenceSpec = field(default_factory=InferenceSpec)

    def __post_init__(self) -> None:
        _require_nonblank_str("program_id", self.program_id)
        _require_nonblank_str("spec_id", self.spec_id)
        _require_nonblank_str("spec_digest", self.spec_digest)
        _require_nonblank_str("model_id", self.model_id)
        if not isinstance(self.inference, InferenceSpec):
            raise TypeError(
                f"inference must be an InferenceSpec, got {type(self.inference).__name__}"
            )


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
        counts = [self.num_threads]
        if self.evaluation_num_threads is not None:
            counts.append(self.evaluation_num_threads)
        for n in counts:
            if type(n) is not int or n < 1:
                raise ValueError("thread counts must be positive integers")
