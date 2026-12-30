"""Values shared by evaluation, search and task persistence."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import dspy
from dspy.clients.base_lm import BaseLM

_MODEL_FIELDS = ("temperature", "top_p", "max_tokens", "reasoning_effort", "seed")
_EXTRA_OPTIONS = frozenset({"frequency_penalty", "presence_penalty", "stop"})
_REASONING_EFFORTS = frozenset({"none", "off", "minimal", "low", "medium", "high", "xhigh", "max"})


def _require_nonblank_str(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _validate_predictor_options(config: Mapping[str, Any]) -> None:
    """DSPy merges predictor kwargs over LM defaults, even for cache and fan-out."""
    if not isinstance(config, Mapping) or config:
        raise ValueError("Predictor config cannot override ModelProfile settings")


def _model_setting(name: str, value: Any, minimum: int, maximum: int) -> float:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


def _freeze_extra_options(options: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(options, Mapping):
        raise TypeError("extra_options must be a mapping")
    frozen: dict[str, Any] = {}
    for name, value in options.items():
        if isinstance(value, (dspy.Module, BaseLM)):
            raise TypeError("Live model or module is forbidden in ModelProfile")
        if type(name) is not str or name not in _EXTRA_OPTIONS:
            raise ValueError("Forbidden key in ModelProfile.extra_options (unknown or reserved)")
        if name == "stop":
            stops = (value,) if type(value) is str else value
            if not isinstance(stops, (tuple, list)) or not stops or any(
                type(item) is not str or not item or "://" in item or item.startswith("//")
                for item in stops
            ):
                raise ValueError("stop must contain non-empty, non-URL strings")
            frozen[name] = value if type(value) is str else tuple(stops)
        else:
            _model_setting(name, value, -2, 2)
            frozen[name] = value
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class ModelProfile:
    """Immutable declarative model behavioral specification without credentials or URLs."""

    profile_id: str
    endpoint_id: str
    model: str
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    seed: int | None = None
    adapter_strategy: str | None = None
    extra_options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        for name in ("profile_id", "endpoint_id", "model"):
            value = _require_nonblank_str(name, getattr(self, name))
            if re.search(r"//|[\\?#@\s]|^[a-zA-Z][a-zA-Z0-9+.-]*:/", value):
                raise ValueError(f"{name} must be a logical identifier, not a URL")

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

        if self.adapter_strategy is not None:
            _require_nonblank_str("adapter_strategy", self.adapter_strategy)
            if self.adapter_strategy != "json":
                raise ValueError("Only the json adapter_strategy is supported")

        object.__setattr__(self, "extra_options", _freeze_extra_options(self.extra_options))

    def _generation_options(self) -> dict[str, Any]:
        """Normalize behavior without losing the exact declaration stored in v2."""
        options = {k: getattr(self, k) for k in _MODEL_FIELDS if getattr(self, k) is not None}
        if self.reasoning_effort == "none":
            options["reasoning_effort"] = "off"
        for name in ("temperature", "top_p"):
            if options.get(name) == 0:
                options[name] = 0.0  # -0.0 has identical sampling behavior.
        for name, value in self.extra_options.items():
            if name == "stop":
                options[name] = (value,) if type(value) is str else value
            else:
                options[name] = float(value) or 0.0
        return options

    @property
    def model_fingerprint(self) -> str:
        """Deterministic SHA-256 digest of behavioral model fields (excludes profile_id)."""
        return self._fingerprint(declared=False)

    def _matches_program_digest(self, digest: str) -> bool:
        # Original v2 Programs hashed the exact declaration, including numeric spelling
        # and scalar stop. Never infer alternative declarations or reuse this for evidence.
        return digest == self.model_fingerprint or digest == self._fingerprint(declared=True)

    def _fingerprint(self, *, declared: bool) -> str:
        if declared:
            options = {k: getattr(self, k) for k in _MODEL_FIELDS} | dict(self.extra_options)
        else:
            options = self._generation_options()
        payload = {
            "endpoint_id": self.endpoint_id,
            "model": self.model,
            **{k: options.get(k) for k in _MODEL_FIELDS},
            # Explicit json and the v2 default denote the same controlled adapter.
            "adapter_strategy": self.adapter_strategy if declared else None,
            "extra_options": {k: options[k] for k in self.extra_options},
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Program:
    """Immutable executable unit binding a ClassificationSpec and ModelProfile."""

    program_id: str
    spec_id: str
    model_profile_id: str
    spec_digest: str
    model_profile_digest: str

    def __post_init__(self) -> None:
        _require_nonblank_str("program_id", self.program_id)
        _require_nonblank_str("spec_id", self.spec_id)
        _require_nonblank_str("model_profile_id", self.model_profile_id)
        _require_nonblank_str("spec_digest", self.spec_digest)
        _require_nonblank_str("model_profile_digest", self.model_profile_digest)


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
