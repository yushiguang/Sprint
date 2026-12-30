"""Values shared by evaluation, search and task persistence."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import dspy
from dspy.clients.base_lm import BaseLM

_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_FORBIDDEN_MODEL_OPTION_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "api_key_env",
        "base_url",
        "baseurl",
        "api_base",
        "apibase",
        "url",
        "endpoint",
        "endpoint_url",
        "host",
        "headers",
        "default_headers",
        "token",
        "access_token",
        "auth_token",
        "oauth_token",
        "bearer",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "authorization",
        "proxy_authorization",
        "cookie",
        "set_cookie",
        "credential",
        "credentials",
        "x_api_key",
        "http_client",
        "client",
        "transport",
        "lm",
        "engine",
    }
)
_FORBIDDEN_MODEL_OPTION_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "token",
    "authorization",
    "cookie",
    "credential",
    "base_url",
    "api_base",
    "endpoint_url",
    "headers",
)


def _require_nonblank_str(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _is_forbidden_model_option_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if normalized in _FORBIDDEN_MODEL_OPTION_KEYS:
        return True
    return any(sub in normalized for sub in _FORBIDDEN_MODEL_OPTION_SUBSTRINGS)


def _freeze_model_option_value(value: Any, *, path: str) -> Any:
    if value is None or type(value) in (bool, int, str):
        if type(value) is str and _URL_SCHEME_RE.match(value.strip()):
            raise ValueError(f"URL values are forbidden in ModelProfile at {path}")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is forbidden in ModelProfile at {path}")
        return value
    if isinstance(value, (dspy.Module, BaseLM)):
        raise TypeError(f"Live model or module is forbidden in ModelProfile at {path}")
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_model_option_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        )
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str or not k.strip():
                raise ValueError(f"ModelProfile option keys must be nonblank strings at {path}")
            if _is_forbidden_model_option_key(k):
                raise ValueError(f"Forbidden key {k!r} in ModelProfile at {path}")
            frozen[k] = _freeze_model_option_value(v, path=f"{path}.{k}")
        return MappingProxyType(frozen)
    raise ValueError(
        f"Unsupported non-JSON value of type {type(value).__name__!r} in ModelProfile at {path}"
    )


def _to_plain_json(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_plain_json(item) for item in value]
    if isinstance(value, Mapping):
        return {k: _to_plain_json(v) for k, v in sorted(value.items())}
    raise ValueError(f"Unsupported value type {type(value).__name__!r} for fingerprinting")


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
        _require_nonblank_str("profile_id", self.profile_id)
        _require_nonblank_str("endpoint_id", self.endpoint_id)
        _require_nonblank_str("model", self.model)
        if _URL_SCHEME_RE.match(self.endpoint_id.strip()) or "://" in self.endpoint_id:
            raise ValueError("endpoint_id must be a logical identifier, not a URL")
        if _URL_SCHEME_RE.match(self.model.strip()) or "://" in self.model:
            raise ValueError("model must be a model or deployment identifier, not a URL")

        if self.temperature is not None:
            if (
                isinstance(self.temperature, bool)
                or not isinstance(self.temperature, (int, float))
                or not math.isfinite(float(self.temperature))
                or float(self.temperature) < 0.0
            ):
                raise ValueError("temperature must be a finite non-negative float or None")
            object.__setattr__(self, "temperature", float(self.temperature))

        if self.top_p is not None:
            if (
                isinstance(self.top_p, bool)
                or not isinstance(self.top_p, (int, float))
                or not math.isfinite(float(self.top_p))
                or not (0.0 <= float(self.top_p) <= 1.0)
            ):
                raise ValueError("top_p must be a finite float in [0.0, 1.0] or None")
            object.__setattr__(self, "top_p", float(self.top_p))

        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer or None")

        if self.reasoning_effort is not None:
            _require_nonblank_str("reasoning_effort", self.reasoning_effort)
            if _URL_SCHEME_RE.match(self.reasoning_effort.strip()):
                raise ValueError("reasoning_effort must not be a URL")

        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer or None")

        if self.adapter_strategy is not None:
            _require_nonblank_str("adapter_strategy", self.adapter_strategy)
            if _URL_SCHEME_RE.match(self.adapter_strategy.strip()):
                raise ValueError("adapter_strategy must not be a URL")

        if not isinstance(self.extra_options, Mapping):
            raise TypeError("extra_options must be a mapping")
        frozen_options = _freeze_model_option_value(self.extra_options, path="extra_options")
        object.__setattr__(self, "extra_options", frozen_options)

    @property
    def model_fingerprint(self) -> str:
        """Deterministic SHA-256 digest of behavioral model fields (excludes profile_id)."""
        payload = {
            "endpoint_id": self.endpoint_id,
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "seed": self.seed,
            "adapter_strategy": self.adapter_strategy,
            "extra_options": _to_plain_json(self.extra_options),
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
