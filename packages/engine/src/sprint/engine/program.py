"""Classification program specification, builder, custom validation and controlled JSON adapter."""

from __future__ import annotations

import inspect
import json
import math
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args, get_origin

import dspy
from dspy.adapters.json_adapter import JSONAdapter
from dspy.adapters.utils import parse_value
from dspy.clients.base_lm import BaseLM
from dspy.dsp.utils.settings import settings
from dspy.lm15 import Message, Response, TextPart, Usage
from pydantic_core import PydanticUndefined

from ._contracts import ClassificationTarget, _validate_predictor_options
from .results import PredictionStatus

RESERVED_OUTPUT_STATUS_FIELD = "output_status"
RESERVED_DATASET_FIELDS = frozenset({"sample_id", "entity_ids", "metadata"})
DEFAULT_RATIONALE_INSTRUCTIONS = (
    "In one concise sentence, state the decisive evidence or missing information."
)
DEFAULT_CONFIDENCE_INSTRUCTIONS = (
    "Confidence score between 0 and 1 for the selected label."
)

_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_FORBIDDEN_CONFIG_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "api_key_env",
        "api_base",
        "apibase",
        "base_url",
        "baseurl",
        "endpoint_url",
        "token",
        "access_token",
        "auth_token",
        "refresh_token",
        "oauth_token",
        "bearer",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "authorization",
        "proxy_authorization",
        "headers",
        "default_headers",
        "credentials",
        "credential",
        "cookie",
        "set_cookie",
        "x_api_key",
        "http_client",
        "transport",
        "lm",
        "engine",
    }
)
_FORBIDDEN_CONFIG_SUBSTRINGS = (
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

_BASE_TYPE_TO_ID: dict[Any, str] = {
    str: "str",
    int: "int",
    float: "float",
    bool: "bool",
    dspy.Image: "dspy.Image",
}
_ID_TO_BASE_TYPE: dict[str, Any] = {v: k for k, v in _BASE_TYPE_TO_ID.items()}

SUPPORTED_INPUT_TYPES: frozenset[Any] = frozenset(
    {
        str,
        int,
        float,
        bool,
        dspy.Image,
        str | None,
        int | None,
        float | None,
        bool | None,
        dspy.Image | None,
    }
)


class ProgramContractError(ValueError):
    """Raised when a program specification, structure, or adapter contract is invalid."""


def type_to_id(dtype: Any) -> str:
    """Convert a supported Python annotation to a stable, serializable type identifier."""
    if dtype in _BASE_TYPE_TO_ID:
        return _BASE_TYPE_TO_ID[dtype]

    origin = get_origin(dtype)
    if origin is Literal:
        args = get_args(dtype)
        if not args or not all(isinstance(a, str) for a in args):
            raise ProgramContractError(
                f"Only string Literal annotations are supported, got {dtype!r}"
            )
        return "Literal"

    if origin is not None:
        args = get_args(dtype)
        if type(None) in args:
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1 and non_none[0] in _BASE_TYPE_TO_ID:
                return f"{_BASE_TYPE_TO_ID[non_none[0]]}|None"

    raise ProgramContractError(f"Unsupported field type: {dtype!r}")


def id_to_type(type_id: str, *, allowed_values: Sequence[str] | None = None) -> Any:
    """Resolve a serialized type identifier back to a Python annotation without code execution."""
    if type_id == "Literal":
        if not allowed_values or not all(isinstance(v, str) for v in allowed_values):
            raise ProgramContractError(
                "Literal type identifier requires non-empty string allowed_values"
            )
        return Literal[tuple(allowed_values)]

    if type_id in _ID_TO_BASE_TYPE:
        return _ID_TO_BASE_TYPE[type_id]

    if type_id.endswith("|None"):
        base_id = type_id[:-5]
        if base_id in _ID_TO_BASE_TYPE:
            return _ID_TO_BASE_TYPE[base_id] | None

    raise ProgramContractError(f"Unsupported type identifier: {type_id!r}")


def is_value_compatible_with_type(value: Any, annotation: Any) -> bool:
    """Strictly check whether a runtime value matches a supported field annotation."""
    origin = get_origin(annotation)
    if origin is Literal:
        args = get_args(annotation)
        return isinstance(value, str) and value in args

    if origin is not None:
        args = get_args(annotation)
        if type(None) in args:
            if value is None:
                return True
            non_none = [a for a in args if a is not type(None)]
            return any(is_value_compatible_with_type(value, a) for a in non_none)

    if annotation is bool:
        return type(value) is bool
    if annotation is int:
        return type(value) is int
    if annotation is float:
        return (
            type(value) in (int, float)
            and math.isfinite(float(value))
        )
    if annotation is str:
        return isinstance(value, str)
    if annotation is dspy.Image:
        return isinstance(value, dspy.Image)
    return isinstance(value, annotation) if isinstance(annotation, type) else False


def validate_safe_config(config: Mapping[str, Any], *, context: str = "config") -> dict[str, Any]:
    """Validate that predictor or factory config contains only JSON-safe values and no credentials."""
    if not isinstance(config, Mapping):
        raise ProgramContractError(f"{context} must be a mapping")
    cleaned: dict[str, Any] = {}
    for key, value in config.items():
        if not isinstance(key, str) or not key.strip():
            raise ProgramContractError(f"{context} keys must be nonblank strings")
        lowered = key.strip().lower().replace("-", "_")
        if lowered in _FORBIDDEN_CONFIG_KEYS or any(
            secret in lowered for secret in _FORBIDDEN_CONFIG_SUBSTRINGS
        ):
            raise ProgramContractError(f"Credential or runtime key {key!r} is forbidden in {context}")
        cleaned[key] = _validate_json_value(value, context=f"{context}.{key}")
    return cleaned


def _validate_json_value(value: Any, *, context: str) -> Any:
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is str:
        if _URL_SCHEME_RE.match(value.strip()):
            raise ProgramContractError(f"URL value is forbidden in {context}")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ProgramContractError(f"Non-finite float in {context}")
        return value
    if isinstance(value, (list, tuple)):
        return [_validate_json_value(item, context=f"{context}[]") for item in value]
    if isinstance(value, Mapping):
        return validate_safe_config(value, context=context)
    raise ProgramContractError(
        f"Unsupported non-JSON value of type {type(value).__name__} in {context}"
    )


@dataclass(frozen=True)
class InputSpec:
    """Declarative specification for a single program input field."""

    name: str
    dtype: Any = str
    description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or not self.name.isidentifier():
            raise ProgramContractError(f"InputSpec name must be a valid identifier: {self.name!r}")
        if self.name == RESERVED_OUTPUT_STATUS_FIELD:
            raise ProgramContractError(
                f"InputSpec name {self.name!r} collides with reserved status key"
            )
        if self.name in RESERVED_DATASET_FIELDS:
            raise ProgramContractError(
                f"InputSpec name {self.name!r} collides with reserved dataset metadata field"
            )
        if self.dtype not in SUPPORTED_INPUT_TYPES:
            # Verify via type_to_id for informative error
            type_to_id(self.dtype)
            if self.dtype not in SUPPORTED_INPUT_TYPES:
                raise ProgramContractError(f"Unsupported InputSpec dtype: {self.dtype!r}")
        if self.description is not None and not isinstance(self.description, str):
            raise ProgramContractError("InputSpec description must be a string or None")


@dataclass(frozen=True)
class ClassificationProgramSpec:
    """Declarative builder specification for a standard single-target classifier."""

    instructions: str
    inputs: tuple[InputSpec, ...]
    target: ClassificationTarget
    enable_rationale_output: bool = False
    rationale_instructions: str | None = None
    enable_confidence_output: bool = False
    rationale_field: str = "rationale"
    confidence_field: str = "confidence"

    def __post_init__(self) -> None:
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ProgramContractError("instructions must be a nonblank string")
        if not isinstance(self.inputs, tuple) or not self.inputs:
            raise ProgramContractError("inputs must be a non-empty tuple of InputSpec")
        if not all(isinstance(spec, InputSpec) for spec in self.inputs):
            raise ProgramContractError("every item in inputs must be an InputSpec")
        if not isinstance(self.target, ClassificationTarget):
            raise ProgramContractError("target must be a ClassificationTarget")
        if not isinstance(self.enable_rationale_output, bool):
            raise ProgramContractError("enable_rationale_output must be a bool")
        if not isinstance(self.enable_confidence_output, bool):
            raise ProgramContractError("enable_confidence_output must be a bool")

        if self.rationale_instructions is not None:
            if not isinstance(self.rationale_instructions, str):
                raise ProgramContractError("rationale_instructions must be a string or None")
            if not self.enable_rationale_output:
                if self.rationale_instructions.strip():
                    raise ProgramContractError(
                        "rationale_instructions cannot be set when enable_rationale_output is False"
                    )
            elif not self.rationale_instructions.strip():
                raise ProgramContractError("rationale_instructions cannot be blank when provided")

        for field_name, label in (
            (self.target.prediction_field, "target.prediction_field"),
            (self.rationale_field, "rationale_field"),
            (self.confidence_field, "confidence_field"),
        ):
            if not isinstance(field_name, str) or not field_name.isidentifier():
                raise ProgramContractError(f"{label} must be a valid identifier: {field_name!r}")
            if field_name == RESERVED_OUTPUT_STATUS_FIELD:
                raise ProgramContractError(
                    f"{label} cannot use reserved field name {RESERVED_OUTPUT_STATUS_FIELD!r}"
                )

        input_names = [item.name for item in self.inputs]
        if len(set(input_names)) != len(input_names):
            raise ProgramContractError(f"Duplicate input field names: {input_names}")

        output_names: list[str] = []
        if self.enable_rationale_output:
            output_names.append(self.rationale_field)
        output_names.append(self.target.prediction_field)
        if self.enable_confidence_output:
            output_names.append(self.confidence_field)

        if len(set(output_names)) != len(output_names):
            raise ProgramContractError(f"Duplicate output field names: {output_names}")

        overlap = set(input_names) & set(output_names)
        if overlap:
            raise ProgramContractError(
                f"Input and output field names must not collide: {sorted(overlap)}"
            )


class ClassificationProgramBuilder:
    """Builds standard dspy.Predict classification programs from ClassificationProgramSpec."""

    @staticmethod
    def build_signature(spec: ClassificationProgramSpec) -> type[dspy.Signature]:
        """Construct a dynamic DSPy Signature without generating Python source code."""
        if not isinstance(spec, ClassificationProgramSpec):
            raise ProgramContractError("spec must be a ClassificationProgramSpec")

        fields: dict[str, tuple[Any, Any]] = {}
        for inp in spec.inputs:
            if inp.description is not None:
                fields[inp.name] = (inp.dtype, dspy.InputField(desc=inp.description))
            else:
                fields[inp.name] = (inp.dtype, dspy.InputField())

        if spec.enable_rationale_output:
            rationale_desc = spec.rationale_instructions or DEFAULT_RATIONALE_INSTRUCTIONS
            fields[spec.rationale_field] = (
                str,
                dspy.OutputField(desc=rationale_desc, default=""),
            )

        label_annotation: Any = Literal.__getitem__(spec.target.labels)
        fields[spec.target.prediction_field] = (label_annotation, dspy.OutputField())

        if spec.enable_confidence_output:
            confidence = dspy.OutputField(
                desc=DEFAULT_CONFIDENCE_INSTRUCTIONS, default=None, ge=0, le=1
            )
            # Runtime role metadata, independent of the caller's field name.
            confidence.json_schema_extra["sprint_confidence"] = True
            fields[spec.confidence_field] = (float | None, confidence)

        return dspy.Signature(fields, instructions=spec.instructions)

    @classmethod
    def build(
        cls,
        spec: ClassificationProgramSpec,
        **predict_config: Any,
    ) -> dspy.Predict:
        """Build a fresh dspy.Predict configured with the specification's Signature."""
        safe_config = validate_safe_config(predict_config, context="predict_config")
        signature = cls.build_signature(spec)
        return dspy.Predict(signature, **safe_config)


def build_classification_program(
    spec: ClassificationProgramSpec,
    **predict_config: Any,
) -> dspy.Predict:
    """Convenience entry point for ClassificationProgramBuilder.build."""
    return ClassificationProgramBuilder.build(spec, **predict_config)


def describe_predictor_contract(
    signature: type[dspy.Signature],
    *,
    targets: Sequence[ClassificationTarget] = (),
) -> str:
    """Generate a fixed execution contract note for reflection from a predictor's Signature."""
    target_by_pred_field = {t.prediction_field: t for t in targets}

    input_parts: list[str] = []
    for name, info in signature.input_fields.items():
        desc = (info.json_schema_extra or {}).get("desc")
        if desc and desc != f"${{{name}}}":
            input_parts.append(f"{name} ({desc})")
        else:
            input_parts.append(name)

    output_parts: list[str] = []
    for name, info in signature.output_fields.items():
        if name in target_by_pred_field:
            labels = ", ".join(target_by_pred_field[name].labels)
            output_parts.append(f"{name} (one of: {labels})")
        elif get_origin(info.annotation) is Literal:
            labels = ", ".join(str(a) for a in get_args(info.annotation))
            output_parts.append(f"{name} (one of: {labels})")
        else:
            desc = (info.json_schema_extra or {}).get("desc")
            if desc and desc != f"${{{name}}}":
                output_parts.append(f"{name} ({desc})")
            else:
                output_parts.append(name)

    return (
        f"Inputs: {', '.join(input_parts)}.\n"
        f"Outputs in order: {', '.join(output_parts)}.\n"
        "The framework defines fields and serialization. Improve the decision rules.\n"
        "Do not add output fields or repeat JSON formatting instructions."
    )


@dataclass(frozen=True)
class AuxiliaryDiagnostic:
    """Diagnostic record emitted when an optional auxiliary output field is discarded."""

    predictor_name: str | None
    field_name: str
    reason: str


@dataclass(frozen=True)
class PredictorOutputContract:
    """Controlled output parsing contract for a registered classification predictor."""

    input_fields: tuple[str, ...]
    output_fields: tuple[str, ...]
    label_fields: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    required_typed_fields: Mapping[str, Any] = field(default_factory=dict)
    optional_rationale_fields: tuple[str, ...] = ()
    optional_confidence_fields: tuple[str, ...] = ()
    predictor_name: str | None = None

    def __post_init__(self) -> None:
        all_fields = (*self.input_fields, *self.output_fields)
        if RESERVED_OUTPUT_STATUS_FIELD in all_fields:
            raise ProgramContractError(
                f"Signature field cannot use reserved status key {RESERVED_OUTPUT_STATUS_FIELD!r}"
            )
        output_set = set(self.output_fields)
        for name, labels in self.label_fields.items():
            if name not in output_set:
                raise ProgramContractError(f"Label field {name!r} not in output_fields")
            if not labels or len(set(labels)) != len(labels):
                raise ProgramContractError(f"Allowed labels for {name!r} must be nonempty and unique")
        for name in self.required_typed_fields:
            if name not in output_set:
                raise ProgramContractError(f"Required typed field {name!r} not in output_fields")
        for name in (*self.optional_rationale_fields, *self.optional_confidence_fields):
            if name not in output_set:
                raise ProgramContractError(f"Optional field {name!r} not in output_fields")


def contract_from_signature(
    signature: type[dspy.Signature],
    *,
    targets: Sequence[ClassificationTarget] = (),
    predictor_name: str | None = None,
    rationale_fields: Sequence[str] = ("rationale",),
    confidence_fields: Sequence[str] = ("confidence",),
) -> PredictorOutputContract:
    """Build a PredictorOutputContract from a DSPy Signature and ClassificationTargets."""
    if RESERVED_OUTPUT_STATUS_FIELD in signature.fields:
        raise ProgramContractError(
            f"Signature cannot declare reserved field {RESERVED_OUTPUT_STATUS_FIELD!r}"
        )

    target_by_pred = {t.prediction_field: t for t in targets}
    label_fields: dict[str, tuple[str, ...]] = {}
    required_typed: dict[str, Any] = {}
    opt_rationales: list[str] = []
    opt_confidences: list[str] = []

    rationale_set = set(rationale_fields)
    confidence_set = set(confidence_fields)

    for name, info in signature.output_fields.items():
        origin = get_origin(info.annotation)
        if name in target_by_pred:
            target = target_by_pred[name]
            if origin is Literal:
                sig_labels = tuple(get_args(info.annotation))
                if sig_labels != target.labels:
                    raise ProgramContractError(
                        f"Signature labels {sig_labels!r} for {name!r} do not match "
                        f"target {target.name!r} labels {target.labels!r}"
                    )
            label_fields[name] = target.labels
        elif origin is Literal:
            args = get_args(info.annotation)
            if not args or not all(isinstance(a, str) for a in args):
                raise ProgramContractError(f"Unsupported Literal output field {name!r}: {args!r}")
            label_fields[name] = tuple(args)
        elif (name in confidence_set or is_confidence_field(info)) and _is_optional_float_annotation(
            info.annotation
        ):
            opt_confidences.append(name)
        elif name in rationale_set and info.default is not PydanticUndefined:
            opt_rationales.append(name)
        elif info.default is PydanticUndefined:
            extra = info.json_schema_extra or {}
            if not extra.get("IS_TYPE_UNDEFINED"):
                required_typed[name] = info.annotation
            else:
                required_typed[name] = str

    return PredictorOutputContract(
        predictor_name=predictor_name,
        input_fields=tuple(signature.input_fields.keys()),
        output_fields=tuple(signature.output_fields.keys()),
        label_fields=label_fields,
        required_typed_fields=required_typed,
        optional_rationale_fields=tuple(opt_rationales),
        optional_confidence_fields=tuple(opt_confidences),
    )


def is_confidence_field(info: Any) -> bool:
    return bool((info.json_schema_extra or {}).get("sprint_confidence"))


def _is_optional_float_annotation(annotation: Any) -> bool:
    if annotation is float:
        return True
    args = get_args(annotation)
    return bool(args) and float in args


def _reject_non_json_number(value: str) -> None:
    raise ValueError("Non-JSON numeric constant")


class ClassificationJSONAdapter(JSONAdapter):
    """JSONAdapter subclass normalizing classification responses before trace recording.

    Only signatures matching registered task contracts undergo classification normalization;
    unregistered signatures (such as GEPA's InstructionProposer) delegate to JSONAdapter.
    """

    def __init__(
        self,
        contracts: Sequence[PredictorOutputContract] = (),
        *,
        fallback_targets: Sequence[ClassificationTarget] = (),
        callbacks: list[Any] | None = None,
    ) -> None:
        super().__init__(callbacks=callbacks)
        self._contracts: tuple[PredictorOutputContract, ...] = tuple(contracts)
        self._fallback_targets: tuple[ClassificationTarget, ...] = tuple(fallback_targets)
        self._diag_lock = threading.Lock()
        self._diagnostics: list[AuxiliaryDiagnostic] = []

    def _call_preprocess(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[dspy.Signature],
        inputs: dict[str, Any],
    ) -> type[dspy.Signature]:
        # Predict has merged forward(config=...) here. Validate before JSONAdapter
        # adds its schema and DSPy consumes cache/n outside the gateway request.
        if getattr(lm.engine, "_sprint_profiled_task", False) is True:
            _validate_predictor_options(lm_kwargs)
        return super()._call_preprocess(lm, lm_kwargs, signature, inputs)

    def _prepare_response_format(self, lm, lm_kwargs, signature):
        # DSPy 3.5.1 creates a fresh model with a precomputed strict schema.
        # Keep parser defaults and persisted signature contracts unchanged.
        previous = lm_kwargs.get("response_format")
        super()._prepare_response_format(lm, lm_kwargs, signature)
        model = lm_kwargs.get("response_format")
        get_schema = getattr(model, "model_json_schema", None)
        if model is previous or get_schema is None:
            return
        schema = get_schema()
        for name in schema["required"]:
            schema["properties"][name].pop("default", None)

    @classmethod
    def for_program(
        cls,
        program: dspy.Module,
        targets: Sequence[ClassificationTarget],
        *,
        extra_contracts: Sequence[PredictorOutputContract] = (),
        callbacks: list[Any] | None = None,
    ) -> ClassificationJSONAdapter:
        """Create an adapter registered to every predictor in `program`."""
        contracts: list[PredictorOutputContract] = []
        seen_names: set[str] = set()
        for name, predictor in program.named_predictors():
            if not isinstance(predictor, dspy.Predict):
                raise ProgramContractError(
                    f"Unsupported predictor {name!r} of type {type(predictor).__name__}"
                )
            if name in seen_names:
                raise ProgramContractError(f"Duplicate predictor name: {name!r}")
            seen_names.add(name)
            contracts.append(
                contract_from_signature(
                    predictor.signature,
                    targets=targets,
                    predictor_name=name,
                )
            )
        contracts.extend(extra_contracts)
        return cls(contracts=contracts, callbacks=callbacks)

    @classmethod
    def for_targets(
        cls,
        targets: Sequence[ClassificationTarget],
        *,
        callbacks: list[Any] | None = None,
    ) -> ClassificationJSONAdapter:
        """Create an adapter matching signatures that emit any target's prediction field."""
        if not targets:
            raise ProgramContractError("targets must be non-empty")
        return cls(fallback_targets=tuple(targets), callbacks=callbacks)

    @property
    def diagnostics(self) -> tuple[AuxiliaryDiagnostic, ...]:
        with self._diag_lock:
            return tuple(self._diagnostics)

    def clear_diagnostics(self) -> None:
        with self._diag_lock:
            self._diagnostics.clear()

    def _record_diagnostic(self, predictor_name: str | None, field_name: str, reason: str) -> None:
        with self._diag_lock:
            self._diagnostics.append(
                AuxiliaryDiagnostic(
                    predictor_name=predictor_name,
                    field_name=field_name,
                    reason=reason,
                )
            )

    def _current_predictor_name(self) -> str | None:
        caller_modules = settings.caller_modules or []
        if not caller_modules:
            return None
        current = caller_modules[-1]
        if not isinstance(current, dspy.Predict):
            return None
        if len(caller_modules) == 1:
            return "self"
        root = caller_modules[0]
        if isinstance(root, dspy.Module):
            for name, pred in root.named_predictors():
                if pred is current:
                    return name
        return None

    def _resolve_contract(
        self,
        signature: type[dspy.Signature],
    ) -> PredictorOutputContract | None:
        if RESERVED_OUTPUT_STATUS_FIELD in signature.fields:
            raise ProgramContractError(
                f"Signature cannot declare reserved field {RESERVED_OUTPUT_STATUS_FIELD!r}"
            )

        in_fields = tuple(signature.input_fields.keys())
        out_fields = tuple(signature.output_fields.keys())
        predictor_name = self._current_predictor_name()

        if self._contracts:
            if predictor_name is not None:
                for contract in self._contracts:
                    if (
                        contract.predictor_name == predictor_name
                        and contract.input_fields == in_fields
                        and contract.output_fields == out_fields
                    ):
                        return contract

            shape_matches = [
                c
                for c in self._contracts
                if c.input_fields == in_fields and c.output_fields == out_fields
            ]
            if len(shape_matches) == 1:
                return shape_matches[0]
            return None

        if self._fallback_targets:
            target_pred_fields = {t.prediction_field for t in self._fallback_targets}
            if target_pred_fields & set(out_fields):
                return contract_from_signature(
                    signature,
                    targets=self._fallback_targets,
                    predictor_name=predictor_name,
                )
        return None

    def _normalize_completion(
        self,
        signature: type[dspy.Signature],
        contract: PredictorOutputContract,
        completion: str | None,
    ) -> dict[str, Any]:
        # Ignore any model-provided output_status; always synthesize from validation.
        if completion is None or not isinstance(completion, str) or not completion.strip():
            return self._failure_row(signature, PredictionStatus.FORMAT_ERROR)

        # Never salvage a truncated object, a nested object in an array, or prose
        # containing a label: the complete classification must be one JSON object.
        try:
            raw = json.loads(completion, parse_constant=_reject_non_json_number)
        except (ValueError, RecursionError):
            return self._failure_row(signature, PredictionStatus.FORMAT_ERROR)
        if not isinstance(raw, dict):
            return self._failure_row(signature, PredictionStatus.FORMAT_ERROR)

        raw = {k: v for k, v in raw.items() if k != RESERVED_OUTPUT_STATUS_FIELD}

        result: dict[str, Any] = {}
        missing_label = False
        invalid_label = False
        invalid_output = False

        # 1. Validate required label fields
        for field_name, allowed in contract.label_fields.items():
            if field_name not in raw or raw[field_name] is None:
                missing_label = True
                result[field_name] = None
            else:
                val = raw[field_name]
                if not isinstance(val, str) or val not in allowed:
                    invalid_label = True
                    result[field_name] = None
                else:
                    result[field_name] = val

        # 2. Validate required non-label typed fields (e.g. is_complete: bool in TwoStep)
        for field_name, annotation in contract.required_typed_fields.items():
            if field_name not in raw or raw[field_name] is None:
                invalid_output = True
                result[field_name] = None
            else:
                val = raw[field_name]
                ok, coerced = self._coerce_required_field(val, annotation)
                if not ok:
                    invalid_output = True
                    result[field_name] = None
                else:
                    result[field_name] = coerced

        # 3. Validate optional rationale fields (discard bad auxiliary values without invalidating label)
        for field_name in contract.optional_rationale_fields:
            info = signature.output_fields[field_name]
            default_val = "" if info.default is PydanticUndefined else info.default
            if field_name not in raw or raw[field_name] is None:
                result[field_name] = default_val
            elif isinstance(raw[field_name], str):
                result[field_name] = raw[field_name]
            else:
                self._record_diagnostic(
                    contract.predictor_name,
                    field_name,
                    f"non_string_rationale:{type(raw[field_name]).__name__}",
                )
                result[field_name] = None if default_val is None else default_val

        # 4. Validate optional confidence fields (must be finite float in [0, 1])
        for field_name in contract.optional_confidence_fields:
            if field_name not in raw or raw[field_name] is None:
                result[field_name] = None
            else:
                val = raw[field_name]
                if type(val) in (int, float) and math.isfinite(float(val)):
                    fval = float(val)
                    if 0.0 <= fval <= 1.0:
                        result[field_name] = fval
                    else:
                        self._record_diagnostic(
                            contract.predictor_name,
                            field_name,
                            "confidence_out_of_range",
                        )
                        result[field_name] = None
                else:
                    self._record_diagnostic(
                        contract.predictor_name,
                        field_name,
                        f"invalid_confidence_type:{type(val).__name__}",
                    )
                    result[field_name] = None

        # 5. Any remaining optional fields with defaults declared in signature
        for field_name, info in signature.output_fields.items():
            if field_name in result:
                continue
            if field_name not in raw or raw[field_name] is None:
                result[field_name] = None if info.default is PydanticUndefined else info.default
            else:
                try:
                    result[field_name] = parse_value(raw[field_name], info.annotation)
                except (ValueError, TypeError):
                    result[field_name] = None if info.default is PydanticUndefined else info.default

        # Priority order: FORMAT_ERROR > MISSING_LABEL > INVALID_LABEL > INVALID_OUTPUT > VALID
        if missing_label:
            status = PredictionStatus.MISSING_LABEL
        elif invalid_label:
            status = PredictionStatus.INVALID_LABEL
        elif invalid_output:
            status = PredictionStatus.INVALID_OUTPUT
        else:
            status = PredictionStatus.VALID

        result[RESERVED_OUTPUT_STATUS_FIELD] = status.value
        return result

    @staticmethod
    def _coerce_required_field(val: Any, annotation: Any) -> tuple[bool, Any]:
        if annotation is bool:
            if type(val) is bool:
                return True, val
            return False, None
        if annotation is int:
            if type(val) is int:
                return True, val
            return False, None
        if annotation is float:
            if type(val) in (int, float) and math.isfinite(float(val)):
                return True, float(val)
            return False, None
        if annotation is str:
            if isinstance(val, str):
                return True, val
            return False, None
        try:
            parsed = parse_value(val, annotation)
        except (ValueError, TypeError):
            return False, None
        return True, parsed

    @staticmethod
    def _failure_row(
        signature: type[dspy.Signature],
        status: PredictionStatus,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {name: None for name in signature.output_fields}
        row[RESERVED_OUTPUT_STATUS_FIELD] = status.value
        return row

    def parse(self, signature: type[dspy.Signature], completion: str) -> dict[str, Any]:
        contract = self._resolve_contract(signature)
        if contract is None:
            return super().parse(signature, completion)
        return self._normalize_completion(signature, contract, completion)

    def _call_postprocess(
        self,
        processed_signature: type[dspy.Signature],
        original_signature: type[dspy.Signature],
        responses: list[Response],
    ) -> list[dict[str, Any]]:
        contract = self._resolve_contract(original_signature)
        if contract is None:
            return super()._call_postprocess(processed_signature, original_signature, responses)

        from dspy.adapters.base import response_text

        values: list[dict[str, Any]] = []
        for response in responses:
            text = response_text(response)
            row = self._normalize_completion(original_signature, contract, text)
            if response.logprobs is not None:
                row["logprobs"] = response.logprobs
            values.append(row)
        return values


class _RawScriptedEngine:
    def __init__(self, texts: list[str]) -> None:
        self._iter = iter(texts)

    def complete(self, request: Any) -> Response:
        text = next(self._iter, "")
        return Response(
            id=None,
            model="probe",
            message=Message.assistant([TextPart(text)]),
            finish_reason="stop",
            usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
        )

    def close(self) -> None:
        pass


class _RawScriptedLM(BaseLM):
    """Internal offline LM returning raw text completions for contract probing."""

    def __init__(self, texts: Sequence[str]) -> None:
        engine = _RawScriptedEngine(list(texts))
        super().__init__("probe", "chat", 0.0, 1000, False, engine=engine)
        self._cache_responses = False


def validate_program_structure(
    program: dspy.Module,
    targets: Sequence[ClassificationTarget] = (),
) -> tuple[str, ...]:
    """Validate that a dspy.Module uses discoverable, copyable, named dspy.Predict predictors."""
    if not isinstance(program, dspy.Module):
        raise ProgramContractError(f"program must be a dspy.Module, got {type(program).__name__}")

    named = list(program.named_predictors())
    if not named:
        raise ProgramContractError("program must contain at least one predictor")

    names: list[str] = []
    output_fields_seen: set[str] = set()
    for name, predictor in named:
        if not isinstance(name, str) or not name.strip():
            raise ProgramContractError(f"Predictor name must be a nonblank string, got {name!r}")
        if not isinstance(predictor, dspy.Predict):
            raise ProgramContractError(
                f"Predictor {name!r} must be dspy.Predict in v1, got {type(predictor).__name__}"
            )
        if RESERVED_OUTPUT_STATUS_FIELD in predictor.signature.fields:
            raise ProgramContractError(
                f"Predictor {name!r} declares reserved field {RESERVED_OUTPUT_STATUS_FIELD!r}"
            )
        names.append(name)
        output_fields_seen.update(predictor.signature.output_fields.keys())

    if len(set(names)) != len(names):
        raise ProgramContractError(f"Predictor names must be unique, got {names}")

    # Verify deepcopy preserves predictor names and exact ordered field signatures
    try:
        cloned = program.deepcopy()
    except Exception as exc:
        raise ProgramContractError(f"program.deepcopy() failed: {exc}") from exc

    cloned_named = list(cloned.named_predictors())
    if [n for n, _ in cloned_named] != names:
        raise ProgramContractError("program.deepcopy() did not preserve predictor names and order")
    for (_, orig_pred), (_, copy_pred) in zip(named, cloned_named, strict=True):
        if tuple(orig_pred.signature.fields.keys()) != tuple(copy_pred.signature.fields.keys()):
            raise ProgramContractError("program.deepcopy() did not preserve signature field order")

    for target in targets:
        if target.prediction_field not in output_fields_seen:
            raise ProgramContractError(
                f"No predictor in program declares target prediction field {target.prediction_field!r}"
            )

    return tuple(names)


def validate_program_inputs(
    program: dspy.Module,
    sample_inputs: Mapping[str, Any],
) -> None:
    """Verify that sample inputs can be bound to program.forward (or Predict signature)."""
    if isinstance(program, dspy.Predict):
        expected = set(program.signature.input_fields.keys())
        provided = set(sample_inputs.keys())
        missing = expected - provided
        extra = provided - expected
        if missing:
            raise ProgramContractError(
                f"Missing required program input fields: {sorted(missing)}"
            )
        if extra:
            raise ProgramContractError(
                f"Unexpected extra program input fields: {sorted(extra)}"
            )
        for name, info in program.signature.input_fields.items():
            extra_meta = info.json_schema_extra or {}
            if not extra_meta.get("IS_TYPE_UNDEFINED") and not is_value_compatible_with_type(
                sample_inputs[name], info.annotation
            ):
                raise ProgramContractError(
                    f"Input {name!r} value {sample_inputs[name]!r} is incompatible with "
                    f"expected type {info.annotation!r}"
                )
        return

    sig = inspect.signature(program.forward)
    try:
        sig.bind(**sample_inputs)
    except TypeError as exc:
        raise ProgramContractError(
            f"Sample inputs {sorted(sample_inputs.keys())} cannot bind to program.forward: {exc}"
        ) from exc


def probe_program_error_propagation(
    program: dspy.Module,
    targets: Sequence[ClassificationTarget],
    sample_inputs: Mapping[str, Any],
    *,
    adapter: dspy.Adapter | None = None,
) -> None:
    """Verify offline that bad format, missing label, and invalid label propagate safely with clean traces."""
    validate_program_structure(program, targets)
    validate_program_inputs(program, sample_inputs)

    isolated = program.deepcopy()
    for _, pred in isolated.named_predictors():
        pred.lm = None

    probe_adapter = adapter or ClassificationJSONAdapter.for_program(isolated, targets)
    num_predictors = len(list(isolated.named_predictors()))
    target_pred_fields = tuple(t.prediction_field for t in targets)

    probe_cases: list[tuple[str, str, set[str]]] = [
        ("empty_response", "", {PredictionStatus.FORMAT_ERROR.value}),
        ("malformed_json", "not a json object", {PredictionStatus.FORMAT_ERROR.value}),
        ("missing_label", "{}", {PredictionStatus.MISSING_LABEL.value, PredictionStatus.INVALID_OUTPUT.value}),
        (
            "invalid_label",
            json.dumps({f: "__UNEXPECTED_SYNTHETIC_LABEL__" for f in target_pred_fields}),
            {PredictionStatus.INVALID_LABEL.value, PredictionStatus.INVALID_OUTPUT.value},
        ),
    ]

    for case_name, raw_text, allowed_statuses in probe_cases:
        lm = _RawScriptedLM([raw_text] * max(num_predictors, 1))
        trace: list[Any] = []
        try:
            with dspy.context(
                lm=lm,
                adapter=probe_adapter,
                trace=trace,
                disable_history=True,
            ):
                prediction = isolated(**sample_inputs)
        except Exception as exc:
            raise ProgramContractError(
                f"Program raised {type(exc).__name__} on synthetic {case_name} probe: {exc}"
            ) from exc

        if not isinstance(prediction, dspy.Prediction):
            raise ProgramContractError(
                f"Program must return dspy.Prediction on {case_name}, got {type(prediction).__name__}"
            )

        status = prediction.get(RESERVED_OUTPUT_STATUS_FIELD)
        if status not in allowed_statuses:
            raise ProgramContractError(
                f"Program did not propagate failure status on {case_name}: "
                f"got {status!r}, expected one of {sorted(allowed_statuses)}"
            )

        for field_name in target_pred_fields:
            if prediction.get(field_name) is not None:
                raise ProgramContractError(
                    f"Program emitted non-None {field_name!r} on failed probe {case_name}: "
                    f"{prediction.get(field_name)!r}"
                )

        if not trace:
            raise ProgramContractError(
                f"No predictor trace recorded during synthetic {case_name} probe"
            )
        for _pred_mod, _recorded_inputs, recorded_pred in trace:
            if not isinstance(recorded_pred, dspy.Prediction):
                raise ProgramContractError(
                    f"Corrupted trace entry on {case_name}: {type(recorded_pred).__name__}"
                )
            if recorded_pred.get(RESERVED_OUTPUT_STATUS_FIELD) == PredictionStatus.VALID.value:
                raise ProgramContractError(
                    f"Trace unexpectedly recorded VALID status on failed probe {case_name}"
                )


__all__ = [
    "DEFAULT_CONFIDENCE_INSTRUCTIONS",
    "DEFAULT_RATIONALE_INSTRUCTIONS",
    "RESERVED_DATASET_FIELDS",
    "RESERVED_OUTPUT_STATUS_FIELD",
    "SUPPORTED_INPUT_TYPES",
    "AuxiliaryDiagnostic",
    "ClassificationJSONAdapter",
    "ClassificationProgramBuilder",
    "ClassificationProgramSpec",
    "InputSpec",
    "PredictorOutputContract",
    "ProgramContractError",
    "build_classification_program",
    "contract_from_signature",
    "describe_predictor_contract",
    "id_to_type",
    "is_value_compatible_with_type",
    "probe_program_error_propagation",
    "type_to_id",
    "validate_program_inputs",
    "validate_program_structure",
    "validate_safe_config",
]
