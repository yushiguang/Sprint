"""Safe program definition, asset export/serialization, cross-process restoration and verification."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin
from typing import Literal as TypingLiteral

import dspy
from dspy.utils import DummyLM
from pydantic_core import PydanticUndefined

from ._contracts import ClassificationTarget, InferenceSpec, Program
from .program import (
    RESERVED_OUTPUT_STATUS_FIELD,
    ClassificationProgramBuilder,
    ClassificationProgramSpec,
    InputSpec,
    ProgramContractError,
    id_to_type,
    is_value_compatible_with_type,
    type_to_id,
    validate_program_structure,
    validate_safe_config,
)
from .results import SearchCandidate

SCHEMA_VERSION = 2
DEFAULT_MAX_ASSET_BYTES = 5 * 1024 * 1024

_VALID_PROGRAM_KINDS = frozenset({"plain_predict", "standard_spec", "custom_factory"})
_ALLOWED_SPEC_KEYS = frozenset(
    {
        "spec_id",
        "schema_version",
        "search_run_id",
        "candidate_id",
        "definition_id",
        "contract",
        "predictors",
    }
)
_ALLOWED_CONTRACT_KEYS = frozenset(
    {
        "feature_version",
        "label_versions",
        "targets",
        "predictors",
        "program_kind",
        "factory_id",
        "factory_kwargs",
        "spec_data",
    }
)
_ALLOWED_PREDICTOR_CONTRACT_KEYS = frozenset({"name", "kind", "fields", "config"})
_ALLOWED_FIELD_CONTRACT_KEYS = frozenset(
    {
        "name",
        "role",
        "type_id",
        "allowed_values",
        "has_default",
        "default",
        "prefix",
        "description",
        "constraints",
        "bounds",
        "is_type_undefined",
    }
)
_ALLOWED_PREDICTOR_ASSET_KEYS = frozenset({"name", "instructions", "demos"})
_ALLOWED_TARGET_KEYS = frozenset({"name", "labels", "gold_field", "prediction_field"})
_ALLOWED_SPEC_DATA_KEYS = frozenset(
    {
        "instructions",
        "inputs",
        "target",
        "enable_rationale_output",
        "rationale_instructions",
        "enable_confidence_output",
        "rationale_field",
        "confidence_field",
    }
)
_ALLOWED_INPUT_SPEC_KEYS = frozenset({"name", "type_id", "description"})


class AssetError(ValueError):
    """Base error for program asset export, serialization, restoration, and verification."""


class AssetSerializationError(AssetError):
    """Raised when an asset cannot be safely serialized or deserialized."""


class AssetCompatibilityError(AssetError):
    """Raised when a program, definition, factory, or contract does not match the asset."""


@dataclass(frozen=True)
class SpecDefinition:
    """Immutable definition binding feature/label versions, targets, and builder or factory."""

    definition_id: str
    feature_version: str
    label_versions: Mapping[str, str]
    targets: tuple[ClassificationTarget, ...]
    spec: ClassificationProgramSpec | None = None
    factory_id: str | None = None
    factory_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.definition_id, str) or not self.definition_id.strip():
            raise AssetError("definition_id must be a nonblank string")
        if not isinstance(self.feature_version, str) or not self.feature_version.strip():
            raise AssetError("feature_version must be a nonblank string")
        if not isinstance(self.targets, tuple) or not self.targets:
            raise AssetError("targets must be a non-empty tuple of ClassificationTarget")
        if not all(isinstance(t, ClassificationTarget) for t in self.targets):
            raise AssetError("targets must contain only ClassificationTarget instances")
        target_names = [t.name for t in self.targets]
        if len(set(target_names)) != len(target_names):
            raise AssetError(f"Duplicate target names in SpecDefinition: {target_names}")

        if not isinstance(self.label_versions, Mapping):
            raise AssetError("label_versions must be a mapping")
        cleaned_versions: dict[str, str] = {}
        for k, v in self.label_versions.items():
            if not isinstance(k, str) or not isinstance(v, str) or not v.strip():
                raise AssetError("label_versions must map target names to nonblank version strings")
            cleaned_versions[k] = v
        if set(cleaned_versions.keys()) != set(target_names):
            raise AssetError(
                f"label_versions keys {sorted(cleaned_versions)} must exactly cover targets {sorted(target_names)}"
            )
        object.__setattr__(self, "label_versions", cleaned_versions)

        if (self.spec is None) == (self.factory_id is None):
            raise AssetError("Exactly one of spec or factory_id must be provided in SpecDefinition")

        if self.spec is not None:
            if not isinstance(self.spec, ClassificationProgramSpec):
                raise AssetError("spec must be a ClassificationProgramSpec")
            if self.spec.target not in self.targets:
                raise AssetError("spec.target must match one of SpecDefinition.targets")
            if self.factory_kwargs:
                raise AssetError("factory_kwargs cannot be set when spec is provided")
            object.__setattr__(self, "factory_kwargs", {})
        else:
            if not isinstance(self.factory_id, str) or not self.factory_id.strip():
                raise AssetError("factory_id must be a nonblank string")
            safe_kwargs = validate_safe_config(self.factory_kwargs, context="factory_kwargs")
            object.__setattr__(self, "factory_kwargs", safe_kwargs)


@dataclass(frozen=True)
class PredictorContract:
    """Ordered structural contract for a single dspy.Predict component."""

    name: str
    kind: str
    fields: tuple[dict[str, Any], ...]
    config: dict[str, Any]


@dataclass(frozen=True)
class SpecContract:
    """Fixed structural contract of a classification specification."""

    feature_version: str | None
    label_versions: dict[str, str]
    targets: tuple[ClassificationTarget, ...]
    predictors: tuple[PredictorContract, ...]
    program_kind: str = "plain_predict"
    factory_id: str | None = None
    factory_kwargs: dict[str, Any] = field(default_factory=dict)
    spec_data: dict[str, Any] | None = None


@dataclass(frozen=True)
class PredictorAsset:
    """Mutable learned parameters (instructions and validated demos) for a single predictor."""

    name: str
    instructions: str
    demos: tuple[dict[str, Any], ...]


def _contract_to_dict(contract: SpecContract) -> dict[str, Any]:
    return {
        "feature_version": contract.feature_version,
        "label_versions": copy.deepcopy(dict(contract.label_versions)),
        "targets": [
            {
                "name": t.name,
                "labels": list(t.labels),
                "gold_field": t.gold_field,
                "prediction_field": t.prediction_field,
            }
            for t in contract.targets
        ],
        "predictors": [
            {
                "name": pc.name,
                "kind": pc.kind,
                "fields": copy.deepcopy(list(pc.fields)),
                "config": copy.deepcopy(dict(pc.config)),
            }
            for pc in contract.predictors
        ],
        "program_kind": contract.program_kind,
        "factory_id": contract.factory_id,
        "factory_kwargs": copy.deepcopy(dict(contract.factory_kwargs)),
        "spec_data": copy.deepcopy(contract.spec_data),
    }


@dataclass(frozen=True)
class ClassificationSpec:
    """Immutable pure-JSON rule asset (instructions, demos, and structural contract).

    Orthogonal to model bindings: combine with ``(model_id, InferenceSpec)`` via ``bind_program``
    to construct an executable ``Program``.
    """

    spec_id: str
    schema_version: int
    search_run_id: str | None
    candidate_id: str
    definition_id: str | None
    contract: SpecContract
    predictors: tuple[PredictorAsset, ...]

    @property
    def spec_digest(self) -> str:
        """Deterministic SHA-256 digest of immutable rule and structural contract content.

        Excludes identity/provenance fields (spec_id, search_run_id, candidate_id)
        and sorts predictors by name so equivalent rule sets share the same digest.
        """
        payload = {
            "schema_version": self.schema_version,
            "definition_id": self.definition_id,
            "contract": _contract_to_dict(self.contract),
            "predictors": [
                {
                    "name": pa.name,
                    "instructions": pa.instructions,
                    "demos": copy.deepcopy(list(pa.demos)),
                }
                for pa in sorted(self.predictors, key=lambda item: item.name)
            ],
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ProgramFactoryRegistry:
    """Trusted registry mapping versioned factory_id keys to custom dspy.Module constructors."""

    def __init__(self, factories: Mapping[str, Callable[..., dspy.Module]] | None = None) -> None:
        self._factories: dict[str, Callable[..., dspy.Module]] = {}
        if factories is not None:
            for factory_id, factory in factories.items():
                self.register(factory_id, factory)

    def register(
        self,
        factory_id: str,
        factory: Callable[..., dspy.Module],
        *,
        replace: bool = False,
    ) -> None:
        if not isinstance(factory_id, str) or not factory_id.strip():
            raise AssetError("factory_id must be a nonblank string")
        if not callable(factory):
            raise AssetError(f"Factory for {factory_id!r} must be callable")
        if not replace and factory_id in self._factories:
            raise AssetError(f"Factory {factory_id!r} is already registered")
        self._factories[factory_id] = factory

    def get(self, factory_id: str) -> Callable[..., dspy.Module]:
        if factory_id not in self._factories:
            raise AssetCompatibilityError(
                f"No trusted factory registered for factory_id={factory_id!r}"
            )
        return self._factories[factory_id]

    def build(self, factory_id: str, **kwargs: Any) -> dspy.Module:
        factory = self.get(factory_id)
        safe_kwargs = validate_safe_config(kwargs, context="factory_kwargs")
        module = factory(**safe_kwargs)
        if not isinstance(module, dspy.Module):
            raise AssetCompatibilityError(
                f"Factory {factory_id!r} must return a dspy.Module, got {type(module).__name__}"
            )
        return module

    def __contains__(self, factory_id: object) -> bool:
        return factory_id in self._factories

    def __len__(self) -> int:
        return len(self._factories)

    def keys(self) -> tuple[str, ...]:
        return tuple(self._factories.keys())


@dataclass(frozen=True)
class VerificationCase:
    """Synthetic offline fixture for cross-process rendering and branch verification."""

    case_id: str
    inputs: dict[str, Any]
    scripted_responses: tuple[dict[str, Any], ...]
    expected_calls: tuple[dict[str, Any], ...]
    expected_prediction: dict[str, Any]
    fixture_version: str = "v1"
    profile_id: str | None = None


@dataclass(frozen=True)
class VerificationReport:
    """Outcome of verifying a restored program against its asset and optional fixtures."""

    structure_verified: bool
    rendering_verified: bool
    cases_checked: int
    profile_id: str | None = None


def _extract_profile_id(profile: Any) -> str | None:
    if profile is None:
        return None
    if isinstance(profile, str):
        if not profile.strip():
            raise AssetError("profile string must be nonblank")
        return profile
    if isinstance(profile, Mapping):
        for key in ("profile_id", "version", "id"):
            val = profile.get(key)
            if isinstance(val, str) and val.strip():
                return val
        raise AssetError("profile mapping must contain a nonblank 'profile_id', 'version', or 'id'")
    for attr in ("profile_id", "version", "id"):
        val = getattr(profile, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    raise AssetError(f"Unsupported profile object: {type(profile).__name__}")


def _extract_bounds(field_info: Any) -> dict[str, float | int]:
    bounds: dict[str, float | int] = {}
    for meta in getattr(field_info, "metadata", ()) or ():
        for attr in ("ge", "le", "gt", "lt"):
            val = getattr(meta, attr, None)
            if val is not None:
                if type(val) not in (int, float) or not math.isfinite(float(val)):
                    raise AssetSerializationError(f"Non-finite bound {attr}={val!r}")
                bounds[attr] = val
    return bounds


def _validate_json_primitive_value(value: Any, *, context: str) -> Any:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise AssetSerializationError(f"Non-finite float value in {context}")
        return value
    if isinstance(value, dspy.Image):
        raise AssetSerializationError(
            f"Unrecoverable media object dspy.Image in {context} cannot be safely exported in v1"
        )
    if isinstance(value, (list, tuple)):
        return [_validate_json_primitive_value(v, context=f"{context}[]") for v in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise AssetSerializationError(f"Mapping key in {context} must be str")
            out[k] = _validate_json_primitive_value(v, context=f"{context}.{k}")
        return out
    raise AssetSerializationError(
        f"Unsupported non-JSON value of type {type(value).__name__} in {context}"
    )


def _extract_field_contract(name: str, info: Any) -> dict[str, Any]:
    if name == RESERVED_OUTPUT_STATUS_FIELD:
        raise AssetCompatibilityError(
            f"Predictor signature cannot declare reserved field {RESERVED_OUTPUT_STATUS_FIELD!r}"
        )
    extra = dict(info.json_schema_extra or {})
    role = extra.get("__dspy_field_type")
    if role not in ("input", "output"):
        raise AssetCompatibilityError(f"Unknown field role {role!r} for field {name!r}")

    annotation = info.annotation
    origin = get_origin(annotation)
    allowed_values: list[str] | None = None
    if origin is TypingLiteral:
        args = get_args(annotation)
        if not args or not all(isinstance(a, str) for a in args):
            raise AssetSerializationError(
                f"Field {name!r} uses unsupported Literal args {args!r}"
            )
        allowed_values = list(args)
        type_id = "Literal"
    else:
        try:
            type_id = type_to_id(annotation)
        except ProgramContractError as exc:
            raise AssetSerializationError(f"Field {name!r}: {exc}") from exc

    has_default = info.default is not PydanticUndefined
    default_val = (
        _validate_json_primitive_value(info.default, context=f"field.{name}.default")
        if has_default
        else None
    )

    desc = extra.get("desc", "")
    prefix = extra.get("prefix", "")
    constraints = extra.get("constraints")
    bounds = _extract_bounds(info)
    is_type_undefined = bool(extra.get("IS_TYPE_UNDEFINED", False))

    return {
        "name": name,
        "role": role,
        "type_id": type_id,
        "allowed_values": allowed_values,
        "has_default": has_default,
        "default": default_val,
        "prefix": prefix if isinstance(prefix, str) else "",
        "description": desc if isinstance(desc, str) else "",
        "constraints": constraints if isinstance(constraints, str) else None,
        "bounds": bounds,
        "is_type_undefined": is_type_undefined,
    }


def _extract_predictor_contract(name: str, predictor: dspy.Predict) -> PredictorContract:
    fields = tuple(
        _extract_field_contract(field_name, field_info)
        for field_name, field_info in predictor.signature.fields.items()
    )
    try:
        safe_config = validate_safe_config(predictor.config, context=f"predictor.{name}.config")
    except ProgramContractError as exc:
        raise AssetSerializationError(str(exc)) from exc
    return PredictorContract(
        name=name,
        kind="dspy.Predict",
        fields=fields,
        config=safe_config,
    )


def _extract_predictor_demos(name: str, predictor: dspy.Predict) -> tuple[dict[str, Any], ...]:
    sig_fields = predictor.signature.fields
    extracted: list[dict[str, Any]] = []
    for idx, demo in enumerate(predictor.demos or ()):
        if isinstance(demo, dspy.Example):
            raw_demo = dict(demo._store)
        elif isinstance(demo, Mapping):
            raw_demo = dict(demo)
        else:
            raise AssetSerializationError(
                f"Predictor {name!r} demo[{idx}] must be dspy.Example or mapping, got {type(demo).__name__}"
            )
        cleaned: dict[str, Any] = {}
        for k, v in raw_demo.items():
            if not isinstance(k, str):
                raise AssetSerializationError(f"Predictor {name!r} demo[{idx}] key must be str")
            if k not in sig_fields:
                raise AssetSerializationError(
                    f"Predictor {name!r} demo[{idx}] contains field {k!r} not in signature {list(sig_fields)}"
                )
            # Check media / JSON roundtrip before checking compatibility
            safe_val = _validate_json_primitive_value(v, context=f"predictor.{name}.demos[{idx}].{k}")
            info = sig_fields[k]
            extra = info.json_schema_extra or {}
            if not extra.get("IS_TYPE_UNDEFINED") and not is_value_compatible_with_type(
                safe_val, info.annotation
            ):
                raise AssetSerializationError(
                    f"Predictor {name!r} demo[{idx}].{k} value {safe_val!r} does not match "
                    f"field annotation {info.annotation!r}"
                )
            cleaned[k] = safe_val
        extracted.append(cleaned)
    return tuple(extracted)


def _serialize_spec(spec: ClassificationProgramSpec) -> dict[str, Any]:
    return {
        "instructions": spec.instructions,
        "inputs": [
            {
                "name": inp.name,
                "type_id": type_to_id(inp.dtype),
                "description": inp.description,
            }
            for inp in spec.inputs
        ],
        "target": {
            "name": spec.target.name,
            "labels": list(spec.target.labels),
            "gold_field": spec.target.gold_field,
            "prediction_field": spec.target.prediction_field,
        },
        "enable_rationale_output": spec.enable_rationale_output,
        "rationale_instructions": spec.rationale_instructions,
        "enable_confidence_output": spec.enable_confidence_output,
        "rationale_field": spec.rationale_field,
        "confidence_field": spec.confidence_field,
    }


def _deserialize_spec(data: Mapping[str, Any]) -> ClassificationProgramSpec:
    _require_exact_keys(data, _ALLOWED_SPEC_DATA_KEYS, context="contract.spec_data")
    if not isinstance(data["instructions"], str):
        raise AssetSerializationError("spec_data.instructions must be str")
    if not isinstance(data["inputs"], (list, tuple)) or not data["inputs"]:
        raise AssetSerializationError("spec_data.inputs must be a non-empty list")
    inputs: list[InputSpec] = []
    for idx, item in enumerate(data["inputs"]):
        if not isinstance(item, Mapping):
            raise AssetSerializationError(f"spec_data.inputs[{idx}] must be a mapping")
        _require_exact_keys(item, _ALLOWED_INPUT_SPEC_KEYS, context=f"spec_data.inputs[{idx}]")
        if not isinstance(item["name"], str) or not isinstance(item["type_id"], str):
            raise AssetSerializationError(f"spec_data.inputs[{idx}] name and type_id must be str")
        dtype = id_to_type(item["type_id"])
        inputs.append(InputSpec(name=item["name"], dtype=dtype, description=item["description"]))

    target = _deserialize_target(data["target"], context="spec_data.target")
    return ClassificationProgramSpec(
        instructions=data["instructions"],
        inputs=tuple(inputs),
        target=target,
        enable_rationale_output=_require_bool(data["enable_rationale_output"], "spec_data.enable_rationale_output"),
        rationale_instructions=data["rationale_instructions"],
        enable_confidence_output=_require_bool(data["enable_confidence_output"], "spec_data.enable_confidence_output"),
        rationale_field=_require_str(data["rationale_field"], "spec_data.rationale_field"),
        confidence_field=_require_str(data["confidence_field"], "spec_data.confidence_field"),
    )


def _deserialize_target(data: Any, *, context: str) -> ClassificationTarget:
    if not isinstance(data, Mapping):
        raise AssetSerializationError(f"{context} must be a mapping")
    _require_exact_keys(data, _ALLOWED_TARGET_KEYS, context=context)
    labels = data["labels"]
    if not isinstance(labels, (list, tuple)) or not all(isinstance(x, str) for x in labels):
        raise AssetSerializationError(f"{context}.labels must be a list of strings")
    return ClassificationTarget(
        name=_require_str(data["name"], f"{context}.name"),
        labels=tuple(labels),
        gold_field=_require_str(data["gold_field"], f"{context}.gold_field"),
        prediction_field=_require_str(data["prediction_field"], f"{context}.prediction_field"),
    )


def _build_signature_from_contract(
    predictor_contract: PredictorContract,
    instructions: str,
) -> type[dspy.Signature]:
    fields: dict[str, tuple[Any, Any]] = {}
    custom_prefixes: list[tuple[str, str]] = []

    for f in predictor_contract.fields:
        fname = f["name"]
        role = f["role"]
        allowed = f["allowed_values"]
        annotation = id_to_type(f["type_id"], allowed_values=allowed)
        kwargs: dict[str, Any] = {}
        if f["description"]:
            kwargs["desc"] = f["description"]
        if f["has_default"]:
            kwargs["default"] = copy.deepcopy(f["default"])
        for bound_key, bound_val in (f.get("bounds") or {}).items():
            kwargs[bound_key] = bound_val
        if f.get("is_type_undefined"):
            kwargs["IS_TYPE_UNDEFINED"] = True

        field_obj = dspy.InputField(**kwargs) if role == "input" else dspy.OutputField(**kwargs)
        fields[fname] = (annotation, field_obj)
        if f["prefix"]:
            custom_prefixes.append((fname, f["prefix"]))

    sig = dspy.Signature(fields, instructions=instructions)
    for fname, expected_prefix in custom_prefixes:
        actual_prefix = (sig.fields[fname].json_schema_extra or {}).get("prefix", "")
        if actual_prefix != expected_prefix:
            sig = sig.with_updated_fields(fname, prefix=expected_prefix)
    return sig


def _contracts_equal(left: PredictorContract, right: PredictorContract) -> bool:
    return (
        left.name == right.name
        and left.kind == right.kind
        and left.fields == right.fields
        and left.config == right.config
    )


def _verify_program_matches_contracts(
    program: dspy.Module,
    expected_predictors: tuple[PredictorContract, ...],
) -> dict[str, dspy.Predict]:
    named = list(program.named_predictors())
    actual_contracts = tuple(
        _extract_predictor_contract(name, pred) for name, pred in named
    )
    if len(actual_contracts) != len(expected_predictors):
        raise AssetCompatibilityError(
            f"Predictor count mismatch: expected {len(expected_predictors)}, got {len(actual_contracts)}"
        )
    for expected, actual in zip(expected_predictors, actual_contracts, strict=True):
        if expected.name != actual.name:
            raise AssetCompatibilityError(
                f"Predictor name/order mismatch: expected {expected.name!r}, got {actual.name!r}"
            )
        if expected.kind != actual.kind:
            raise AssetCompatibilityError(
                f"Predictor {expected.name!r} kind mismatch: expected {expected.kind!r}, got {actual.kind!r}"
            )
        if expected.fields != actual.fields:
            exp_names = [f["name"] for f in expected.fields]
            act_names = [f["name"] for f in actual.fields]
            if exp_names != act_names:
                raise AssetCompatibilityError(
                    f"Predictor {expected.name!r} field names/order mismatch: "
                    f"expected {exp_names!r}, got {act_names!r}"
                )
            raise AssetCompatibilityError(
                f"Predictor {expected.name!r} field contract mismatch "
                f"(types, labels, defaults, prefix, description, or constraints differ)"
            )
        if expected.config != actual.config:
            raise AssetCompatibilityError(
                f"Predictor {expected.name!r} fixed config mismatch: "
                f"expected {expected.config!r}, got {actual.config!r}"
            )
    return {name: pred for name, pred in named}


def _export_contract_and_predictors(
    program: dspy.Module,
    *,
    definition: SpecDefinition | None = None,
    candidate_id: str = "0",
    search_run_id: str | None = None,
) -> tuple[str | None, SpecContract, tuple[PredictorAsset, ...]]:
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise AssetError("candidate_id must be a nonblank string")
    if search_run_id is not None and (not isinstance(search_run_id, str) or not search_run_id.strip()):
        raise AssetError("search_run_id must be a nonblank string or None")

    try:
        validate_program_structure(program)
    except ProgramContractError as exc:
        raise AssetCompatibilityError(str(exc)) from exc

    named = list(program.named_predictors())
    predictor_contracts = tuple(_extract_predictor_contract(name, pred) for name, pred in named)
    predictor_assets = tuple(
        PredictorAsset(
            name=name,
            instructions=str(pred.signature.instructions or ""),
            demos=_extract_predictor_demos(name, pred),
        )
        for name, pred in named
    )

    if definition is None:
        # Allow plain dspy.Predict without an explicit definition for scripted workflows;
        # custom dspy.Module subclasses require a definition with factory_id to preserve forward().
        if type(program) is not dspy.Predict:
            raise AssetCompatibilityError(
                f"Custom module {type(program).__name__!r} requires a SpecDefinition with factory_id "
                f"for safe restoration"
            )
        contract = SpecContract(
            feature_version=None,
            label_versions={},
            targets=(),
            predictors=predictor_contracts,
            program_kind="plain_predict",
            factory_id=None,
            factory_kwargs={},
            spec_data=None,
        )
        definition_id = None
    else:
        if not isinstance(definition, SpecDefinition):
            raise AssetError(f"definition must be a SpecDefinition or None, got {type(definition).__name__}")
        definition_id = definition.definition_id
        if definition.spec is not None:
            if type(program) is not dspy.Predict:
                raise AssetCompatibilityError(
                    "SpecDefinition with spec requires a standard dspy.Predict program"
                )
            ref_program = ClassificationProgramBuilder.build(
                definition.spec, **predictor_contracts[0].config
            )
            ref_contract = _extract_predictor_contract("self", ref_program)
            if not _contracts_equal(ref_contract, predictor_contracts[0]):
                raise AssetCompatibilityError(
                    "Program structure does not match definition.spec"
                )
            contract = SpecContract(
                feature_version=definition.feature_version,
                label_versions=dict(definition.label_versions),
                targets=definition.targets,
                predictors=predictor_contracts,
                program_kind="standard_spec",
                factory_id=None,
                factory_kwargs={},
                spec_data=_serialize_spec(definition.spec),
            )
        else:
            assert definition.factory_id is not None
            # Verify every target's prediction field exists on at least one predictor
            all_outputs = {
                f["name"]
                for pc in predictor_contracts
                for f in pc.fields
                if f["role"] == "output"
            }
            for target in definition.targets:
                if target.prediction_field not in all_outputs:
                    raise AssetCompatibilityError(
                        f"Program does not declare target prediction field {target.prediction_field!r}"
                    )
            contract = SpecContract(
                feature_version=definition.feature_version,
                label_versions=dict(definition.label_versions),
                targets=definition.targets,
                predictors=predictor_contracts,
                program_kind="custom_factory",
                factory_id=definition.factory_id,
                factory_kwargs=copy.deepcopy(dict(definition.factory_kwargs)),
                spec_data=None,
            )

    return definition_id, contract, predictor_assets


def export_spec(
    program: dspy.Module,
    *,
    spec_id: str,
    definition: SpecDefinition | None = None,
    search_run_id: str | None = None,
    candidate_id: str = "0",
) -> ClassificationSpec:
    """Export a dspy.Module into a pure-JSON, model-independent ClassificationSpec.

    Never exports InferenceSpec, credentials, URLs, pickle, source code, bound LMs,
    traces, or training rows.
    """
    if not isinstance(spec_id, str) or not spec_id.strip():
        raise AssetError("spec_id must be a nonblank string")
    definition_id, contract, predictor_assets = _export_contract_and_predictors(
        program,
        definition=definition,
        candidate_id=candidate_id,
        search_run_id=search_run_id,
    )
    return ClassificationSpec(
        spec_id=spec_id,
        schema_version=SCHEMA_VERSION,
        search_run_id=search_run_id,
        candidate_id=candidate_id,
        definition_id=definition_id,
        contract=contract,
        predictors=predictor_assets,
    )


def export_spec_candidate(
    candidate: SearchCandidate,
    *,
    spec_id: str | None = None,
    search_run_id: str | None = None,
    definition: SpecDefinition | None = None,
) -> ClassificationSpec:
    """Export a SearchCandidate's in-memory program to a ClassificationSpec."""
    if not isinstance(candidate, SearchCandidate):
        raise AssetError(f"candidate must be a SearchCandidate, got {type(candidate).__name__}")
    if candidate.program is None:
        raise AssetError(f"SearchCandidate {candidate.candidate_id!r} has no in-memory program")
    resolved_spec_id = (
        spec_id
        or candidate.program_id
        or f"{search_run_id or 'candidate'}-{candidate.candidate_id}"
    )
    return export_spec(
        candidate.program,
        spec_id=resolved_spec_id,
        definition=definition,
        search_run_id=search_run_id,
        candidate_id=candidate.candidate_id,
    )


def bind_program(
    program_id: str,
    spec: ClassificationSpec,
    model_id: str,
    inference: InferenceSpec | None = None,
) -> Program:
    """Bind an immutable ClassificationSpec, model_id, and InferenceSpec into a Program."""
    if not isinstance(spec, ClassificationSpec):
        raise AssetError(f"spec must be a ClassificationSpec, got {type(spec).__name__}")
    resolved_inference = InferenceSpec() if inference is None else inference
    if not isinstance(resolved_inference, InferenceSpec):
        raise AssetError(
            f"inference must be an InferenceSpec, got {type(resolved_inference).__name__}"
        )
    if type(spec.schema_version) is not int or spec.schema_version != SCHEMA_VERSION:
        raise AssetCompatibilityError(
            f"Unsupported ClassificationSpec schema_version={spec.schema_version!r} "
            f"(expected {SCHEMA_VERSION})"
        )
    return Program(
        program_id=program_id,
        spec_id=spec.spec_id,
        spec_digest=spec.spec_digest,
        model_id=model_id,
        inference=resolved_inference,
    )


def _lookup_factory(
    factory_id: str,
    factories: ProgramFactoryRegistry | Mapping[str, Callable[..., dspy.Module]] | None,
) -> Callable[..., dspy.Module]:
    if factories is None:
        raise AssetCompatibilityError(
            f"Custom program restoration requires a factory registry providing {factory_id!r}"
        )
    if isinstance(factories, ProgramFactoryRegistry):
        return factories.get(factory_id)
    if isinstance(factories, Mapping):
        if factory_id not in factories:
            raise AssetCompatibilityError(
                f"Factory {factory_id!r} not found in provided factories mapping"
            )
        factory = factories[factory_id]
        if not callable(factory):
            raise AssetCompatibilityError(f"Registered factory {factory_id!r} is not callable")
        return factory
    raise AssetError(f"factories must be a ProgramFactoryRegistry or mapping, got {type(factories).__name__}")


def _restore_module_from_parts(
    *,
    schema_version: int,
    definition_id: str | None,
    contract: SpecContract,
    predictors: tuple[PredictorAsset, ...],
    label: str,
    definition: SpecDefinition | None = None,
    factories: ProgramFactoryRegistry | Mapping[str, Callable[..., dspy.Module]] | None = None,
) -> dspy.Module:
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise AssetCompatibilityError(
            f"Unsupported {label} schema_version={schema_version!r} (expected {SCHEMA_VERSION})"
        )
    if contract.program_kind not in _VALID_PROGRAM_KINDS:
        raise AssetCompatibilityError(f"Unsupported program_kind: {contract.program_kind!r}")

    # Validate predictor asset completeness and uniqueness before constructing
    contract_names = [pc.name for pc in contract.predictors]
    if not contract_names or len(set(contract_names)) != len(contract_names):
        raise AssetCompatibilityError("Asset contract must have non-empty unique predictor names")
    asset_pred_names = [pa.name for pa in predictors]
    if len(set(asset_pred_names)) != len(asset_pred_names):
        raise AssetCompatibilityError(f"Duplicate predictor names in {label}.predictors")
    if set(asset_pred_names) != set(contract_names):
        raise AssetCompatibilityError(
            f"Predictor parameter names {sorted(asset_pred_names)} do not match "
            f"contract predictors {sorted(contract_names)}"
        )

    # Validate definition compatibility when explicitly supplied
    if definition is not None:
        if not isinstance(definition, SpecDefinition):
            raise AssetError(f"definition must be a SpecDefinition or None, got {type(definition).__name__}")
        if definition_id is not None and definition.definition_id != definition_id:
            raise AssetCompatibilityError(
                f"definition_id mismatch: asset={definition_id!r}, definition={definition.definition_id!r}"
            )
        if (
            contract.feature_version is not None
            and definition.feature_version != contract.feature_version
        ):
            raise AssetCompatibilityError(
                f"feature_version mismatch: asset={contract.feature_version!r}, "
                f"definition={definition.feature_version!r}"
            )
        if contract.label_versions and dict(definition.label_versions) != dict(
            contract.label_versions
        ):
            raise AssetCompatibilityError(
                f"label_versions mismatch: asset={contract.label_versions!r}, "
                f"definition={definition.label_versions!r}"
            )
        if contract.targets and definition.targets != contract.targets:
            raise AssetCompatibilityError(
                f"Target definition mismatch between {label} and SpecDefinition"
            )

    # Step 1: Build brand-new module instance
    kind = contract.program_kind
    if kind == "plain_predict":
        if definition is not None:
            raise AssetCompatibilityError(
                "Plain dspy.Predict asset does not match an explicit SpecDefinition"
            )
        if len(contract.predictors) != 1 or contract.predictors[0].kind != "dspy.Predict":
            raise AssetCompatibilityError("plain_predict asset must contain exactly one dspy.Predict")
        pc = contract.predictors[0]
        pa = predictors[0]
        safe_config = validate_safe_config(pc.config, context="predictor.self.config")
        sig = _build_signature_from_contract(pc, instructions=pa.instructions)
        program: dspy.Module = dspy.Predict(sig, **safe_config)
    elif kind == "standard_spec":
        if definition is not None:
            if definition.spec is None:
                raise AssetCompatibilityError(
                    "standard_spec asset cannot be restored with a factory-based SpecDefinition"
                )
            spec_obj = definition.spec
        elif contract.spec_data is not None:
            spec_obj = _deserialize_spec(contract.spec_data)
        else:
            raise AssetCompatibilityError(
                "standard_spec asset requires definition or embedded spec_data to restore"
            )
        if len(contract.predictors) != 1:
            raise AssetCompatibilityError("standard_spec asset must contain exactly one predictor")
        safe_config = validate_safe_config(
            contract.predictors[0].config, context="predictor.self.config"
        )
        program = ClassificationProgramBuilder.build(spec_obj, **safe_config)
    else:  # custom_factory
        factory_id = contract.factory_id
        factory_kwargs = dict(contract.factory_kwargs)
        if definition is not None:
            if definition.factory_id is None:
                raise AssetCompatibilityError(
                    "custom_factory asset cannot be restored with a spec-based SpecDefinition"
                )
            if factory_id is not None and definition.factory_id != factory_id:
                raise AssetCompatibilityError(
                    f"factory_id mismatch: asset={factory_id!r}, definition={definition.factory_id!r}"
                )
            def_kwargs = validate_safe_config(definition.factory_kwargs, context="definition.factory_kwargs")
            asset_kwargs = validate_safe_config(factory_kwargs, context="asset.contract.factory_kwargs")
            if def_kwargs != asset_kwargs:
                raise AssetCompatibilityError(
                    f"factory_kwargs mismatch: asset={asset_kwargs!r}, definition={def_kwargs!r}"
                )
            factory_id = definition.factory_id
            factory_kwargs = def_kwargs
        if not factory_id:
            raise AssetCompatibilityError("custom_factory asset is missing factory_id")
        factory = _lookup_factory(factory_id, factories)
        safe_kwargs = validate_safe_config(factory_kwargs, context="factory_kwargs")
        program = factory(**safe_kwargs)
        if not isinstance(program, dspy.Module):
            raise AssetCompatibilityError(
                f"Factory {factory_id!r} must return a dspy.Module, got {type(program).__name__}"
            )

    # Step 2: Check no bound LM and verify fixed structural contract BEFORE loading parameters
    for name, pred in program.named_predictors():
        if not isinstance(pred, dspy.Predict):
            raise AssetCompatibilityError(
                f"Restored predictor {name!r} must be dspy.Predict, got {type(pred).__name__}"
            )
        if pred.lm is not None:
            raise AssetCompatibilityError(
                f"Restored predictor {name!r} must not have an explicitly bound LM"
            )

    predictors_by_name = _verify_program_matches_contracts(program, contract.predictors)

    # Step 3: Load instructions and validated demos strictly by predictor name
    assets_by_name = {pa.name: pa for pa in predictors}
    for name, pred in predictors_by_name.items():
        pa = assets_by_name[name]
        if not isinstance(pa.instructions, str):
            raise AssetCompatibilityError(f"Predictor {name!r} instructions must be str")

        sig_fields = pred.signature.fields
        validated_demos: list[dict[str, Any]] = []
        for idx, demo in enumerate(pa.demos):
            if not isinstance(demo, Mapping):
                raise AssetCompatibilityError(f"Predictor {name!r} demo[{idx}] must be a mapping")
            cleaned_demo: dict[str, Any] = {}
            for k, v in demo.items():
                if k not in sig_fields:
                    raise AssetCompatibilityError(
                        f"Predictor {name!r} demo[{idx}] has unknown field {k!r}"
                    )
                safe_val = _validate_json_primitive_value(v, context=f"restore.{name}.demos[{idx}].{k}")
                info = sig_fields[k]
                extra = info.json_schema_extra or {}
                if not extra.get("IS_TYPE_UNDEFINED") and not is_value_compatible_with_type(
                    safe_val, info.annotation
                ):
                    raise AssetCompatibilityError(
                        f"Predictor {name!r} demo[{idx}].{k} value {safe_val!r} incompatible with {info.annotation!r}"
                    )
                cleaned_demo[k] = safe_val
            validated_demos.append(cleaned_demo)

        fresh_state = pred.dump_state()
        fresh_state["signature"]["instructions"] = pa.instructions
        fresh_state["demos"] = copy.deepcopy(validated_demos)
        fresh_state["traces"] = []
        fresh_state["train"] = []
        fresh_state["lm"] = None
        pred.load_state(fresh_state, allow_unsafe_lm_state=False)

    # Step 4: Post-load re-export verification
    _verify_program_matches_contracts(program, contract.predictors)
    for name, pred in predictors_by_name.items():
        expected_pa = assets_by_name[name]
        actual_instructions = str(pred.signature.instructions or "")
        actual_demos = _extract_predictor_demos(name, pred)
        if actual_instructions != expected_pa.instructions or actual_demos != expected_pa.demos:
            raise AssetCompatibilityError(
                f"Post-restore verification failed for predictor {name!r}"
            )
        if pred.lm is not None:
            raise AssetCompatibilityError(f"Restored predictor {name!r} unexpectedly bound an LM")

    return program


def restore_spec(
    spec: ClassificationSpec,
    *,
    definition: SpecDefinition | None = None,
    factories: ProgramFactoryRegistry | Mapping[str, Callable[..., dspy.Module]] | None = None,
) -> dspy.Module:
    """Reconstruct a fresh dspy.Module from a ClassificationSpec with strict structural verification."""
    if not isinstance(spec, ClassificationSpec):
        raise AssetError(f"spec must be a ClassificationSpec, got {type(spec).__name__}")
    return _restore_module_from_parts(
        schema_version=spec.schema_version,
        definition_id=spec.definition_id,
        contract=spec.contract,
        predictors=spec.predictors,
        label="ClassificationSpec",
        definition=definition,
        factories=factories,
    )


def spec_to_dict(spec: ClassificationSpec) -> dict[str, Any]:
    """Convert a ClassificationSpec into a clean, deep-copied JSON-compatible dict."""
    if not isinstance(spec, ClassificationSpec):
        raise AssetSerializationError(f"Expected ClassificationSpec, got {type(spec).__name__}")
    return {
        "spec_id": spec.spec_id,
        "schema_version": spec.schema_version,
        "search_run_id": spec.search_run_id,
        "candidate_id": spec.candidate_id,
        "definition_id": spec.definition_id,
        "contract": _contract_to_dict(spec.contract),
        "predictors": [
            {
                "name": pa.name,
                "instructions": pa.instructions,
                "demos": copy.deepcopy(list(pa.demos)),
            }
            for pa in spec.predictors
        ],
    }


def serialize_spec(spec: ClassificationSpec) -> str:
    """Serialize a ClassificationSpec to strict JSON (no NaN/Infinity, no pickle)."""
    return json.dumps(spec_to_dict(spec), allow_nan=False, ensure_ascii=False, sort_keys=True)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise AssetSerializationError(f"Duplicate JSON key detected: {key!r}")
        obj[key] = val
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise AssetSerializationError(f"Non-finite JSON numeric constant rejected: {token!r}")


def _require_exact_keys(
    mapping: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    context: str,
) -> None:
    keys = set(mapping.keys())
    unknown = keys - allowed
    if unknown:
        raise AssetSerializationError(f"Unknown field(s) in {context}: {sorted(unknown)}")
    missing = allowed - keys
    if missing:
        raise AssetSerializationError(f"Missing required field(s) in {context}: {sorted(missing)}")


def _require_str(value: Any, context: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise AssetSerializationError(f"{context} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise AssetSerializationError(f"{context} must be a nonblank string")
    return value


def _require_opt_str(value: Any, context: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, context)


def _require_bool(value: Any, context: str) -> bool:
    if type(value) is not bool:
        raise AssetSerializationError(f"{context} must be a bool, got {type(value).__name__}")
    return value


def _parse_contract_and_predictors(
    data: Mapping[str, Any],
) -> tuple[int, str | None, str, str | None, SpecContract, tuple[PredictorAsset, ...]]:
    schema_version = data["schema_version"]
    if type(schema_version) is not int:
        raise AssetSerializationError(
            f"schema_version must be an int, got {type(schema_version).__name__}"
        )
    if schema_version != SCHEMA_VERSION:
        raise AssetCompatibilityError(
            f"Unsupported schema_version={schema_version} (expected {SCHEMA_VERSION})"
        )

    search_run_id = _require_opt_str(data["search_run_id"], "search_run_id")
    candidate_id = _require_str(data["candidate_id"], "candidate_id")
    definition_id = _require_opt_str(data["definition_id"], "definition_id")

    raw_contract = data["contract"]
    if not isinstance(raw_contract, Mapping):
        raise AssetSerializationError("contract must be a JSON object")
    _require_exact_keys(raw_contract, _ALLOWED_CONTRACT_KEYS, context="contract")

    program_kind = _require_str(raw_contract["program_kind"], "contract.program_kind")
    if program_kind not in _VALID_PROGRAM_KINDS:
        raise AssetCompatibilityError(f"Unsupported contract.program_kind={program_kind!r}")

    feature_version = _require_opt_str(raw_contract["feature_version"], "contract.feature_version")
    raw_label_versions = raw_contract["label_versions"]
    if not isinstance(raw_label_versions, Mapping):
        raise AssetSerializationError("contract.label_versions must be a JSON object")
    label_versions = {
        _require_str(k, "contract.label_versions key"): _require_str(v, f"contract.label_versions[{k!r}]")
        for k, v in raw_label_versions.items()
    }

    raw_targets = raw_contract["targets"]
    if not isinstance(raw_targets, (list, tuple)):
        raise AssetSerializationError("contract.targets must be a list")
    targets = tuple(
        _deserialize_target(item, context=f"contract.targets[{idx}]")
        for idx, item in enumerate(raw_targets)
    )

    raw_pred_contracts = raw_contract["predictors"]
    if not isinstance(raw_pred_contracts, (list, tuple)) or not raw_pred_contracts:
        raise AssetSerializationError("contract.predictors must be a non-empty list")

    pred_contracts: list[PredictorContract] = []
    for idx, pc_raw in enumerate(raw_pred_contracts):
        if not isinstance(pc_raw, Mapping):
            raise AssetSerializationError(f"contract.predictors[{idx}] must be a JSON object")
        _require_exact_keys(pc_raw, _ALLOWED_PREDICTOR_CONTRACT_KEYS, context=f"contract.predictors[{idx}]")
        pc_name = _require_str(pc_raw["name"], f"contract.predictors[{idx}].name")
        pc_kind = _require_str(pc_raw["kind"], f"contract.predictors[{idx}].kind")
        if pc_kind != "dspy.Predict":
            raise AssetCompatibilityError(f"Unsupported predictor kind: {pc_kind!r}")
        raw_fields = pc_raw["fields"]
        if not isinstance(raw_fields, (list, tuple)) or not raw_fields:
            raise AssetSerializationError(f"contract.predictors[{idx}].fields must be a non-empty list")
        parsed_fields: list[dict[str, Any]] = []
        for fidx, f_raw in enumerate(raw_fields):
            if not isinstance(f_raw, Mapping):
                raise AssetSerializationError(
                    f"contract.predictors[{idx}].fields[{fidx}] must be a JSON object"
                )
            _require_exact_keys(
                f_raw,
                _ALLOWED_FIELD_CONTRACT_KEYS,
                context=f"contract.predictors[{idx}].fields[{fidx}]",
            )
            fname = _require_str(f_raw["name"], f"fields[{fidx}].name")
            if fname == RESERVED_OUTPUT_STATUS_FIELD:
                raise AssetCompatibilityError(
                    f"Field name {fname!r} collides with reserved status key"
                )
            frole = _require_str(f_raw["role"], f"fields[{fidx}].role")
            if frole not in ("input", "output"):
                raise AssetSerializationError(f"Invalid field role {frole!r}")
            ftype_id = _require_str(f_raw["type_id"], f"fields[{fidx}].type_id")
            fallowed = f_raw["allowed_values"]
            if fallowed is not None:
                if not isinstance(fallowed, (list, tuple)) or not all(isinstance(x, str) for x in fallowed):
                    raise AssetSerializationError(f"fields[{fidx}].allowed_values must be list[str] or None")
                fallowed = list(fallowed)
            # Verify type_id is a known safe type without executing code
            id_to_type(ftype_id, allowed_values=fallowed)
            fhas_default = _require_bool(f_raw["has_default"], f"fields[{fidx}].has_default")
            fdefault = _validate_json_primitive_value(f_raw["default"], context=f"fields[{fidx}].default")
            fprefix = _require_str(f_raw["prefix"], f"fields[{fidx}].prefix", allow_empty=True)
            fdesc = _require_str(f_raw["description"], f"fields[{fidx}].description", allow_empty=True)
            fconstraints = (
                None
                if f_raw["constraints"] is None
                else _require_str(f_raw["constraints"], f"fields[{fidx}].constraints", allow_empty=True)
            )
            fbounds_raw = f_raw["bounds"]
            if not isinstance(fbounds_raw, Mapping):
                raise AssetSerializationError(f"fields[{fidx}].bounds must be a JSON object")
            fbounds: dict[str, float | int] = {}
            for bk, bv in fbounds_raw.items():
                if bk not in ("ge", "le", "gt", "lt"):
                    raise AssetSerializationError(f"Unknown bound key {bk!r}")
                if type(bv) not in (int, float) or not math.isfinite(float(bv)):
                    raise AssetSerializationError(f"Invalid bound value {bk}={bv!r}")
                fbounds[bk] = bv
            fis_undef = _require_bool(f_raw["is_type_undefined"], f"fields[{fidx}].is_type_undefined")
            parsed_fields.append(
                {
                    "name": fname,
                    "role": frole,
                    "type_id": ftype_id,
                    "allowed_values": fallowed,
                    "has_default": fhas_default,
                    "default": copy.deepcopy(fdefault),
                    "prefix": fprefix,
                    "description": fdesc,
                    "constraints": fconstraints,
                    "bounds": fbounds,
                    "is_type_undefined": fis_undef,
                }
            )
        try:
            pc_config = validate_safe_config(pc_raw["config"], context=f"contract.predictors[{idx}].config")
        except ProgramContractError as exc:
            raise AssetSerializationError(str(exc)) from exc
        pred_contracts.append(
            PredictorContract(
                name=pc_name,
                kind=pc_kind,
                fields=tuple(parsed_fields),
                config=copy.deepcopy(pc_config),
            )
        )

    factory_id = _require_opt_str(raw_contract["factory_id"], "contract.factory_id")
    try:
        factory_kwargs = validate_safe_config(raw_contract["factory_kwargs"], context="contract.factory_kwargs")
    except ProgramContractError as exc:
        raise AssetSerializationError(str(exc)) from exc

    raw_spec_data = raw_contract["spec_data"]
    if raw_spec_data is not None:
        if not isinstance(raw_spec_data, Mapping):
            raise AssetSerializationError("contract.spec_data must be a JSON object or None")
        # Validate spec_data structure cleanly
        _deserialize_spec(raw_spec_data)
        spec_data = copy.deepcopy(dict(raw_spec_data))
    else:
        spec_data = None

    contract = SpecContract(
        feature_version=feature_version,
        label_versions=label_versions,
        targets=targets,
        predictors=tuple(pred_contracts),
        program_kind=program_kind,
        factory_id=factory_id,
        factory_kwargs=copy.deepcopy(factory_kwargs),
        spec_data=spec_data,
    )

    raw_predictors = data["predictors"]
    if not isinstance(raw_predictors, (list, tuple)) or not raw_predictors:
        raise AssetSerializationError("predictors must be a non-empty list")
    predictors: list[PredictorAsset] = []
    for idx, pa_raw in enumerate(raw_predictors):
        if not isinstance(pa_raw, Mapping):
            raise AssetSerializationError(f"predictors[{idx}] must be a JSON object")
        _require_exact_keys(pa_raw, _ALLOWED_PREDICTOR_ASSET_KEYS, context=f"predictors[{idx}]")
        pa_name = _require_str(pa_raw["name"], f"predictors[{idx}].name")
        pa_inst = _require_str(pa_raw["instructions"], f"predictors[{idx}].instructions", allow_empty=True)
        raw_demos = pa_raw["demos"]
        if not isinstance(raw_demos, (list, tuple)):
            raise AssetSerializationError(f"predictors[{idx}].demos must be a list")
        demos: list[dict[str, Any]] = []
        for didx, demo in enumerate(raw_demos):
            if not isinstance(demo, Mapping):
                raise AssetSerializationError(f"predictors[{idx}].demos[{didx}] must be a JSON object")
            cleaned_demo = {
                _require_str(k, f"demos[{didx}] key"): copy.deepcopy(
                    _validate_json_primitive_value(v, context=f"predictors[{idx}].demos[{didx}].{k}")
                )
                for k, v in demo.items()
            }
            demos.append(cleaned_demo)
        predictors.append(PredictorAsset(name=pa_name, instructions=pa_inst, demos=tuple(demos)))

    return schema_version, search_run_id, candidate_id, definition_id, contract, tuple(predictors)


def _load_json_strict(raw: str | bytes, *, max_bytes: int) -> Any:
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            raise AssetSerializationError(f"Asset payload exceeds max_bytes={max_bytes}")
        # Reject binary pickle protocol markers explicitly
        if raw.startswith(b"\x80"):
            raise AssetSerializationError("Pickle payloads are forbidden; expected UTF-8 JSON")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AssetSerializationError("Asset bytes must be valid UTF-8 JSON") from exc
    elif isinstance(raw, str):
        encoded_len = len(raw.encode("utf-8"))
        if encoded_len > max_bytes:
            raise AssetSerializationError(f"Asset payload exceeds max_bytes={max_bytes}")
        text = raw
    else:
        raise AssetSerializationError(f"Asset input must be str or bytes, got {type(raw).__name__}")

    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except AssetError:
        raise
    except json.JSONDecodeError as exc:
        raise AssetSerializationError(f"Malformed JSON asset: {exc}") from exc


def spec_from_dict(data: Mapping[str, Any]) -> ClassificationSpec:
    """Validate and construct a ClassificationSpec from a decoded mapping with deep copies."""
    if not isinstance(data, Mapping):
        raise AssetSerializationError("ClassificationSpec payload must be a JSON object")
    _require_exact_keys(data, _ALLOWED_SPEC_KEYS, context="ClassificationSpec")
    spec_id = _require_str(data["spec_id"], "spec_id")
    schema_version, search_run_id, candidate_id, definition_id, contract, predictors = (
        _parse_contract_and_predictors(data)
    )
    return ClassificationSpec(
        spec_id=spec_id,
        schema_version=schema_version,
        search_run_id=search_run_id,
        candidate_id=candidate_id,
        definition_id=definition_id,
        contract=contract,
        predictors=predictors,
    )


def deserialize_spec(
    raw: str | bytes,
    *,
    max_bytes: int = DEFAULT_MAX_ASSET_BYTES,
) -> ClassificationSpec:
    """Strictly deserialize a ClassificationSpec from UTF-8 JSON."""
    return spec_from_dict(_load_json_strict(raw, max_bytes=max_bytes))


def _normalize_rendered_call(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    canonical = [
        {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    encoded = json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {
        "roles": [m["role"] for m in canonical],
        "message_count": len(canonical),
        "rendered_digest": hashlib.sha256(encoded).hexdigest(),
    }


def build_verification_cases(
    program: dspy.Module,
    *,
    cases: Sequence[tuple[str, Mapping[str, Any], Sequence[Mapping[str, Any]]]],
    adapter: dspy.Adapter | None = None,
    profile: Any = None,
    fixture_version: str = "v1",
) -> tuple[VerificationCase, ...]:
    """Capture normalized rendering digests and outputs from the ORIGINAL program before export."""
    active_adapter = adapter or dspy.JSONAdapter()
    profile_id = _extract_profile_id(profile)
    # Run against an isolated clone with no bound LM so verification never hits an external gateway
    isolated = program.deepcopy()
    for _, pred in isolated.named_predictors():
        pred.lm = None

    built: list[VerificationCase] = []

    for case_id, inputs, scripted_responses in cases:
        responses = tuple(copy.deepcopy(dict(r)) for r in scripted_responses)
        lm = DummyLM([dict(r) for r in responses])
        with dspy.context(lm=lm, adapter=active_adapter, disable_history=False):
            pred = isolated(**dict(inputs))
        expected_calls = tuple(
            _normalize_rendered_call(entry["messages"]) for entry in lm.history
        )
        expected_prediction = {
            k: copy.deepcopy(v)
            for k, v in dict(pred).items()
            if k != "completions"
        }
        built.append(
            VerificationCase(
                case_id=case_id,
                inputs=copy.deepcopy(dict(inputs)),
                scripted_responses=responses,
                expected_calls=expected_calls,
                expected_prediction=expected_prediction,
                fixture_version=fixture_version,
                profile_id=profile_id,
            )
        )
    return tuple(built)


def _verify_module_against_parts(
    program: dspy.Module,
    *,
    contract: SpecContract,
    predictors: tuple[PredictorAsset, ...],
    report_profile_id: str | None = None,
    cases: Sequence[VerificationCase] = (),
    adapter: dspy.Adapter | None = None,
) -> VerificationReport:
    if not isinstance(program, dspy.Module):
        raise AssetCompatibilityError(f"program must be a dspy.Module, got {type(program).__name__}")

    predictors_by_name = _verify_program_matches_contracts(program, contract.predictors)
    assets_by_name = {pa.name: pa for pa in predictors}
    for name, pred in predictors_by_name.items():
        if pred.lm is not None:
            raise AssetCompatibilityError(f"Predictor {name!r} must not have an explicitly bound LM")
        expected = assets_by_name[name]
        if str(pred.signature.instructions or "") != expected.instructions:
            raise AssetCompatibilityError(f"Predictor {name!r} instructions do not match asset")
        actual_demos = _extract_predictor_demos(name, pred)
        if actual_demos != expected.demos:
            raise AssetCompatibilityError(f"Predictor {name!r} demos do not match asset")

    if not cases:
        return VerificationReport(
            structure_verified=True,
            rendering_verified=False,
            cases_checked=0,
            profile_id=report_profile_id,
        )

    active_adapter = adapter or dspy.JSONAdapter()
    for case in cases:
        if (
            case.profile_id is not None
            and report_profile_id is not None
            and case.profile_id != report_profile_id
        ):
            raise AssetCompatibilityError(
                f"Fixture case {case.case_id!r} profile {case.profile_id!r} does not match {report_profile_id!r}"
            )
        lm = DummyLM([dict(r) for r in case.scripted_responses])
        with dspy.context(lm=lm, adapter=active_adapter, disable_history=False):
            pred = program(**copy.deepcopy(case.inputs))
        actual_calls = tuple(
            _normalize_rendered_call(entry["messages"]) for entry in lm.history
        )
        if actual_calls != case.expected_calls:
            raise AssetCompatibilityError(
                f"Rendering verification failed for case {case.case_id!r}: "
                f"expected {case.expected_calls!r}, got {actual_calls!r}"
            )
        actual_prediction = {
            k: v for k, v in dict(pred).items() if k != "completions"
        }
        if actual_prediction != case.expected_prediction:
            raise AssetCompatibilityError(
                f"Prediction verification failed for case {case.case_id!r}: "
                f"expected {case.expected_prediction!r}, got {actual_prediction!r}"
            )

    return VerificationReport(
        structure_verified=True,
        rendering_verified=True,
        cases_checked=len(cases),
        profile_id=report_profile_id,
    )


def verify_spec(
    program: dspy.Module,
    *,
    spec: ClassificationSpec,
    cases: Sequence[VerificationCase] = (),
    adapter: dspy.Adapter | None = None,
) -> VerificationReport:
    """Verify restored program structure, instructions, demos, and optional rendering fixtures offline."""
    if not isinstance(spec, ClassificationSpec):
        raise AssetError(f"spec must be a ClassificationSpec, got {type(spec).__name__}")
    return _verify_module_against_parts(
        program,
        contract=spec.contract,
        predictors=spec.predictors,
        report_profile_id=None,
        cases=cases,
        adapter=adapter,
    )


__all__ = [
    "DEFAULT_MAX_ASSET_BYTES",
    "SCHEMA_VERSION",
    "AssetCompatibilityError",
    "AssetError",
    "AssetSerializationError",
    "ClassificationSpec",
    "PredictorAsset",
    "PredictorContract",
    "ProgramFactoryRegistry",
    "SpecContract",
    "SpecDefinition",
    "VerificationCase",
    "VerificationReport",
    "bind_program",
    "build_verification_cases",
    "deserialize_spec",
    "export_spec",
    "export_spec_candidate",
    "restore_spec",
    "serialize_spec",
    "spec_from_dict",
    "spec_to_dict",
    "verify_spec",
]
