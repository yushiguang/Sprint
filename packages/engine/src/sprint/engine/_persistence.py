"""Versioned allowlisted JSON persistence, object envelopes, CAS commits, and cursors."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import importlib
import json
import math
import re
import sys
import uuid
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType, UnionType
from typing import TYPE_CHECKING, Any, Protocol

import dspy
from dspy.lm15 import Usage

from sprint.engine._wire_types import WIRE_TYPES
from sprint.engine.storage import (
    CommitConflictError,
    CommitUnconfirmed,
    CursorError,
    ObjectNotFoundError,
    RevisionConflictError,
    SerializationError,
    StorageCorruptionError,
    TaskNotFoundError,
    TaskStorage,
)

if TYPE_CHECKING:
    from sprint.engine.tasks import Task

__all__ = [
    "REQUIRED_ROOT_KEYS",
    "SCHEMA_VERSION",
    "Codec",
    "Repository",
    "decode_cursor",
    "decode_object_envelope",
    "decode_root_envelope",
    "empty_root",
    "encode_cursor",
    "encode_object_envelope",
    "encode_root_envelope",
    "freeze_root",
    "resolve_commit",
    "validate_root",
]

SCHEMA_VERSION = 2
OBJECT_REF_PREFIX = "obj:v2:"
TYPE_TAG = "__sprint_type__"
MAX_CODEC_DEPTH = 64

# Temporary bridge: legacy v0.1 root keys ("definition", "programs") remain
# alongside v0.2 catalog sections ("specs", "models", "programs") while upper
# waves migrate to ClassificationSpec / ModelProfile / Program (ADR-0002).
REQUIRED_ROOT_KEYS = (
    "definition",
    "datasets",
    "specs",
    "models",
    "programs",
    "runs",
    "results",
    "samples",
    "diagnostics",
    "active",
)
ROOT_MAP_KEYS = (
    "datasets",
    "specs",
    "models",
    "programs",
    "runs",
    "results",
    "samples",
    "diagnostics",
)
OPTIONAL_ROOT_MAP_KEYS = ("comparisons", "records", "validation_records", "run_metadata")

_WIRE_PACKAGE = "sprint.engine"
_PACKAGE = "sprint.engine"
_ADMITTED_TYPES = frozenset(WIRE_TYPES)
# Method-only interfaces for EvaluationPolicy values, never wire IDs themselves.
_POLICY_PROTOCOLS = frozenset(
    {
        "sprint.engine.scoring.Scorer",
        "sprint.engine.scoring.ScoreAggregator",
        "sprint.engine.metrics.EvaluationMetric",
        "sprint.engine.metrics.ObjectiveMetric",
        "sprint.engine.feedback.FeedbackProvider",
        "sprint.engine.feedback.ContrastRetriever",
    }
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_BUILTIN_TYPES: dict[str, Any] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "NoneType": type(None),
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "frozenset": frozenset,
    "str|None": str | None,
    "int|None": int | None,
    "float|None": float | None,
    "bool|None": bool | None,
}
_BUILTIN_TYPE_TO_NAME: dict[Any, str] = {tp: name for name, tp in ALLOWED_BUILTIN_TYPES.items()}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _ordered_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=False,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise StorageCorruptionError(f"Duplicate JSON object key: {key!r}")
        out[key] = val
    return out


def _reject_nonfinite_constant(token: str) -> Any:
    raise StorageCorruptionError(f"Non-finite JSON numeric constant is forbidden: {token!r}")


def _strict_json_loads(raw: bytes | str) -> Any:
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError as exc:
        raise StorageCorruptionError("Stored payload is not valid UTF-8") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except StorageCorruptionError:
        raise
    except Exception as exc:
        raise StorageCorruptionError(f"Stored payload is not valid JSON: {exc}") from exc


def _require_nonblank(name: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonblank string")
    return value


def _check_extension_lineage(cls: type) -> None:
    """Allow policy interfaces as bases, never reserved IDs or inherited engine state."""
    if cls.__module__ == "builtins":
        raise TypeError("extra_types cannot claim a builtin type ID")
    for base in cls.__mro__:
        path = f"{base.__module__}.{base.__qualname__}"
        if base is not Usage and not path.startswith(
            (f"{_PACKAGE}.", "classification_engine.", "dspy.lm15.")
        ):
            continue
        # Check the actual definition without importing upper layers. A protocol
        # alongside an unsafe second base must not exempt the rest of the MRO.
        module = sys.modules.get(base.__module__)
        if (
            base is not cls
            and path in _POLICY_PROTOCOLS
            and Protocol in base.__bases__
            and not dataclasses.is_dataclass(base)
            and module is not None
            and vars(module).get(base.__qualname__) is base
        ):
            continue
        raise TypeError("extra_types cannot extend or replace reserved wire types")


class Codec:
    """Safe allowlisted JSON codec for classification engine persistence values.

    Supported types:
    - JSON primitives: ``None``, ``bool``, ``int``, finite ``float``, ``str``
    - Containers: ``list``, ``tuple``, ``frozenset``, ``dict`` / ``MappingProxyType``
      (including tuple and allowlisted hashable mapping keys)
    - Allowlisted builtin ``type`` objects: ``str``, ``int``, ``float``, ``bool``,
      ``NoneType``, ``list``, ``dict``, ``tuple``, ``frozenset``
    - ``dspy.Example`` (preserving ``_input_keys`` via ``.with_inputs(...)``)
    - ``dspy.Prediction``
    - ``dspy.lm15.Usage``
    - Explicit v2 ``StrEnum`` and ``dataclass`` definitions, plus external
      value types registered via ``extra_types``.

    Explicitly forbidden:
    - Live ``dspy.Module`` instances (must be stripped before persistence)
    - Non-finite floats (``NaN``, ``Infinity``, ``-Infinity``)
    - Arbitrary callables, closures, modules, or non-allowlisted classes
    """

    def __init__(self, extra_types: Iterable[type] = ()) -> None:
        self._extra_by_key: dict[tuple[str, str], type] = {}
        for cls in extra_types:
            if not isinstance(cls, type):
                raise TypeError(f"extra_types entries must be types, got {type(cls).__name__}")
            if issubclass(cls, dspy.Module):
                raise TypeError("dspy.Module subclasses cannot be allowlisted for serialization")
            _check_extension_lineage(cls)
            if not (dataclasses.is_dataclass(cls) or issubclass(cls, StrEnum)):
                raise TypeError(
                    f"extra_types entry {cls!r} must be a dataclass or StrEnum subclass"
                )
            key = (cls.__module__, cls.__qualname__)
            if self._extra_by_key.setdefault(key, cls) is not cls:
                raise TypeError("Conflicting extra_types definitions for the same wire ID")

    def encode(self, value: Any) -> Any:
        return self._encode(value, depth=0, path="$")

    def decode(self, raw: Any) -> Any:
        return self._decode(raw, depth=0, path="$")

    def _wire_identity(self, cls: type) -> tuple[str, str] | None:
        if cls is Usage:
            return ("dspy.lm15", "Usage")
        module_name, name = cls.__module__, cls.__qualname__
        if self._extra_by_key.get((module_name, name)) is cls:
            return (module_name, name)
        kind = "enum" if issubclass(cls, StrEnum) else "dataclass"
        if (module_name, name, kind) not in _ADMITTED_TYPES:
            return None
        module = sys.modules.get(module_name)
        if module is None or vars(module).get(name) is not cls or cls.__name__ != name:
            return None
        return (module_name, name)

    def _resolve_type(self, module_name: str, type_name: str, *, expect: str) -> type:
        if type(module_name) is not str or type(type_name) is not str:
            raise StorageCorruptionError("Invalid encoded type metadata")
        key = (module_name, type_name)
        if key in self._extra_by_key:
            cls = self._extra_by_key[key]
        elif expect == "dataclass" and key == ("dspy.lm15", "Usage"):
            cls = Usage
        elif (module_name, type_name, expect) in _ADMITTED_TYPES:
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:
                raise StorageCorruptionError(
                    f"Allowlisted module {module_name!r} could not be imported"
                ) from exc
            candidate = vars(module).get(type_name)
            if not isinstance(candidate, type):
                raise StorageCorruptionError("Missing allowlisted type definition")
            cls = candidate
        else:
            raise StorageCorruptionError("Type is not in the deserialization allowlist")

        if self._wire_identity(cls) != key:
            raise StorageCorruptionError("Non-canonical allowlisted type definition")
        if expect == "dataclass":
            if not dataclasses.is_dataclass(cls) or issubclass(cls, (dspy.Module, StrEnum)):
                raise StorageCorruptionError(
                    f"Type {module_name}.{type_name} is not an allowlisted dataclass"
                )
        elif expect == "enum" and not issubclass(cls, StrEnum):
            raise StorageCorruptionError(
                f"Type {module_name}.{type_name} is not an allowlisted StrEnum"
            )
        return cls

    def _validate_mapping_key(self, key: Any, *, path: str) -> None:
        if key is None or type(key) in (bool, int, str):
            return
        if isinstance(key, StrEnum):
            if self._wire_identity(type(key)) is None:
                raise SerializationError(
                    f"Non-allowlisted StrEnum key {type(key)!r} at {path}"
                )
            return
        if type(key) is tuple:
            for idx, part in enumerate(key):
                self._validate_mapping_key(part, path=f"{path}[key:{idx}]")
            return
        raise SerializationError(
            f"Unsupported mapping key type {type(key).__name__!r} at {path}; "
            "allowed keys are str, int, bool, None, allowlisted StrEnum, and tuples thereof"
        )

    def _encode(self, value: Any, *, depth: int, path: str) -> Any:
        if depth > MAX_CODEC_DEPTH:
            raise SerializationError(f"Maximum nesting depth exceeded at {path}")

        if value is None:
            return None
        val_type = type(value)
        if val_type is bool:
            return value
        if val_type is int:
            return value
        if val_type is float:
            if not math.isfinite(value):
                raise SerializationError(f"Non-finite float {value!r} is not allowed at {path}")
            return value
        if isinstance(value, StrEnum):
            ident = self._wire_identity(val_type)
            if ident is None:
                raise SerializationError(
                    f"StrEnum {val_type.__module__}.{val_type.__qualname__} is not allowlisted at {path}"
                )
            return {
                TYPE_TAG: "enum",
                "module": ident[0],
                "name": ident[1],
                "value": str(value.value),
            }
        if val_type is str:
            return value

        if isinstance(value, dspy.Module):
            raise SerializationError(
                f"Live dspy.Module ({val_type.__name__}) cannot be serialized at {path}; "
                "strip live modules before persistence"
            )

        if val_type is dspy.Prediction:
            if getattr(value, "_completions", None) is not None:
                raise SerializationError(
                    f"dspy.Prediction with raw completions cannot be serialized at {path}"
                )
            store = dict(value._store)
            return {
                TYPE_TAG: "dspy.Prediction",
                "store": self._encode(store, depth=depth + 1, path=f"{path}._store"),
            }

        if val_type is dspy.Example:
            store = dict(value._store)
            raw_input_keys = getattr(value, "_input_keys", None)
            if raw_input_keys is None:
                encoded_input_keys: list[str] | None = None
            else:
                for key in raw_input_keys:
                    if type(key) is not str:
                        raise SerializationError(
                            f"dspy.Example input key must be str, got {type(key).__name__} at {path}"
                        )
                encoded_input_keys = sorted(raw_input_keys)
            return {
                TYPE_TAG: "dspy.Example",
                "store": self._encode(store, depth=depth + 1, path=f"{path}._store"),
                "input_keys": encoded_input_keys,
            }

        if isinstance(value, (type, UnionType)):
            type_name = _BUILTIN_TYPE_TO_NAME.get(value)
            if type_name is None:
                raise SerializationError(
                    f"Type object {value!r} is not in the allowlist at {path}"
                )
            return {TYPE_TAG: "builtin_type", "name": type_name}

        if val_type is list:
            return [
                self._encode(item, depth=depth + 1, path=f"{path}[{idx}]")
                for idx, item in enumerate(value)
            ]

        if val_type is tuple:
            return {
                TYPE_TAG: "tuple",
                "items": [
                    self._encode(item, depth=depth + 1, path=f"{path}[{idx}]")
                    for idx, item in enumerate(value)
                ],
            }

        if val_type is frozenset:
            encoded_items = [
                self._encode(item, depth=depth + 1, path=f"{path}{{item}}") for item in value
            ]
            encoded_items.sort(key=_canonical_json)
            return {TYPE_TAG: "frozenset", "items": encoded_items}

        if val_type in (dict, MappingProxyType):
            if all(type(k) is str for k in value) and TYPE_TAG not in value:
                return {
                    k: self._encode(v, depth=depth + 1, path=f"{path}.{k}")
                    for k, v in sorted(value.items())
                }
            entries: list[tuple[str, list[Any]]] = []
            for k, v in value.items():
                self._validate_mapping_key(k, path=path)
                ek = self._encode(k, depth=depth + 1, path=f"{path}[key]")
                ev = self._encode(v, depth=depth + 1, path=f"{path}[{k!r}]")
                entries.append((_canonical_json(ek), [ek, ev]))
            entries.sort(key=lambda pair: pair[0])
            return {TYPE_TAG: "mapping", "entries": [pair[1] for pair in entries]}

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            ident = self._wire_identity(val_type)
            if ident is None:
                raise SerializationError(
                    f"Dataclass {val_type.__module__}.{val_type.__qualname__} "
                    f"is not allowlisted at {path}"
                )
            encoded_fields: dict[str, Any] = {}
            for fld in dataclasses.fields(value):
                if not fld.init:
                    continue
                encoded_fields[fld.name] = self._encode(
                    getattr(value, fld.name),
                    depth=depth + 1,
                    path=f"{path}.{fld.name}",
                )
            return {
                TYPE_TAG: "dataclass",
                "module": ident[0],
                "name": ident[1],
                "fields": encoded_fields,
            }

        raise SerializationError(
            f"Unsupported type {val_type.__module__}.{val_type.__qualname__} at {path}"
        )

    def _decode(self, raw: Any, *, depth: int, path: str) -> Any:
        if depth > MAX_CODEC_DEPTH:
            raise StorageCorruptionError(f"Maximum nesting depth exceeded at {path}")

        if raw is None or type(raw) in (bool, int, str):
            return raw
        if type(raw) is float:
            if not math.isfinite(raw):
                raise StorageCorruptionError(f"Non-finite float at {path}")
            return raw
        if type(raw) is list:
            return [
                self._decode(item, depth=depth + 1, path=f"{path}[{idx}]")
                for idx, item in enumerate(raw)
            ]
        if type(raw) is not dict:
            raise StorageCorruptionError(f"Unexpected JSON value type {type(raw).__name__} at {path}")

        if TYPE_TAG not in raw:
            return {
                k: self._decode(v, depth=depth + 1, path=f"{path}.{k}")
                for k, v in raw.items()
            }

        tag = raw[TYPE_TAG]
        if tag == "tuple":
            if set(raw.keys()) != {TYPE_TAG, "items"} or type(raw["items"]) is not list:
                raise StorageCorruptionError(f"Malformed tuple encoding at {path}")
            return tuple(
                self._decode(item, depth=depth + 1, path=f"{path}[{idx}]")
                for idx, item in enumerate(raw["items"])
            )

        if tag == "frozenset":
            if set(raw.keys()) != {TYPE_TAG, "items"} or type(raw["items"]) is not list:
                raise StorageCorruptionError(f"Malformed frozenset encoding at {path}")
            items = [
                self._decode(item, depth=depth + 1, path=f"{path}{{item}}")
                for item in raw["items"]
            ]
            try:
                return frozenset(items)
            except TypeError as exc:
                raise StorageCorruptionError(
                    f"Unhashable item in frozenset encoding at {path}"
                ) from exc

        if tag == "mapping":
            if set(raw.keys()) != {TYPE_TAG, "entries"} or type(raw["entries"]) is not list:
                raise StorageCorruptionError(f"Malformed mapping encoding at {path}")
            result: dict[Any, Any] = {}
            for idx, entry in enumerate(raw["entries"]):
                if type(entry) is not list or len(entry) != 2:
                    raise StorageCorruptionError(f"Malformed mapping entry at {path}[{idx}]")
                k = self._decode(entry[0], depth=depth + 1, path=f"{path}[{idx}].key")
                try:
                    self._validate_mapping_key(k, path=f"{path}[{idx}].key")
                except SerializationError as exc:
                    raise StorageCorruptionError(str(exc)) from exc
                if k in result:
                    raise StorageCorruptionError(f"Duplicate decoded mapping key {k!r} at {path}")
                result[k] = self._decode(entry[1], depth=depth + 1, path=f"{path}[{idx}].value")
            return result

        if tag == "builtin_type":
            if set(raw.keys()) != {TYPE_TAG, "name"} or type(raw["name"]) is not str:
                raise StorageCorruptionError(f"Malformed builtin_type encoding at {path}")
            resolved = ALLOWED_BUILTIN_TYPES.get(raw["name"])
            if resolved is None:
                raise StorageCorruptionError(
                    f"Type name {raw['name']!r} is not in builtin type allowlist at {path}"
                )
            return resolved

        if tag == "enum":
            if (
                set(raw.keys()) != {TYPE_TAG, "module", "name", "value"}
                or type(raw["value"]) is not str
            ):
                raise StorageCorruptionError(f"Malformed enum encoding at {path}")
            enum_cls = self._resolve_type(raw["module"], raw["name"], expect="enum")
            try:
                return enum_cls(raw["value"])
            except ValueError as exc:
                raise StorageCorruptionError(
                    f"Invalid value {raw['value']!r} for {enum_cls.__name__} at {path}"
                ) from exc

        if tag == "dspy.Prediction":
            if set(raw.keys()) != {TYPE_TAG, "store"}:
                raise StorageCorruptionError(f"Malformed dspy.Prediction encoding at {path}")
            store = self._decode(raw["store"], depth=depth + 1, path=f"{path}.store")
            if type(store) is not dict or not all(type(k) is str for k in store):
                raise StorageCorruptionError(f"dspy.Prediction store must be a str dict at {path}")
            return dspy.Prediction(store)

        if tag == "dspy.Example":
            if set(raw.keys()) != {TYPE_TAG, "store", "input_keys"}:
                raise StorageCorruptionError(f"Malformed dspy.Example encoding at {path}")
            store = self._decode(raw["store"], depth=depth + 1, path=f"{path}.store")
            if type(store) is not dict or not all(type(k) is str for k in store):
                raise StorageCorruptionError(f"dspy.Example store must be a str dict at {path}")
            input_keys = raw["input_keys"]
            if input_keys is not None and (
                type(input_keys) is not list or not all(type(k) is str for k in input_keys)
            ):
                raise StorageCorruptionError(
                    f"dspy.Example input_keys must be list[str] or None at {path}"
                )
            example = dspy.Example(store)
            if input_keys is not None:
                example = example.with_inputs(*input_keys)
            return example

        if tag == "dataclass":
            if (
                set(raw.keys()) != {TYPE_TAG, "module", "name", "fields"}
                or type(raw["fields"]) is not dict
            ):
                raise StorageCorruptionError(f"Malformed dataclass encoding at {path}")
            dc_cls = self._resolve_type(raw["module"], raw["name"], expect="dataclass")
            allowed_fields = {fld.name for fld in dataclasses.fields(dc_cls) if fld.init}
            raw_fields = raw["fields"]
            unknown = set(raw_fields.keys()) - allowed_fields
            if unknown:
                raise StorageCorruptionError(
                    f"Unknown fields {sorted(unknown)} for {dc_cls.__name__} at {path}"
                )
            decoded_fields = {
                fname: self._decode(fval, depth=depth + 1, path=f"{path}.{fname}")
                for fname, fval in raw_fields.items()
            }
            try:
                return dc_cls(**decoded_fields)
            except Exception as exc:
                raise StorageCorruptionError(
                    f"Failed to reconstruct {dc_cls.__name__} at {path}: {exc}"
                ) from exc

        raise StorageCorruptionError(f"Unknown encoded type tag {tag!r} at {path}")


def empty_root() -> dict[str, Any]:
    """Return a fresh mutable empty task catalog root."""
    return {
        "definition": None,
        "datasets": {},
        "specs": {},
        "models": {},
        "programs": {},
        "runs": {},
        "results": {},
        "samples": {},
        "diagnostics": {},
        "active": None,
    }


def _copy_root(root: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {
        "definition": root["definition"],
        "datasets": dict(root["datasets"]),
        "specs": dict(root["specs"]),
        "models": dict(root["models"]),
        "programs": dict(root["programs"]),
        "runs": dict(root["runs"]),
        "results": dict(root["results"]),
        "samples": dict(root["samples"]),
        "diagnostics": dict(root["diagnostics"]),
        "active": root["active"],
    }
    for key in OPTIONAL_ROOT_MAP_KEYS:
        if key in root:
            copied[key] = dict(root[key])
    return copied


def freeze_root(root: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return an immutable snapshot of a validated root catalog."""
    frozen: dict[str, Any] = {
        "definition": root["definition"],
        "datasets": MappingProxyType(dict(root["datasets"])),
        "specs": MappingProxyType(dict(root["specs"])),
        "models": MappingProxyType(dict(root["models"])),
        "programs": MappingProxyType(dict(root["programs"])),
        "runs": MappingProxyType(dict(root["runs"])),
        "results": MappingProxyType(dict(root["results"])),
        "samples": MappingProxyType(dict(root["samples"])),
        "diagnostics": MappingProxyType(dict(root["diagnostics"])),
        "active": root["active"],
    }
    for key in OPTIONAL_ROOT_MAP_KEYS:
        if key in root:
            frozen[key] = MappingProxyType(dict(root[key]))
    return MappingProxyType(frozen)


def validate_root(root: Any) -> dict[str, Any]:
    """Validate root catalog shape and return a normalized copy preserving section key order."""
    if not isinstance(root, Mapping):
        raise StorageCorruptionError("Task root must be a mapping")
    allowed_keys = set(REQUIRED_ROOT_KEYS) | set(OPTIONAL_ROOT_MAP_KEYS)
    missing = set(REQUIRED_ROOT_KEYS) - set(root.keys())
    if missing:
        raise StorageCorruptionError(f"Task root is missing required keys: {sorted(missing)}")
    unknown = set(root.keys()) - allowed_keys
    if unknown:
        raise StorageCorruptionError(f"Task root contains unknown keys: {sorted(unknown)}")

    definition = root["definition"]
    if definition is not None and (type(definition) is not str or not definition.strip()):
        raise StorageCorruptionError("Task root 'definition' must be a nonblank ref string or None")

    active = root["active"]
    if active is not None and (type(active) is not str or not active.strip()):
        raise StorageCorruptionError("Task root 'active' must be a nonblank run_id string or None")

    normalized: dict[str, Any] = {"definition": definition}
    for section in ROOT_MAP_KEYS:
        mapping = root[section]
        if not isinstance(mapping, Mapping):
            raise StorageCorruptionError(f"Task root section {section!r} must be a mapping")
        clean_section: dict[str, str] = {}
        for entry_id, obj_ref in mapping.items():
            if type(entry_id) is not str or not entry_id.strip():
                raise StorageCorruptionError(
                    f"Task root section {section!r} contains non-string or blank key {entry_id!r}"
                )
            if type(obj_ref) is not str or not obj_ref.strip():
                raise StorageCorruptionError(
                    f"Task root section {section!r}[{entry_id!r}] must be a nonblank object ref"
                )
            clean_section[entry_id] = obj_ref
        normalized[section] = clean_section

    normalized["active"] = active

    for section in OPTIONAL_ROOT_MAP_KEYS:
        if section not in root:
            continue
        mapping = root[section]
        if not isinstance(mapping, Mapping):
            raise StorageCorruptionError(f"Task root section {section!r} must be a mapping")
        clean_opt: dict[str, str] = {}
        for entry_id, obj_ref in mapping.items():
            if type(entry_id) is not str or not entry_id.strip():
                raise StorageCorruptionError(
                    f"Task root section {section!r} contains invalid key {entry_id!r}"
                )
            if type(obj_ref) is not str or not obj_ref.strip():
                raise StorageCorruptionError(
                    f"Task root section {section!r}[{entry_id!r}] must be a nonblank object ref"
                )
            clean_opt[entry_id] = obj_ref
        normalized[section] = clean_opt

    return normalized


def collect_root_refs(root: Mapping[str, Any]) -> set[str]:
    """Collect every object reference reachable from a validated root catalog."""
    refs: set[str] = set()
    if root.get("definition") is not None:
        refs.add(root["definition"])
    for section in (*ROOT_MAP_KEYS, *OPTIONAL_ROOT_MAP_KEYS):
        mapping = root.get(section)
        if mapping:
            refs.update(mapping.values())
    return refs


def encode_object_envelope(
    task_id: str, value: Any, *, codec: Codec | None = None
) -> tuple[str, bytes]:
    """Encode ``value`` into a content-addressed, integrity-checked immutable object envelope."""
    _require_nonblank("task_id", task_id)
    active_codec = codec or Codec()
    encoded_payload = active_codec.encode(value)
    canonical_payload = _canonical_json(encoded_payload).encode("utf-8")
    digest = hashlib.sha256(canonical_payload).hexdigest()
    ref = f"{OBJECT_REF_PREFIX}{digest}"
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "kind": "object",
        "task_id": task_id,
        "key": ref,
        "sha256": digest,
        "payload": encoded_payload,
    }
    return ref, _canonical_json(envelope).encode("utf-8")


def validate_object_envelope(
    task_id: str, key: str, raw: bytes
) -> dict[str, Any]:
    """Parse and validate an immutable object envelope without decoding domain types."""
    _require_nonblank("task_id", task_id)
    _require_nonblank("key", key)
    if not isinstance(raw, bytes):
        raise StorageCorruptionError(f"Object {key!r} payload is not bytes")
    envelope = _strict_json_loads(raw)
    if type(envelope) is not dict:
        raise StorageCorruptionError(f"Object {key!r} envelope must be a JSON object")
    expected_keys = {"schema_version", "kind", "task_id", "key", "sha256", "payload"}
    if set(envelope.keys()) != expected_keys:
        raise StorageCorruptionError(f"Object {key!r} has malformed envelope fields")
    if envelope["schema_version"] != SCHEMA_VERSION:
        raise StorageCorruptionError(
            f"Unsupported object schema_version {envelope['schema_version']!r} for {key!r}"
        )
    if envelope["kind"] != "object":
        raise StorageCorruptionError(f"Expected kind='object' for {key!r}, got {envelope['kind']!r}")
    if envelope["task_id"] != task_id:
        raise StorageCorruptionError(
            f"Object {key!r} belongs to task {envelope['task_id']!r}, expected {task_id!r}"
        )
    if envelope["key"] != key:
        raise StorageCorruptionError(
            f"Object envelope key {envelope['key']!r} does not match requested key {key!r}"
        )
    recorded_sha = envelope["sha256"]
    if type(recorded_sha) is not str or not _SHA256_HEX_RE.match(recorded_sha):
        raise StorageCorruptionError(f"Invalid sha256 digest in envelope for {key!r}")
    if key.startswith("obj:v1:"):
        raise StorageCorruptionError(
            f"Legacy v1 object key {key!r} is unsupported in schema version {SCHEMA_VERSION}"
        )
    if key.startswith(OBJECT_REF_PREFIX):
        key_digest = key[len(OBJECT_REF_PREFIX):]
        if not hmac.compare_digest(key_digest, recorded_sha):
            raise StorageCorruptionError(
                f"Object key digest mismatch for {key!r}"
            )
    actual_sha = hashlib.sha256(
        _canonical_json(envelope["payload"]).encode("utf-8")
    ).hexdigest()
    if not hmac.compare_digest(actual_sha, recorded_sha):
        raise StorageCorruptionError(
            f"Object {key!r} failed sha256 content integrity check"
        )
    return envelope


def decode_object_envelope(
    task_id: str, key: str, raw: bytes, *, codec: Codec | None = None
) -> Any:
    """Validate an immutable object envelope and decode its payload via the allowlisted codec."""
    envelope = validate_object_envelope(task_id, key, raw)
    active_codec = codec or Codec()
    return active_codec.decode(envelope["payload"])


def encode_root_envelope(task_id: str, root: Mapping[str, Any]) -> bytes:
    """Validate and encode a task root catalog into a versioned integrity-checked envelope.

    Section key order (e.g. chronological run registration order) is preserved.
    """
    _require_nonblank("task_id", task_id)
    normalized = validate_root(root)
    root_json = _ordered_json(normalized).encode("utf-8")
    digest = hashlib.sha256(root_json).hexdigest()
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "kind": "root",
        "task_id": task_id,
        "sha256": digest,
        "root": normalized,
    }
    return _ordered_json(envelope).encode("utf-8")


def decode_root_envelope(task_id: str, raw: bytes) -> dict[str, Any]:
    """Parse, validate integrity/schema, and return a mutable copy of a task root catalog."""
    _require_nonblank("task_id", task_id)
    if not isinstance(raw, bytes):
        raise StorageCorruptionError("Task root payload is not bytes")
    envelope = _strict_json_loads(raw)
    if type(envelope) is not dict:
        raise StorageCorruptionError("Task root envelope must be a JSON object")
    expected_keys = {"schema_version", "kind", "task_id", "sha256", "root"}
    if set(envelope.keys()) != expected_keys:
        raise StorageCorruptionError("Task root has malformed envelope fields")
    if envelope["schema_version"] != SCHEMA_VERSION:
        raise StorageCorruptionError(
            f"Unsupported root schema_version {envelope['schema_version']!r}"
        )
    if envelope["kind"] != "root":
        raise StorageCorruptionError(f"Expected kind='root', got {envelope['kind']!r}")
    if envelope["task_id"] != task_id:
        raise StorageCorruptionError(
            f"Root envelope belongs to task {envelope['task_id']!r}, expected {task_id!r}"
        )
    recorded_sha = envelope["sha256"]
    if type(recorded_sha) is not str or not _SHA256_HEX_RE.match(recorded_sha):
        raise StorageCorruptionError("Invalid sha256 digest in root envelope")
    normalized = validate_root(envelope["root"])
    actual_sha = hashlib.sha256(_ordered_json(normalized).encode("utf-8")).hexdigest()
    if not hmac.compare_digest(actual_sha, recorded_sha):
        raise StorageCorruptionError("Task root failed sha256 content integrity check")
    return normalized


def encode_cursor(
    *,
    task_id: str,
    revision: int,
    scope: str,
    params: Mapping[str, Any],
    offset: int,
) -> str:
    """Encode an opaque pagination cursor bound to task, revision, scope, and query params."""
    payload = {
        "v": SCHEMA_VERSION,
        "task_id": task_id,
        "revision": revision,
        "scope": scope,
        "params": dict(params),
        "offset": offset,
    }
    raw = _canonical_json(payload).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_cursor(
    cursor: str | None,
    *,
    expected_task_id: str,
    expected_revision: int,
    expected_scope: str,
    expected_params: Mapping[str, Any],
) -> int:
    """Decode and strictly verify a bound pagination cursor, returning the start offset."""
    if cursor is None:
        return 0
    if type(cursor) is not str or not cursor:
        raise CursorError("Cursor must be a non-empty string")
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = _strict_json_loads(raw)
    except Exception as exc:
        raise CursorError("Malformed pagination cursor") from exc
    if type(data) is not dict:
        raise CursorError("Malformed pagination cursor payload")
    expected_keys = {"v", "task_id", "revision", "scope", "params", "offset"}
    if set(data.keys()) != expected_keys:
        raise CursorError("Pagination cursor has invalid structure")
    if data["v"] != SCHEMA_VERSION:
        raise CursorError(f"Unsupported cursor version {data['v']!r}")
    if data["task_id"] != expected_task_id:
        raise CursorError("Cursor does not match this task")
    if data["revision"] != expected_revision:
        raise CursorError("Cursor does not match this task revision")
    if data["scope"] != expected_scope:
        raise CursorError("Cursor does not match this query scope")
    if data["params"] != dict(expected_params):
        raise CursorError("Cursor parameters do not match this query's filter or sort")
    offset = data["offset"]
    if type(offset) is not int or offset < 0:
        raise CursorError("Cursor offset must be a non-negative integer")
    return offset


def paginate_items[T](
    items: Sequence[T],
    *,
    task_id: str,
    revision: int,
    scope: str,
    params: Mapping[str, Any],
    cursor: str | None,
    limit: int,
) -> tuple[tuple[T, ...], str | None, int]:
    """Slice ``items`` with strict cursor binding and return ``(page_items, next_cursor, total)``."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    offset = decode_cursor(
        cursor,
        expected_task_id=task_id,
        expected_revision=revision,
        expected_scope=scope,
        expected_params=params,
    )
    total = len(items)
    if offset > total:
        raise CursorError(f"Cursor offset {offset} exceeds total item count {total}")
    end = min(offset + limit, total)
    page_items = tuple(items[offset:end])
    next_cursor = (
        encode_cursor(
            task_id=task_id,
            revision=revision,
            scope=scope,
            params=params,
            offset=end,
        )
        if end < total
        else None
    )
    return page_items, next_cursor, total


def resolve_commit(
    storage: TaskStorage,
    task_id: str,
    commit_id: str,
    *,
    expected_root_bytes: bytes | None = None,
) -> int | None:
    """Query storage for ``commit_id`` and verify the committed root at that revision."""
    _require_nonblank("task_id", task_id)
    _require_nonblank("commit_id", commit_id)
    rev = storage.find_commit(task_id, commit_id)
    if rev is None:
        return None
    if type(rev) is not int or rev < 1:
        raise StorageCorruptionError(
            f"Storage returned invalid revision {rev!r} for commit {commit_id!r}"
        )
    row = storage.read_root(task_id, revision=rev)
    if row is None:
        raise StorageCorruptionError(
            f"Commit {commit_id!r} references missing root revision {rev} for task {task_id!r}"
        )
    actual_rev, actual_bytes = row
    if actual_rev != rev:
        raise StorageCorruptionError(
            f"Storage returned revision {actual_rev} when reading committed revision {rev}"
        )
    if expected_root_bytes is not None and actual_bytes != expected_root_bytes:
        raise CommitConflictError(
            task_id,
            commit_id,
            f"Commit {commit_id!r} for task {task_id!r} was committed with different content",
        )
    decode_root_envelope(task_id, actual_bytes)
    return rev


class Repository:
    """Internal persistence unit of work over :class:`TaskStorage`.

    Provides object staging (:meth:`put`), validated reads (:meth:`get`),
    a mutable working copy of the catalog (:attr:`root`), compare-and-swap
    commits with lost-confirmation recovery (:meth:`commit`), and pinned
    read-only views (:meth:`view`).
    """

    def __init__(
        self,
        storage: TaskStorage,
        task_id: str,
        revision: int | None = None,
        *,
        extra_types: Iterable[type] = (),
    ) -> None:
        _require_nonblank("task_id", task_id)
        if revision is not None and (type(revision) is not int or revision < 1):
            raise ValueError("revision must be a positive integer or None")
        self._storage = storage
        self._task_id = task_id
        self._codec = Codec(extra_types=extra_types)

        row = storage.read_root(task_id, revision=revision)
        if row is None:
            if revision is not None:
                raise TaskNotFoundError(task_id, revision=revision)
            self._revision = 0
            self._committed_root: dict[str, Any] | None = None
            self._committed_refs: set[str] = set()
            self.root: dict[str, Any] = empty_root()
        else:
            rev, raw_root = row
            if type(rev) is not int or rev < 1:
                raise StorageCorruptionError(f"Storage returned invalid root revision {rev!r}")
            if revision is not None and rev != revision:
                raise StorageCorruptionError(
                    f"Storage returned revision {rev} when revision {revision} was requested"
                )
            parsed = decode_root_envelope(task_id, raw_root)
            self._revision = rev
            self._committed_root = _copy_root(parsed)
            self._committed_refs = collect_root_refs(parsed)
            self.root = _copy_root(parsed)

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def revision(self) -> int:
        return self._revision

    def put(self, value: Any) -> str:
        """Encode and persist ``value`` as an immutable object, returning its opaque ref."""
        ref, envelope_bytes = encode_object_envelope(
            self._task_id, value, codec=self._codec
        )
        self._storage.put_object(self._task_id, ref, envelope_bytes)
        return ref

    def get(self, ref: str) -> Any:
        """Read, validate, and decode an immutable object for this task by opaque ``ref``."""
        _require_nonblank("ref", ref)
        try:
            raw = self._storage.read_object(self._task_id, ref)
        except ObjectNotFoundError:
            raise
        except LookupError as exc:
            raise ObjectNotFoundError(self._task_id, ref) from exc
        return decode_object_envelope(self._task_id, ref, raw, codec=self._codec)

    def view(self) -> Task:
        """Return a lazy :class:`Task` handle pinned to the last committed revision."""
        if self._revision == 0 or self._committed_root is None:
            raise TaskNotFoundError(self._task_id)
        from sprint.engine.tasks import Task

        return Task(
            storage=self._storage,
            task_id=self._task_id,
            revision=self._revision,
            root=freeze_root(self._committed_root),
            codec=self._codec,
        )

    def _verify_new_refs_readable(self, normalized_root: Mapping[str, Any]) -> None:
        new_refs = collect_root_refs(normalized_root) - self._committed_refs
        for ref in sorted(new_refs):
            try:
                raw = self._storage.read_object(self._task_id, ref)
            except ObjectNotFoundError:
                raise
            except LookupError as exc:
                raise ObjectNotFoundError(
                    self._task_id,
                    ref,
                    f"Cannot commit root referencing missing object {ref!r} in task {self._task_id!r}",
                ) from exc
            validate_object_envelope(self._task_id, ref, raw)

    def commit(
        self,
        expected_revision: int,
        *,
        commit_id: str | None = None,
        run_id: str | None = None,
        max_recovery_retries: int = 1,
    ) -> int:
        """Atomically commit ``self.root`` at ``expected_revision`` with commit recovery.

        Validates root schema and verifies all newly added object references are
        readable and intact before committing. If ``commit_root`` fails with an
        ambiguous/transient error, checks ``find_commit`` (verifying exact
        payload match) and retries the identical commit at most
        ``max_recovery_retries`` times before raising :class:`CommitUnconfirmed`.
        """
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a non-negative integer")
        if type(max_recovery_retries) is not int or max_recovery_retries < 0:
            raise ValueError("max_recovery_retries must be a non-negative integer")
        effective_commit_id = (
            _require_nonblank("commit_id", commit_id)
            if commit_id is not None
            else f"commit-{uuid.uuid4().hex}"
        )

        normalized_root = validate_root(self.root)
        self._verify_new_refs_readable(normalized_root)
        root_bytes = encode_root_envelope(self._task_id, normalized_root)

        new_rev = self._commit_with_recovery(
            expected_revision=expected_revision,
            commit_id=effective_commit_id,
            root_bytes=root_bytes,
            run_id=run_id,
            max_recovery_retries=max_recovery_retries,
        )

        self._revision = new_rev
        self._committed_root = _copy_root(normalized_root)
        self._committed_refs = collect_root_refs(normalized_root)
        self.root = _copy_root(normalized_root)
        return new_rev

    def _commit_with_recovery(
        self,
        *,
        expected_revision: int,
        commit_id: str,
        root_bytes: bytes,
        run_id: str | None,
        max_recovery_retries: int,
    ) -> int:
        last_error: Exception | None = None
        for attempt in range(max_recovery_retries + 1):
            try:
                committed = self._storage.commit_root(
                    self._task_id,
                    expected_revision=expected_revision,
                    commit_id=commit_id,
                    data=root_bytes,
                )
            except (RevisionConflictError, CommitConflictError):
                raise
            except Exception as exc:  # noqa: BLE001 - any adapter failure triggers commit recovery
                last_error = exc
                recovered = self._try_confirm_commit(
                    commit_id=commit_id,
                    expected_root_bytes=root_bytes,
                    run_id=run_id,
                    cause=exc,
                )
                if recovered is not None:
                    return recovered
                if attempt < max_recovery_retries:
                    continue
                raise CommitUnconfirmed(
                    self._task_id,
                    commit_id,
                    run_id=run_id,
                ) from last_error

            if type(committed) is not int or committed < 1:
                raise StorageCorruptionError(
                    f"Storage returned invalid committed revision {committed!r}"
                )
            return committed

        raise CommitUnconfirmed(self._task_id, commit_id, run_id=run_id) from last_error

    def _try_confirm_commit(
        self,
        *,
        commit_id: str,
        expected_root_bytes: bytes,
        run_id: str | None,
        cause: Exception,
    ) -> int | None:
        try:
            return resolve_commit(
                self._storage,
                self._task_id,
                commit_id,
                expected_root_bytes=expected_root_bytes,
            )
        except (CommitConflictError, StorageCorruptionError):
            raise
        except Exception as lookup_exc:
            raise CommitUnconfirmed(
                self._task_id,
                commit_id,
                run_id=run_id,
            ) from lookup_exc
