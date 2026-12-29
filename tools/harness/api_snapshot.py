"""Griffe-based deterministic static extractor for Sprint's public API snapshot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import griffe

from harness.paths import HarnessPaths, rel_posix


def _expr_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _docstring_summary(obj: Any) -> str:
    doc = getattr(obj, "docstring", None)
    if doc is None or not getattr(doc, "value", None):
        return ""
    for line in doc.value.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _resolve_alias(obj: Any) -> Any:
    current = obj
    seen: set[int] = set()
    while getattr(current, "is_alias", False) and id(current) not in seen:
        seen.add(id(current))
        current = current.target
    return current


def _format_parameter(param: Any) -> dict[str, Any]:
    return {
        "annotation": _expr_str(param.annotation),
        "default": _expr_str(param.default),
        "kind": param.kind.value if hasattr(param.kind, "value") else str(param.kind),
        "name": param.name,
    }


def _format_signature(func: Any) -> str:
    parts: list[str] = []
    for param in func.parameters:
        chunk = param.name
        if param.annotation is not None:
            chunk += f": {param.annotation}"
        if param.default is not None:
            chunk += f" = {param.default}"
        parts.append(chunk)
    ret = f" -> {func.returns}" if func.returns is not None else ""
    return f"({', '.join(parts)}){ret}"


def _serialize_function(func: Any, repo_root: Path) -> dict[str, Any]:
    source_path = ""
    if getattr(func, "filepath", None):
        source_path = rel_posix(Path(func.filepath), repo_root)
    return {
        "canonical_path": func.canonical_path,
        "kind": "function",
        "parameters": [_format_parameter(p) for p in func.parameters],
        "returns": _expr_str(func.returns),
        "signature": _format_signature(func),
        "source_path": source_path,
        "summary": _docstring_summary(func),
    }


def _serialize_class(cls: Any, repo_root: Path) -> dict[str, Any]:
    source_path = ""
    if getattr(cls, "filepath", None):
        source_path = rel_posix(Path(cls.filepath), repo_root)
    bases = [str(b) for b in getattr(cls, "bases", ())]
    labels = set(getattr(cls, "labels", ()))
    is_dataclass = "dataclass" in labels
    is_enum = any(base in {"StrEnum", "Enum", "enum.StrEnum", "enum.Enum"} for base in bases)

    fields: dict[str, dict[str, Any]] = {}
    methods: dict[str, dict[str, Any]] = {}
    for member_name, raw_member in sorted(cls.members.items()):
        if member_name.startswith("_") and member_name != "__init__":
            continue
        member = _resolve_alias(raw_member)
        if member.is_attribute:
            fields[member_name] = {
                "annotation": _expr_str(member.annotation),
                "default": _expr_str(member.value),
            }
        elif member.is_function:
            if member_name == "__init__" and not is_dataclass:
                # Include explicit __init__ for classes too
                pass
            methods[member_name] = {
                "parameters": [_format_parameter(p) for p in member.parameters],
                "returns": _expr_str(member.returns),
                "signature": _format_signature(member),
                "summary": _docstring_summary(member),
            }

    return {
        "bases": bases,
        "canonical_path": cls.canonical_path,
        "fields": fields,
        "is_dataclass": is_dataclass,
        "is_enum": is_enum,
        "kind": "class",
        "methods": methods,
        "source_path": source_path,
        "summary": _docstring_summary(cls),
    }


def _serialize_symbol(obj: Any, repo_root: Path) -> dict[str, Any]:
    resolved = _resolve_alias(obj)
    if resolved.is_class:
        return _serialize_class(resolved, repo_root)
    if resolved.is_function:
        return _serialize_function(resolved, repo_root)
    source_path = ""
    if getattr(resolved, "filepath", None):
        source_path = rel_posix(Path(resolved.filepath), repo_root)
    return {
        "annotation": _expr_str(getattr(resolved, "annotation", None)),
        "canonical_path": resolved.canonical_path,
        "kind": resolved.kind.value if hasattr(resolved.kind, "value") else str(resolved.kind),
        "source_path": source_path,
        "summary": _docstring_summary(resolved),
        "value": _expr_str(getattr(resolved, "value", None)),
    }


def _iter_modules(pkg: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}

    def _walk(mod: Any) -> None:
        result[mod.path] = mod
        for sub in sorted(mod.modules.values(), key=lambda m: m.path):
            _walk(sub)

    _walk(pkg)
    return result


def extract_api_snapshot(
    paths: HarnessPaths,
    public_modules: list[str] | None = None,
) -> dict[str, Any]:
    """Load sprint.engine via Griffe and build a deterministic public API snapshot."""
    pkg = griffe.load("sprint.engine", search_paths=[str(paths.engine_src_dir)])
    all_modules = _iter_modules(pkg)

    top_exports = sorted(pkg.exports or [])
    public_symbols: dict[str, dict[str, Any]] = {}
    for name in top_exports:
        member = pkg.members.get(name)
        if member is None:
            continue
        public_symbols[name] = _serialize_symbol(member, paths.repo_root)

    if public_modules is None:
        selected_submodules = sorted(
            mod_path
            for mod_path in all_modules
            if mod_path != "sprint.engine"
            and all(not part.startswith("_") for part in mod_path.split("."))
        )
    else:
        selected_submodules = sorted(
            mod_path
            for mod_path in public_modules
            if mod_path != "sprint.engine" and mod_path in all_modules
        )

    submodules_snapshot: dict[str, dict[str, Any]] = {}
    for mod_path in selected_submodules:
        mod = all_modules[mod_path]
        mod_exports = sorted(mod.exports or [])
        symbol_names = (
            mod_exports
            if mod_exports
            else sorted(
                name
                for name, member in mod.members.items()
                if not name.startswith("_") and not getattr(member, "is_alias", False)
            )
        )
        symbols: dict[str, dict[str, Any]] = {}
        for sym_name in symbol_names:
            member = mod.members.get(sym_name)
            if member is None:
                continue
            symbols[sym_name] = _serialize_symbol(member, paths.repo_root)
        submodules_snapshot[mod_path] = {
            "exports": mod_exports,
            "source_path": rel_posix(Path(mod.filepath), paths.repo_root) if mod.filepath else "",
            "symbols": symbols,
        }

    return {
        "exports": top_exports,
        "package": "sprint.engine",
        "public_symbols": public_symbols,
        "schema_version": 1,
        "submodules": submodules_snapshot,
    }
