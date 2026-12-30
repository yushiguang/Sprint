"""Static extractor and backwards-compatibility guard for persistence wire IDs."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from harness.paths import HarnessPaths

_ALLOWED_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STR_ENUM_BASES = {"StrEnum", "enum.StrEnum"}
_DSPY_MODULE_BASES = {"Module", "dspy.Module"}


def _eval_literal(node: ast.AST) -> Any:
    """Evaluate a simple literal AST node (str, int, float, bool, None, tuple, list)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_literal(elt) for elt in node.elts]
    raise ValueError(f"Unsupported non-literal expression in AST: {ast.dump(node)}")


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _is_dataclass_decorator(decorator: ast.AST) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    name = _dotted_name(target)
    return name in {"dataclass", "dataclasses.dataclass"}


def _is_classvar_annotation(annotation: ast.AST | None) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, ast.Subscript):
        return _dotted_name(annotation.value) in {"ClassVar", "typing.ClassVar"}
    return _dotted_name(annotation) in {"ClassVar", "typing.ClassVar"}


def _enum_member_values(class_node: ast.ClassDef) -> list[str]:
    values: list[str] = []
    for stmt in class_node.body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            values.append(stmt.value.value)
    return sorted(set(values))


def _dataclass_fields(class_node: ast.ClassDef) -> list[str]:
    fields: list[str] = []
    for stmt in class_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if _is_classvar_annotation(stmt.annotation):
                continue
            fields.append(stmt.target.id)
    return sorted(set(fields))


def extract_persistence_constants(persistence_file: Path) -> dict[str, Any]:
    """Extract wire constants, root keys, builtin types, and type tags from _persistence.py."""
    source = persistence_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(persistence_file))

    constants: dict[str, Any] = {}
    wanted_scalars = {
        "SCHEMA_VERSION": "schema_version",
        "OBJECT_REF_PREFIX": "object_ref_prefix",
        "TYPE_TAG": "type_tag",
        "_WIRE_PACKAGE": "wire_package",
        "_PACKAGE": "package",
    }
    wanted_sequences = {
        "REQUIRED_ROOT_KEYS": "required_root_keys",
        "ROOT_MAP_KEYS": "root_map_keys",
        "OPTIONAL_ROOT_MAP_KEYS": "optional_root_map_keys",
    }
    type_tag_name = "TYPE_TAG"
    allowed_builtin_types: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                if target.id in wanted_scalars:
                    constants[wanted_scalars[target.id]] = _eval_literal(node.value)
                elif target.id in wanted_sequences:
                    constants[wanted_sequences[target.id]] = sorted(_eval_literal(node.value))
                elif target.id == "ALLOWED_BUILTIN_TYPES" and isinstance(node.value, ast.Dict):
                    allowed_builtin_types = sorted(
                        str(_eval_literal(k)) for k in node.value.keys if k is not None
                    )
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "ALLOWED_BUILTIN_TYPES"
            and isinstance(node.value, ast.Dict)
        ):
            allowed_builtin_types = sorted(
                str(_eval_literal(k)) for k in node.value.keys if k is not None
            )

    type_tags: set[str] = set()
    external_types: set[str] = set()
    type_tag_literal = constants.get("type_tag", "__sprint_type__")

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=False):
                if k is None:
                    continue
                is_tag_key = (
                    (isinstance(k, ast.Name) and k.id == type_tag_name)
                    or (isinstance(k, ast.Constant) and k.value == type_tag_literal)
                )
                if is_tag_key and isinstance(v, ast.Constant) and isinstance(v.value, str):
                    type_tags.add(v.value)
        elif (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Tuple)
            and len(node.value.elts) == 2
            and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.value.elts)
        ):
            mod = str(node.value.elts[0].value)
            name = str(node.value.elts[1].value)
            if mod and name:
                external_types.add(f"{mod}.{name}")

    required_keys = [
        "schema_version",
        "object_ref_prefix",
        "type_tag",
        "wire_package",
        "package",
        "required_root_keys",
        "root_map_keys",
        "optional_root_map_keys",
    ]
    missing = [k for k in required_keys if k not in constants]
    if missing:
        raise ValueError(
            f"Missing expected wire constants in {persistence_file.name}: {', '.join(missing)}"
        )

    constants["allowed_builtin_types"] = allowed_builtin_types
    constants["type_tags"] = sorted(type_tags)
    constants["external_types"] = sorted(external_types)
    return constants


def _module_name_from_path(py_file: Path, src_dir: Path) -> str:
    rel = py_file.resolve().relative_to(src_dir.resolve()).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _inherits_from(
    class_key: str,
    target_names: set[str],
    bases_by_key: dict[str, list[str]],
    short_to_keys: dict[str, list[str]],
    visited: set[str] | None = None,
) -> bool:
    if visited is None:
        visited = set()
    if class_key in visited:
        return False
    visited.add(class_key)
    for base in bases_by_key.get(class_key, []):
        if base in target_names:
            return True
        for candidate in short_to_keys.get(base, []):
            if _inherits_from(candidate, target_names, bases_by_key, short_to_keys, visited):
                return True
    return False


def _wire_admission(paths: HarnessPaths, package: str) -> dict[str, str]:
    """Read the same literal (module, name, kind) rows used by Codec, without imports."""
    path = paths.engine_pkg_dir / "_wire_types.py"
    if not path.is_file():
        raise ValueError(f"Missing wire admission table: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tables = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "WIRE_TYPES" for t in node.targets)
    ]
    if len(tables) != 1 or not isinstance(tables[0], ast.Tuple) or not tables[0].elts:
        raise ValueError("Expected a single non-empty WIRE_TYPES admission tuple")
    admitted: dict[str, str] = {}
    for row in tables[0].elts:
        if not isinstance(row, ast.Tuple) or len(row.elts) != 3:
            raise ValueError("Invalid wire admission row")
        module, name, kind = _eval_literal(row)
        if (
            not isinstance(module, str)
            or not module.startswith(f"{package}.")
            or not isinstance(name, str)
            or not _ALLOWED_NAME_RE.fullmatch(name)
            or kind not in ("dataclass", "enum")
        ):
            raise ValueError(f"Invalid wire admission for {module}.{name}")
        key = f"{module}.{name}"
        if key in admitted:
            raise ValueError(f"Duplicate wire admission for {key}")
        admitted[key] = kind
    return admitted


def extract_wire_snapshot(paths: HarnessPaths) -> dict[str, Any]:
    """Extract the complete deterministic storage wire schema from source ASTs."""
    constants = extract_persistence_constants(paths.persistence_file)
    package = str(constants["package"])
    wire_package = str(constants["wire_package"])

    class_nodes: dict[str, tuple[str, ast.ClassDef]] = {}
    bases_by_key: dict[str, list[str]] = {}
    short_to_keys: dict[str, list[str]] = {}

    for py_file in sorted(paths.engine_pkg_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        mod_name = _module_name_from_path(py_file, paths.engine_src_dir)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for stmt in tree.body:
            if not isinstance(stmt, ast.ClassDef):
                continue
            if not _ALLOWED_NAME_RE.match(stmt.name):
                continue
            key = f"{mod_name}.{stmt.name}"
            class_nodes[key] = (mod_name, stmt)
            bases = [b for b in (_dotted_name(base) for base in stmt.bases) if b is not None]
            bases_by_key[key] = bases
            short_to_keys.setdefault(stmt.name, []).append(key)

    persistence = _module_name_from_path(paths.persistence_file, paths.engine_src_dir)
    # A standalone schema without a Codec can declare its records directly in
    # the persistence file. An engine codec always requires explicit admission.
    admission = (
        _wire_admission(paths, package)
        if f"{persistence}.Codec" in class_nodes or (paths.engine_pkg_dir / "_wire_types.py").exists()
        else None
    )
    wire_types: dict[str, dict[str, Any]] = {}
    for key, (mod_name, class_node) in sorted(class_nodes.items()):
        if admission is None:
            if mod_name != persistence:
                continue
        elif key not in admission:
            continue
        if _inherits_from(key, _DSPY_MODULE_BASES, bases_by_key, short_to_keys):
            continue

        is_dc = any(_is_dataclass_decorator(dec) for dec in class_node.decorator_list)
        is_enum = _inherits_from(key, _STR_ENUM_BASES, bases_by_key, short_to_keys)
        if not (is_dc or is_enum):
            continue
        if admission is not None:
            expected = admission.pop(key)
            if is_dc != (expected == "dataclass") or is_enum != (expected == "enum"):
                raise ValueError(f"Wire admission kind mismatch for {key}: expected {expected}")

        wire_module = wire_package + mod_name.removeprefix(package)
        wire_id = f"{wire_module}.{class_node.name}"
        if is_enum:
            wire_types[wire_id] = {
                "kind": "enum",
                "module": mod_name,
                "name": class_node.name,
                "values": _enum_member_values(class_node),
            }
        else:
            wire_types[wire_id] = {
                "kind": "dataclass",
                "module": mod_name,
                "name": class_node.name,
                "fields": _dataclass_fields(class_node),
            }

    if admission:
        raise ValueError(f"Missing or invalid wire admission definitions: {', '.join(sorted(admission))}")

    return {
        "allowed_builtin_types": constants["allowed_builtin_types"],
        "external_types": constants["external_types"],
        "object_ref_prefix": constants["object_ref_prefix"],
        "optional_root_map_keys": constants["optional_root_map_keys"],
        "package": package,
        "required_root_keys": constants["required_root_keys"],
        "root_map_keys": constants["root_map_keys"],
        "schema_version": constants["schema_version"],
        "type_tag": constants["type_tag"],
        "type_tags": constants["type_tags"],
        "wire_package": wire_package,
        "wire_types": wire_types,
    }


def diff_wire_baseline(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Compare current wire schema against committed baseline; report breaking changes."""
    errors: list[str] = []
    ver = baseline.get("schema_version", "?")
    label = f"v{ver} wire"

    for scalar_key in (
        "schema_version",
        "object_ref_prefix",
        "type_tag",
        "wire_package",
        "package",
    ):
        old_val = baseline.get(scalar_key)
        new_val = current.get(scalar_key)
        if old_val != new_val:
            errors.append(
                f"Breaking {label} constant change: {scalar_key} changed from {old_val!r} to {new_val!r}"
            )

    for list_key in (
        "required_root_keys",
        "root_map_keys",
        "optional_root_map_keys",
        "allowed_builtin_types",
        "type_tags",
        "external_types",
    ):
        old_items = set(baseline.get(list_key, []))
        new_items = set(current.get(list_key, []))
        removed = sorted(old_items - new_items)
        if removed:
            errors.append(
                f"Breaking {label} removal in {list_key}: {', '.join(removed)}"
            )

    old_types: dict[str, dict[str, Any]] = baseline.get("wire_types", {})
    new_types: dict[str, dict[str, Any]] = current.get("wire_types", {})
    for wire_id in sorted(old_types):
        if wire_id not in new_types:
            errors.append(f"Breaking {label} type removed or renamed: {wire_id}")
            continue
        old_entry = old_types[wire_id]
        new_entry = new_types[wire_id]
        for attr in ("kind", "module", "name"):
            if old_entry.get(attr) != new_entry.get(attr):
                errors.append(
                    f"Breaking {label} type metadata change for {wire_id}: "
                    f"{attr} changed from {old_entry.get(attr)!r} to {new_entry.get(attr)!r}"
                )
        if old_entry.get("kind") == "dataclass" and new_entry.get("kind") == "dataclass":
            removed_fields = sorted(set(old_entry.get("fields", [])) - set(new_entry.get("fields", [])))
            if removed_fields:
                errors.append(
                    f"Breaking {label} dataclass field(s) removed from {wire_id}: {', '.join(removed_fields)}"
                )
        if old_entry.get("kind") == "enum" and new_entry.get("kind") == "enum":
            removed_values = sorted(set(old_entry.get("values", [])) - set(new_entry.get("values", [])))
            if removed_values:
                errors.append(
                    f"Breaking {label} enum value(s) removed from {wire_id}: {', '.join(removed_values)}"
                )

    return errors
