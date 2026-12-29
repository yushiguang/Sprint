"""Registry loader, JSON Schema validator, module coverage and pytest nodeid verifier."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator, FormatChecker, SchemaError

from harness.paths import HarnessPaths, list_engine_source_files, rel_posix

REGISTRY_NAMES = ("modules", "invariants", "capabilities")
_PARAM_SUFFIX_RE = re.compile(r"\[.*\]$")


def load_yaml_file(path: Path) -> Any:
    """Load a YAML file safely."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_registry(paths: HarnessPaths) -> dict[str, Any]:
    """Load all authoritative registry YAML documents."""
    data: dict[str, Any] = {}
    for name in REGISTRY_NAMES:
        yaml_path = paths.registry_dir / f"{name}.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Missing registry file: {yaml_path}")
        data[name] = load_yaml_file(yaml_path)
    return data


def validate_registry_schemas(paths: HarnessPaths, registry: dict[str, Any]) -> list[str]:
    """Validate every registry YAML file against its Draft 2020-12 JSON Schema."""
    errors: list[str] = []
    for name in REGISTRY_NAMES:
        schema_path = paths.schemas_dir / f"{name}.schema.json"
        if not schema_path.is_file():
            errors.append(f"Missing schema file: {rel_posix(schema_path, paths.repo_root)}")
            continue
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            errors.append(f"Invalid JSON in schema {schema_path.name}: {exc}")
            continue
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            errors.append(f"Invalid Draft 2020-12 schema {schema_path.name}: {exc}")
            continue

        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        doc = registry.get(name)
        for err in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path)):
            loc = ".".join(str(p) for p in err.absolute_path) or "<root>"
            errors.append(f"{name}.yaml:{loc}: {err.message}")
    return errors


def _extract_modules_list(modules_doc: Any) -> list[dict[str, Any]]:
    if isinstance(modules_doc, dict):
        items = modules_doc.get("modules", [])
        if isinstance(items, list):
            return [m for m in items if isinstance(m, dict)]
    if isinstance(modules_doc, list):
        return [m for m in modules_doc if isinstance(m, dict)]
    return []


def _extract_invariants_list(invariants_doc: Any) -> list[dict[str, Any]]:
    if isinstance(invariants_doc, dict):
        items = invariants_doc.get("invariants", [])
        if isinstance(items, list):
            return [i for i in items if isinstance(i, dict)]
    if isinstance(invariants_doc, list):
        return [i for i in invariants_doc if isinstance(i, dict)]
    return []


def _extract_capabilities_list(capabilities_doc: Any) -> list[dict[str, Any]]:
    if isinstance(capabilities_doc, dict):
        items = capabilities_doc.get("capabilities", [])
        if isinstance(items, list):
            return [c for c in items if isinstance(c, dict)]
    if isinstance(capabilities_doc, list):
        return [c for c in capabilities_doc if isinstance(c, dict)]
    return []


def validate_module_coverage(paths: HarnessPaths, registry: dict[str, Any]) -> list[str]:
    """Verify 100% unique coverage of all sprint.engine .py files and valid cross-refs."""
    errors: list[str] = []
    modules = _extract_modules_list(registry.get("modules"))
    actual_files = set(list_engine_source_files(paths))

    file_owners: dict[str, list[str]] = {}
    module_ids: set[str] = set()
    for mod in modules:
        mod_id = str(mod.get("id", ""))
        if not mod_id:
            errors.append("Module entry missing id")
            continue
        if mod_id in module_ids:
            errors.append(f"Duplicate module id in modules.yaml: {mod_id}")
        module_ids.add(mod_id)

        for raw_path in mod.get("paths", []):
            norm_path = Path(str(raw_path)).as_posix()
            full_path = paths.repo_root / norm_path
            if not full_path.exists():
                errors.append(f"modules.yaml ({mod_id}): declared path does not exist: {norm_path}")
                continue
            if full_path.is_dir():
                for child in sorted(full_path.rglob("*.py")):
                    if "__pycache__" in child.parts:
                        continue
                    rel = rel_posix(child, paths.repo_root)
                    file_owners.setdefault(rel, []).append(mod_id)
            else:
                file_owners.setdefault(norm_path, []).append(mod_id)

        for test_path in mod.get("primary_tests", []):
            norm_test = Path(str(test_path)).as_posix()
            candidate = paths.repo_root / norm_test
            if not candidate.exists():
                # Also tolerate engine-relative test path just in case
                alt = paths.engine_dir / norm_test
                if not alt.exists():
                    errors.append(
                        f"modules.yaml ({mod_id}): primary_test path does not exist: {norm_test}"
                    )

    for mod in modules:
        mod_id = str(mod.get("id", ""))
        for dep in mod.get("allowed_dependencies", []):
            if dep not in module_ids:
                errors.append(f"modules.yaml ({mod_id}): unknown allowed_dependency: {dep}")

    for file_path in sorted(actual_files):
        owners = file_owners.get(file_path, [])
        if not owners:
            errors.append(f"Uncovered engine source file (not in modules.yaml): {file_path}")
        elif len(owners) > 1:
            errors.append(
                f"Engine source file claimed by multiple modules ({', '.join(owners)}): {file_path}"
            )

    extra_files = sorted(set(file_owners) - actual_files)
    for extra in extra_files:
        errors.append(
            f"modules.yaml covers file outside sprint/engine package ({', '.join(file_owners[extra])}): {extra}"
        )

    for inv in _extract_invariants_list(registry.get("invariants")):
        inv_id = str(inv.get("id", "<unknown>"))
        for dep in inv.get("affected_modules", []):
            if dep not in module_ids:
                errors.append(f"invariants.yaml ({inv_id}): unknown affected_module: {dep}")

    for cap in _extract_capabilities_list(registry.get("capabilities")):
        cap_id = str(cap.get("id", cap.get("name", "<unknown>")))
        for dep in cap.get("module_ids", []):
            if dep not in module_ids:
                errors.append(f"capabilities.yaml ({cap_id}): unknown module_id: {dep}")

    return errors


def build_ast_test_index(paths: HarnessPaths) -> dict[str, set[str]]:
    """Index pytest test functions and class methods under packages/engine/tests/ via AST."""
    index: dict[str, set[str]] = {}
    if not paths.engine_tests_dir.is_dir():
        return index
    for py_file in sorted(paths.engine_tests_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        targets: set[str] = set()
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test"):
                targets.add(stmt.name)
            elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
                for member in stmt.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test"):
                        targets.add(f"{stmt.name}::{member.name}")
        rel_engine = py_file.resolve().relative_to(paths.engine_dir.resolve()).as_posix()
        rel_repo = rel_posix(py_file, paths.repo_root)
        index[rel_engine] = targets
        index[rel_repo] = targets
    return index


def is_pytest_nodeid(entry: str) -> bool:
    """Return True if a verification_tests entry looks like a pytest path or nodeid."""
    if "::" in entry:
        return True
    norm = entry.split("[", 1)[0]
    return norm.endswith(".py") and norm.startswith(("tests/", "packages/engine/tests/"))


def validate_verification_tests(paths: HarnessPaths, registry: dict[str, Any]) -> list[str]:
    """Verify every pytest nodeid in invariants.yaml (and capabilities.yaml) exists."""
    errors: list[str] = []
    test_index = build_ast_test_index(paths)

    def _check_entries(owner_label: str, entries: list[str]) -> None:
        for raw in entries:
            entry = str(raw).strip()
            if not is_pytest_nodeid(entry):
                continue
            if "::" not in entry:
                if entry not in test_index:
                    errors.append(f"{owner_label}: pytest file not found: {entry}")
                continue
            file_part, selector_part = entry.split("::", 1)
            base_selector = _PARAM_SUFFIX_RE.sub("", selector_part)
            targets = test_index.get(file_part)
            if targets is None:
                errors.append(f"{owner_label}: pytest nodeid file not found: {entry}")
                continue
            if base_selector not in targets:
                errors.append(f"{owner_label}: pytest nodeid target not found: {entry}")

    for inv in _extract_invariants_list(registry.get("invariants")):
        inv_id = str(inv.get("id", "<unknown>"))
        _check_entries(f"invariants.yaml ({inv_id})", inv.get("verification_tests", []))

    for cap in _extract_capabilities_list(registry.get("capabilities")):
        cap_id = str(cap.get("id", cap.get("name", "<unknown>")))
        _check_entries(f"capabilities.yaml ({cap_id})", cap.get("verification_tests", []))

    return errors
