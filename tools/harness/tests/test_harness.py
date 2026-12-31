"""Unit tests for Sprint's deterministic architecture harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_TOOLS_DIR = str(Path(__file__).resolve().parents[2])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from harness import checks
from harness.cli import main as cli_main
from harness.cli import run_check, run_generate, run_validate
from harness.paths import HarnessPaths, serialize_json
from harness.registry import (
    load_registry,
    validate_module_coverage,
    validate_registry_schemas,
    validate_verification_tests,
)
from harness.wire_guard import diff_wire_baseline, extract_wire_snapshot


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _make_synthetic_repo(tmp_path: Path) -> HarnessPaths:
    """Create a minimal self-contained Sprint-like repo for isolated harness tests."""
    paths = HarnessPaths(repo_root=tmp_path)

    # Engine source package
    (paths.engine_pkg_dir).mkdir(parents=True)
    (paths.engine_pkg_dir / "__init__.py").write_text(
        '"""Tiny package."""\n\n'
        "from ._persistence import Record\n\n"
        '__all__ = ["Record"]\n',
        encoding="utf-8",
    )
    (paths.engine_pkg_dir / "_persistence.py").write_text(
        "from dataclasses import dataclass\n"
        "from enum import StrEnum\n\n"
        "SCHEMA_VERSION = 2\n"
        'OBJECT_REF_PREFIX = "obj:v2:"\n'
        'TYPE_TAG = "__sprint_type__"\n'
        '_WIRE_PACKAGE = "sprint.engine"\n'
        '_PACKAGE = "sprint.engine"\n'
        'REQUIRED_ROOT_KEYS = ("definition", "runs")\n'
        'ROOT_MAP_KEYS = ("runs",)\n'
        'OPTIONAL_ROOT_MAP_KEYS = ("records",)\n'
        'ALLOWED_BUILTIN_TYPES = {"str": str, "int": int}\n\n'
        "class Status(StrEnum):\n"
        '    OK = "ok"\n'
        '    FAIL = "fail"\n\n'
        "@dataclass(frozen=True)\n"
        "class Record:\n"
        "    record_id: str\n"
        "    status: Status\n\n"
        "def encode(x):\n"
        '    return {TYPE_TAG: "dataclass", "value": x}\n'
        "def ext():\n"
        '    return ("dspy.lm15", "Usage")\n',
        encoding="utf-8",
    )

    # Engine tests
    test_file = paths.engine_tests_dir / "unit" / "test_record.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "def test_record_roundtrip():\n"
        "    assert True\n\n"
        "class TestWire:\n"
        "    def test_status_enum(self):\n"
        "        assert True\n",
        encoding="utf-8",
    )

    # Strict Draft 2020-12 schemas
    _write_json(
        paths.schemas_dir / "modules.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["schema_version", "modules"],
            "properties": {
                "schema_version": {"const": 1},
                "modules": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "id",
                            "name",
                            "layer",
                            "likec4_id",
                            "paths",
                            "public_modules",
                            "allowed_dependencies",
                            "primary_tests",
                        ],
                        "properties": {
                            "id": {"type": "string"},
                            "name": {"type": "string"},
                            "layer": {"type": "string"},
                            "likec4_id": {"type": "string"},
                            "paths": {"type": "array", "items": {"type": "string"}},
                            "public_modules": {"type": "array", "items": {"type": "string"}},
                            "allowed_dependencies": {"type": "array", "items": {"type": "string"}},
                            "primary_tests": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
    )
    _write_json(
        paths.schemas_dir / "invariants.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["schema_version", "invariants"],
            "properties": {
                "schema_version": {"const": 1},
                "invariants": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "id",
                            "title",
                            "severity",
                            "statement",
                            "affected_modules",
                            "enforcement_type",
                            "verification_tests",
                        ],
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string"},
                            "severity": {"enum": ["critical", "high"]},
                            "statement": {"type": "string"},
                            "affected_modules": {"type": "array", "items": {"type": "string"}},
                            "enforcement_type": {"enum": ["pytest", "static", "both"]},
                            "verification_tests": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
    )
    _write_json(
        paths.schemas_dir / "capabilities.schema.json",
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["schema_version", "capabilities"],
            "properties": {
                "schema_version": {"const": 1},
                "capabilities": {"type": "array"},
            },
        },
    )

    # Valid registry YAML files
    _write_yaml(
        paths.registry_dir / "modules.yaml",
        {
            "schema_version": 1,
            "modules": [
                {
                    "id": "core",
                    "name": "Core",
                    "layer": "foundation",
                    "likec4_id": "sprint_engine.core",
                    "paths": [
                        "packages/engine/src/sprint/engine/__init__.py",
                        "packages/engine/src/sprint/engine/_persistence.py",
                    ],
                    "public_modules": ["sprint.engine"],
                    "allowed_dependencies": [],
                    "primary_tests": ["packages/engine/tests/unit/test_record.py"],
                }
            ],
        },
    )
    _write_yaml(
        paths.registry_dir / "invariants.yaml",
        {
            "schema_version": 1,
            "invariants": [
                {
                    "id": "INV-001",
                    "title": "Wire stability",
                    "severity": "critical",
                    "statement": "Schema v2 wire IDs must remain immutable.",
                    "affected_modules": ["core"],
                    "enforcement_type": "both",
                    "verification_tests": [
                        "tests/unit/test_record.py::test_record_roundtrip",
                        "tests/unit/test_record.py::TestWire::test_status_enum[ok]",
                        "harness:wire-types-v1",
                    ],
                }
            ],
        },
    )
    _write_yaml(
        paths.registry_dir / "capabilities.yaml",
        {
            "schema_version": 1,
            "capabilities": [
                {
                    "id": "CAP-001",
                    "name": "Record persistence",
                    "status": "shipped",
                    "module_ids": ["core"],
                    "verification_tests": ["tests/unit/test_record.py::test_record_roundtrip"],
                }
            ],
        },
    )
    _write_json(paths.likec4_config_path, {"name": "synthetic", "title": "Synthetic"})
    paths.likec4_model_dir.mkdir(parents=True, exist_ok=True)
    (paths.likec4_model_dir / "domains.c4").write_text(
        "specification {\n"
        "  element system\n"
        "  element domain\n"
        "}\n"
        "model {\n"
        "  sprint_engine = system 'Engine' {\n"
        "    core = domain 'Core'\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    return paths


def test_schema_validation_passes_and_rejects_invalid_doc(tmp_path: Path) -> None:
    paths = _make_synthetic_repo(tmp_path)
    registry = load_registry(paths)
    assert validate_registry_schemas(paths, registry) == []

    # Inject unexpected property and invalid severity
    _write_yaml(
        paths.registry_dir / "invariants.yaml",
        {
            "schema_version": 1,
            "invariants": [
                {
                    "id": "INV-001",
                    "title": "Wire stability",
                    "severity": "low",
                    "statement": "bad",
                    "affected_modules": ["core"],
                    "enforcement_type": "pytest",
                    "verification_tests": [],
                    "bogus": True,
                }
            ],
        },
    )
    bad_registry = load_registry(paths)
    errors = validate_registry_schemas(paths, bad_registry)
    assert any("invariants.yaml" in e and "low" in e for e in errors)
    assert any("bogus" in e for e in errors)


def test_module_coverage_detects_uncovered_duplicate_and_missing_paths(tmp_path: Path) -> None:
    paths = _make_synthetic_repo(tmp_path)
    registry = load_registry(paths)
    assert validate_module_coverage(paths, registry) == []

    # Add an uncovered source file
    (paths.engine_pkg_dir / "orphan.py").write_text("X = 1\n", encoding="utf-8")
    errors = validate_module_coverage(paths, registry)
    assert any("orphan.py" in e and "Uncovered" in e for e in errors)

    # Duplicate claim + missing path + unknown dependency
    registry["modules"]["modules"].append(
        {
            "id": "dup",
            "name": "Dup",
            "layer": "domain",
            "likec4_id": "sprint_engine.dup",
            "paths": [
                "packages/engine/src/sprint/engine/orphan.py",
                "packages/engine/src/sprint/engine/_persistence.py",
                "packages/engine/src/sprint/engine/missing.py",
            ],
            "public_modules": [],
            "allowed_dependencies": ["nonexistent"],
            "primary_tests": ["packages/engine/tests/unit/does_not_exist.py"],
        }
    )
    errors = validate_module_coverage(paths, registry)
    assert any("multiple modules" in e and "_persistence.py" in e for e in errors)
    assert any("does not exist" in e and "missing.py" in e for e in errors)
    assert any("unknown allowed_dependency: nonexistent" in e for e in errors)
    assert any("primary_test path does not exist" in e for e in errors)


def test_verification_tests_checks_real_pytest_nodeids(tmp_path: Path) -> None:
    paths = _make_synthetic_repo(tmp_path)
    registry = load_registry(paths)
    assert validate_verification_tests(paths, registry) == []

    registry["invariants"]["invariants"][0]["verification_tests"].append(
        "tests/unit/test_record.py::test_ghost_case"
    )
    errors = validate_verification_tests(paths, registry)
    assert errors == [
        (
            "invariants.yaml (INV-001): pytest nodeid target not found: "
            "tests/unit/test_record.py::test_ghost_case"
        )
    ]


def test_wire_id_guard_blocks_removals_renames_and_allows_additions(tmp_path: Path) -> None:
    paths = _make_synthetic_repo(tmp_path)
    baseline = extract_wire_snapshot(paths)
    assert set(baseline["wire_types"]) == {
        "sprint.engine._persistence.Record",
        "sprint.engine._persistence.Status",
    }

    # Additive new dataclass is permitted by diff_wire_baseline
    (paths.engine_pkg_dir / "extra.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Extra:\n"
        "    x: int\n",
        encoding="utf-8",
    )
    additive = extract_wire_snapshot(paths)
    assert diff_wire_baseline(baseline, additive) == []

    # Rename field & remove enum value & change wire_package -> blocked
    (paths.engine_pkg_dir / "_persistence.py").write_text(
        (paths.engine_pkg_dir / "_persistence.py")
        .read_text(encoding="utf-8")
        .replace("record_id: str", "id: str")
        .replace('    FAIL = "fail"\n', "")
        .replace('_WIRE_PACKAGE = "sprint.engine"', '_WIRE_PACKAGE = "legacy_engine"'),
        encoding="utf-8",
    )
    broken = extract_wire_snapshot(paths)
    errors = diff_wire_baseline(baseline, broken)
    assert any("wire_package" in e for e in errors)
    assert any("removed or renamed" in e for e in errors)

    # Revert wire package to isolate field/enum checks
    (paths.engine_pkg_dir / "_persistence.py").write_text(
        (paths.engine_pkg_dir / "_persistence.py")
        .read_text(encoding="utf-8")
        .replace('_WIRE_PACKAGE = "legacy_engine"', '_WIRE_PACKAGE = "sprint.engine"'),
        encoding="utf-8",
    )
    broken_members = extract_wire_snapshot(paths)
    member_errors = diff_wire_baseline(baseline, broken_members)
    assert any("dataclass field(s) removed" in e and "record_id" in e for e in member_errors)
    assert any("enum value(s) removed" in e and "fail" in e for e in member_errors)


def test_generate_and_check_detect_drift_and_guard_wire_baseline(tmp_path: Path) -> None:
    paths = _make_synthetic_repo(tmp_path)
    assert run_generate(paths) == []
    assert run_check(paths, skip_import_linter=True) == []
    assert run_validate(paths, skip_import_linter=True) == []

    # Mutate generated file -> check must report staleness with diff/hint
    orig = paths.agent_index_path.read_text(encoding="utf-8")
    paths.agent_index_path.write_text(orig.replace('"Core"', '"Drifted"'), encoding="utf-8")
    stale_errors = run_check(paths, skip_import_linter=True)
    assert any("Stale generated file" in e and "agent-index.json" in e for e in stale_errors)
    assert any("harness/cli.py generate" in e for e in stale_errors)

    # Restore via generate
    assert run_generate(paths) == []
    assert run_check(paths, skip_import_linter=True) == []

    # Remove an existing wire type -> both check and generate (without flag) must refuse
    (paths.engine_pkg_dir / "_persistence.py").write_text(
        (paths.engine_pkg_dir / "_persistence.py")
        .read_text(encoding="utf-8")
        .replace("    FAIL = \"fail\"\n", ""),
        encoding="utf-8",
    )
    gen_errors = run_generate(paths)
    assert any("enum value(s) removed" in e for e in gen_errors)
    check_errors = run_check(paths, skip_import_linter=True)
    assert any("enum value(s) removed" in e for e in check_errors)

    # Explicit opt-in flag allows intentional baseline rewrite
    assert run_generate(paths, allow_breaking_wire_change=True) == []
    assert run_check(paths, skip_import_linter=True) == []


def test_cli_exit_codes_on_synthetic_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make_synthetic_repo(tmp_path)
    assert cli_main(["--repo-root", str(tmp_path), "generate"]) == 0
    assert cli_main(["--repo-root", str(tmp_path), "check", "--skip-import-linter"]) == 0
    out = capsys.readouterr().out
    assert "harness check: OK" in out


def test_real_repo_generated_files_are_deterministic_and_clean() -> None:
    import re

    paths = HarnessPaths()
    for target in (paths.api_snapshot_path, paths.agent_index_path, paths.wire_baseline_path):
        assert target.is_file(), f"Missing generated file: {target}"
        text = target.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/tmp/" not in text
        assert not re.search(r"\\u[0-9a-fA-F]{4}", text), f"Found unicode escape in {target.name}"
        parsed = json.loads(text)
        assert serialize_json(parsed) == text


# Griffe 2.5.0 oneline diagnostics for ADR-0003..0006, with deliberately shifted lines.
_MIGRATION = "".join(
    f"packages/engine/src/sprint/engine/{line}\n"
    for line in (
        "__init__.py:0: OptimizationEngine: Public object was removed",
        "__init__.py:0: TaskView: Public object was removed",
        "gateway.py:0: BoundGatewayEngine: Public object was removed",
        "gateway.py:0: GatewayEngine: Public object was removed",
        "tasks.py:0: TaskView: Public object was removed",
        "assets.py:0: ProgramDefinition: Public object was removed",
        "assets.py:0: ProgramContract: Public object was removed",
        "assets.py:0: ProgramAsset: Public object was removed",
        "assets.py:0: export_program: Public object was removed",
        "assets.py:0: export_candidate: Public object was removed",
        "assets.py:0: restore_program: Public object was removed",
        "assets.py:0: asset_to_dict: Public object was removed",
        "assets.py:0: serialize_asset: Public object was removed",
        "assets.py:0: asset_from_dict: Public object was removed",
        "assets.py:0: deserialize_asset: Public object was removed",
        "assets.py:0: verify_program: Public object was removed",
        "workflows/evaluation.py:87: evaluate_program(profile): Parameter was removed",
        "workflows/evaluation.py:0: replay_predictions: Public object was removed",
        "workflows/optimization.py:101: optimize(baseline_program_id): Parameter was removed",
        "workflows/optimization.py:101: optimize(profile): Parameter was removed",
        "workflows/optimization.py:101: optimize(program_id): Parameter was added as required",
    )
)


def _check_griffe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    old: str | None = "0.1.0",
    new: str = "0.2.0",
    new_name: str = "sprint-engine",
    stderr: str = _MIGRATION,
    stdout: str = "",
    status: int = 1,
) -> tuple[bool, str]:
    project = '[project]\nname = "{}"\nversion = "{}"\n'
    path = HarnessPaths(repo_root=tmp_path).pyproject_path
    path.parent.mkdir(parents=True)
    path.write_text(project.format(new_name, new), encoding="utf-8")
    sha = "a" * 40
    compared = []

    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert Path(kwargs["cwd"]) == tmp_path
        if args[:2] == ["git", "rev-parse"]:
            assert args[-1] == "requested-ref^{commit}"
            return subprocess.CompletedProcess(args, 0, sha + "\n", "")
        if args[:2] == ["git", "show"]:
            assert args[-1] == f"{sha}:packages/engine/pyproject.toml"
            if old is None:
                return subprocess.CompletedProcess(args, 128, "", "missing pyproject")
            return subprocess.CompletedProcess(args, 0, project.format("sprint-engine", old), "")
        assert args[:2] == ["griffe", "check"]
        compared.append(args[args.index("-a") + 1])
        return subprocess.CompletedProcess(args, status, stdout, stderr)

    monkeypatch.setattr(checks, "_resolve_tool", lambda name: name)
    monkeypatch.setattr(subprocess, "run", run)
    result = checks.run_griffe_check(tmp_path, "requested-ref")
    assert compared == [sha]
    return result


def test_griffe_accepts_exact_migration_in_any_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    findings = "\n".join(reversed(_MIGRATION.splitlines()))
    ok, output = _check_griffe(tmp_path, monkeypatch, stderr=findings)
    assert ok, output


@pytest.mark.parametrize(
    "findings",
    [
        pytest.param(
            _MIGRATION + _MIGRATION.splitlines()[0].replace("OptimizationEngine", "Foo"),
            id="extra",
        ),
        pytest.param(_MIGRATION + _MIGRATION.splitlines()[0] + "\n", id="duplicate"),
        pytest.param(_MIGRATION.partition("\n")[2], id="missing"),
        pytest.param(_MIGRATION.replace("ProgramAsset", "AnotherAsset"), id="symbol"),
        pytest.param(_MIGRATION.replace("tasks.py", "__init__.py"), id="file"),
        pytest.param(
            _MIGRATION.replace("workflows/evaluation.py", "other/evaluation.py"), id="path"
        ),
        pytest.param(_MIGRATION.replace("optimize(profile)", "optimize(model)"), id="parameter"),
        pytest.param(_MIGRATION.replace("replay_predictions", "evaluate_program"), id="callable"),
        pytest.param(
            _MIGRATION.replace("Parameter was removed", "Public object was removed"), id="kind"
        ),
        pytest.param(
            _MIGRATION.replace("Parameter was added as required", "Parameter was removed"),
            id="added-required-kind",
        ),
        pytest.param(_MIGRATION + "ERROR: unable to load module\n", id="error"),
    ],
)
def test_griffe_rejects_inventory_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, findings: str
) -> None:
    ok, output = _check_griffe(tmp_path, monkeypatch, stderr=findings)
    assert not ok
    assert findings.strip() in output


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"old": "0.2.0"}, id="same-version"),
        pytest.param({"old": "0.1.1"}, id="other-base"),
        pytest.param({"new": "0.2.1"}, id="other-target"),
        pytest.param({"new": 'invalid"toml'}, id="bad-toml"),
        pytest.param({"old": None}, id="missing-project"),
        pytest.param({"new_name": "other-project"}, id="renamed"),
        pytest.param({"old": "", "stderr": "", "status": 0}, id="empty-version"),
        pytest.param({"status": 2}, id="tool-error"),
        pytest.param({"status": -9}, id="killed"),
        pytest.param({"status": 0}, id="false-success"),
        pytest.param({"stdout": "unexpected diagnostic"}, id="unexpected-stdout"),
        pytest.param({"stderr": "", "status": 0}, id="empty-migration"),
        pytest.param({"old": "0.2.0", "stderr": "unexpected", "status": 0}, id="unknown-output"),
    ],
)
def test_griffe_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    ok, output = _check_griffe(tmp_path, monkeypatch, **kwargs)
    assert not ok
    assert output


def test_griffe_preserves_clean_same_version_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _check_griffe(tmp_path, monkeypatch, old="0.2.0", stderr="", status=0) == (True, "")


def test_griffe_missing_tool_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise FileNotFoundError(name)

    monkeypatch.setattr(checks, "_resolve_tool", missing)
    ok, output = checks.run_griffe_check(tmp_path, "requested-ref")
    assert not ok
    assert "griffe" in output


def test_griffe_missing_ref_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert args[:2] == ["git", "rev-parse"]
        return subprocess.CompletedProcess(args, 128, "", "bad revision")

    monkeypatch.setattr(checks, "_resolve_tool", lambda name: name)
    monkeypatch.setattr(subprocess, "run", run)
    ok, output = checks.run_griffe_check(tmp_path, "requested-ref")
    assert not ok
    assert "bad revision" in output
