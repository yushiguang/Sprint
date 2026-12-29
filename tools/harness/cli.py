"""Command-line entrypoint for the Sprint deterministic architecture harness.

Recommended invocation from repo root:
    uv run --directory packages/engine python ../../tools/harness/cli.py <subcommand>
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any

# Ensure ``harness.*`` imports work regardless of cwd.
_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from harness.agent_index import build_agent_index
from harness.api_snapshot import extract_api_snapshot
from harness.checks import run_griffe_check, run_import_linter
from harness.likec4_guard import validate_likec4_alignment
from harness.paths import HarnessPaths, serialize_json
from harness.registry import (
    _extract_modules_list,
    load_registry,
    validate_module_coverage,
    validate_registry_schemas,
    validate_verification_tests,
)
from harness.wire_guard import diff_wire_baseline, extract_wire_snapshot


def _public_modules_from_registry(registry: dict[str, Any]) -> list[str]:
    result: set[str] = set()
    for mod in _extract_modules_list(registry.get("modules")):
        for pm in mod.get("public_modules", []):
            result.add(str(pm))
    return sorted(result)


def _compute_generated_artifacts(paths: HarnessPaths, registry: dict[str, Any]) -> dict[Path, str]:
    public_modules = _public_modules_from_registry(registry)
    api_snapshot = extract_api_snapshot(paths, public_modules=public_modules or None)
    agent_index = build_agent_index(paths, registry, api_snapshot)
    wire_snapshot = extract_wire_snapshot(paths)
    return {
        paths.api_snapshot_path: serialize_json(api_snapshot),
        paths.agent_index_path: serialize_json(agent_index),
        paths.wire_baseline_path: serialize_json(wire_snapshot),
    }


def _check_wire_baseline(paths: HarnessPaths) -> list[str]:
    if not paths.wire_baseline_path.is_file():
        rel = paths.wire_baseline_path.relative_to(paths.repo_root).as_posix()
        return [
            f"Missing v1 wire baseline file: {rel} (run harness generate to initialize it)"
        ]
    baseline = json.loads(paths.wire_baseline_path.read_text(encoding="utf-8"))
    current = extract_wire_snapshot(paths)
    return diff_wire_baseline(baseline, current)


def run_validate(paths: HarnessPaths, *, skip_import_linter: bool = False) -> list[str]:
    """Run all authoritative registry, coverage, test-nodeid, wire-ID, and import checks."""
    errors: list[str] = []
    registry = load_registry(paths)

    errors.extend(validate_registry_schemas(paths, registry))
    errors.extend(validate_module_coverage(paths, registry))
    errors.extend(validate_verification_tests(paths, registry))
    errors.extend(_check_wire_baseline(paths))
    errors.extend(validate_likec4_alignment(paths, registry))

    if not skip_import_linter:
        ok, output = run_import_linter(paths.engine_dir)
        if not ok:
            errors.append(f"import-linter failed:\n{output}")

    return errors


def _format_diff(rel_path: str, expected: str, actual: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            actual.splitlines(keepends=True),
            expected.splitlines(keepends=True),
            fromfile=f"{rel_path} (on disk)",
            tofile=f"{rel_path} (generated)",
            n=2,
        )
    )
    if len(diff_lines) > 80:
        diff_lines = diff_lines[:80] + [f"... ({len(diff_lines) - 80} more diff lines)\n"]
    return "".join(diff_lines)


def run_generate(
    paths: HarnessPaths,
    *,
    allow_breaking_wire_change: bool = False,
) -> list[str]:
    """Generate deterministic projections under architecture/generated/."""
    registry = load_registry(paths)
    schema_errors = validate_registry_schemas(paths, registry)
    if schema_errors:
        return schema_errors

    artifacts = _compute_generated_artifacts(paths, registry)

    if paths.wire_baseline_path.is_file() and not allow_breaking_wire_change:
        baseline = json.loads(paths.wire_baseline_path.read_text(encoding="utf-8"))
        fresh_wire = json.loads(artifacts[paths.wire_baseline_path])
        wire_errors = diff_wire_baseline(baseline, fresh_wire)
        if wire_errors:
            hint = (
                "Refusing to overwrite wire-types-v1.json with breaking changes "
                "(re-run with --allow-breaking-wire-change only for an approved major version bump)."
            )
            return [*wire_errors, hint]

    paths.generated_dir.mkdir(parents=True, exist_ok=True)
    for target_path, content in artifacts.items():
        target_path.write_text(content, encoding="utf-8")
    return []


def run_check(
    paths: HarnessPaths,
    *,
    base_ref: str | None = None,
    skip_import_linter: bool = False,
) -> list[str]:
    """Run validate, verify generated views are fresh, and optionally run griffe check."""
    errors = run_validate(paths, skip_import_linter=skip_import_linter)
    registry = load_registry(paths)
    artifacts = _compute_generated_artifacts(paths, registry)

    for target_path, expected in artifacts.items():
        rel_path = target_path.resolve().relative_to(paths.repo_root.resolve()).as_posix()
        if not target_path.is_file():
            errors.append(
                f"Missing generated file: {rel_path}. "
                "Run: uv run --directory packages/engine python ../../tools/harness/cli.py generate"
            )
            continue
        actual = target_path.read_text(encoding="utf-8")
        if actual != expected:
            diff_text = _format_diff(rel_path, expected, actual)
            errors.append(
                f"Stale generated file: {rel_path}\n{diff_text}"
                "Run: uv run --directory packages/engine python ../../tools/harness/cli.py generate"
            )

    if base_ref:
        ok, output = run_griffe_check(paths.repo_root, base_ref)
        if not ok:
            errors.append(f"griffe check against {base_ref!r} failed:\n{output}")

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Sprint deterministic architecture registry and projection harness.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional override for the repository root path.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_p = subparsers.add_parser(
        "validate",
        help="Validate registry schemas, 100% file coverage, pytest nodeids, wire IDs, and import-linter.",
    )
    validate_p.add_argument(
        "--skip-import-linter",
        action="store_true",
        help="Skip running lint-imports (intended for isolated tests).",
    )

    gen_p = subparsers.add_parser(
        "generate",
        help="Generate deterministic api-snapshot.json, agent-index.json, and wire-types-v1.json.",
    )
    gen_p.add_argument(
        "--allow-breaking-wire-change",
        action="store_true",
        help="Allow overwriting wire-types-v1.json even if an existing v1 wire ID was removed or renamed.",
    )

    check_p = subparsers.add_parser(
        "check",
        help="Run validate and verify architecture/generated/ matches fresh generation.",
    )
    check_p.add_argument(
        "--base-ref",
        default=None,
        help="Optional Git ref to compare public API against via `griffe check`.",
    )
    check_p.add_argument(
        "--skip-import-linter",
        action="store_true",
        help="Skip running lint-imports (intended for isolated tests).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = HarnessPaths(repo_root=args.repo_root.resolve()) if args.repo_root else HarnessPaths()

    if args.command == "validate":
        errors = run_validate(paths, skip_import_linter=args.skip_import_linter)
        ok_msg = "harness validate: OK (schemas, 100% coverage, nodeids, wire-IDs, likec4, import-linter)"
        if args.skip_import_linter:
            ok_msg = "harness validate: OK (schemas, 100% coverage, nodeids, wire-IDs, likec4)"
    elif args.command == "generate":
        errors = run_generate(paths, allow_breaking_wire_change=args.allow_breaking_wire_change)
        ok_msg = (
            "harness generate: wrote architecture/generated/"
            "{api-snapshot.json,agent-index.json,wire-types-v1.json}"
        )
    elif args.command == "check":
        errors = run_check(
            paths,
            base_ref=args.base_ref,
            skip_import_linter=args.skip_import_linter,
        )
        suffix = f", griffe check vs {args.base_ref}" if args.base_ref else ""
        ok_msg = f"harness check: OK (validate + generated views fresh{suffix})"
    else:  # pragma: no cover
        parser.error(f"Unknown command: {args.command}")
        return 2

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"harness {args.command}: FAILED ({len(errors)} error(s))", file=sys.stderr)
        return 1

    print(ok_msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
