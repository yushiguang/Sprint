"""Subprocess runners for import-linter and Griffe API breakage checks."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path


def _resolve_tool(name: str) -> str:
    sibling = Path(sys.executable).resolve().parent / name
    if sibling.is_file():
        return str(sibling)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required executable not found in environment: {name}")


def run_import_linter(engine_dir: Path) -> tuple[bool, str]:
    """Run ``lint-imports`` in ``engine_dir`` and return (ok, combined_output)."""
    exe = _resolve_tool("lint-imports")
    proc = subprocess.run(
        [exe],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


# ADR-0003..0006. Keep the re-export and the definition of TaskView distinct.
_V02_BREAKING = Counter(
    [
        ("__init__.py", "OptimizationEngine", None, "Public object was removed"),
        ("__init__.py", "TaskView", None, "Public object was removed"),
        ("gateway.py", "BoundGatewayEngine", None, "Public object was removed"),
        ("gateway.py", "GatewayEngine", None, "Public object was removed"),
        ("tasks.py", "TaskView", None, "Public object was removed"),
        ("assets.py", "ProgramDefinition", None, "Public object was removed"),
        ("assets.py", "ProgramContract", None, "Public object was removed"),
        ("assets.py", "ProgramAsset", None, "Public object was removed"),
        ("assets.py", "export_program", None, "Public object was removed"),
        ("assets.py", "export_candidate", None, "Public object was removed"),
        ("assets.py", "restore_program", None, "Public object was removed"),
        ("assets.py", "asset_to_dict", None, "Public object was removed"),
        ("assets.py", "serialize_asset", None, "Public object was removed"),
        ("assets.py", "asset_from_dict", None, "Public object was removed"),
        ("assets.py", "deserialize_asset", None, "Public object was removed"),
        ("assets.py", "verify_program", None, "Public object was removed"),
        ("workflows/evaluation.py", "evaluate_program", "profile", "Parameter was removed"),
        ("workflows/evaluation.py", "replay_predictions", None, "Public object was removed"),
        ("workflows/optimization.py", "optimize", "baseline_program_id", "Parameter was removed"),
        ("workflows/optimization.py", "optimize", "profile", "Parameter was removed"),
        ("workflows/optimization.py", "optimize", "program_id", "Parameter was added as required"),
    ]
)
_BREAKING = re.compile(
    r"packages/engine/src/sprint/engine/([^:]+):[0-9]+: (\w+)(?:\((\w+)\))?: "
    r"(Public object was removed|Parameter was removed|Parameter was added as required)"
)


def _matches_v02_breaking(stderr: str) -> bool:
    findings: Counter[tuple[str | None, ...]] = Counter()
    for line in stderr.removesuffix("\n").split("\n"):
        match = _BREAKING.fullmatch(line)
        if match is None:
            return False
        findings[match.groups()] += 1
    return findings == _V02_BREAKING


def _git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
    )
    if proc.returncode or proc.stderr:
        raise ValueError(f"git {args[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _engine_version(pyproject: str) -> str:
    project = tomllib.loads(pyproject).get("project")
    if not isinstance(project, dict) or project.get("name") != "sprint-engine":
        raise ValueError("Expected sprint-engine project metadata")
    version = project.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing sprint-engine project version")
    return version


def run_griffe_check(repo_root: Path, base_ref: str) -> tuple[bool, str]:
    """Compare the working tree to one pinned commit, including its package metadata."""
    output = ""
    try:
        exe = _resolve_tool("griffe")
        commit = _git(
            repo_root, "rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}"
        ).strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            raise ValueError("Expected a single Git commit ID")
        proc = subprocess.run(
            [
                exe,
                "check",
                "--no-color",
                "--format",
                "oneline",
                "-a",
                commit,
                "-s",
                "packages/engine/src",
                "sprint.engine",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        output = (proc.stdout + proc.stderr).strip()
        pyproject = "packages/engine/pyproject.toml"
        old = _engine_version(_git(repo_root, "show", f"{commit}:{pyproject}"))
        new = _engine_version((repo_root / pyproject).read_text(encoding="utf-8"))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return False, f"Cannot check sprint-engine against {base_ref!r}: {exc}\n{output}".strip()

    if (old, new) == ("0.1.0", "0.2.0"):
        # Griffe 2.5 emits findings on stderr and exits 1. Never filter individual lines.
        if proc.returncode == 1 and not proc.stdout and _matches_v02_breaking(proc.stderr):
            return True, output
        return False, (
            f"Expected exact ADR-0003..0006 breaking changes (Griffe exit {proc.returncode}):\n"
            f"{output}"
        )
    if proc.returncode or proc.stdout or proc.stderr:
        return False, f"Unexpected Griffe result (exit {proc.returncode}):\n{output}"
    return True, ""
