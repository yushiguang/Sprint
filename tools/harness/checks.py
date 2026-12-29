"""Subprocess runners for import-linter and Griffe API breakage checks."""

from __future__ import annotations

import shutil
import subprocess
import sys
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


def run_griffe_check(repo_root: Path, base_ref: str) -> tuple[bool, str]:
    """Run ``griffe check`` comparing current sprint.engine against ``base_ref``."""
    exe = _resolve_tool("griffe")
    proc = subprocess.run(
        [exe, "check", "--no-color", "-a", base_ref, "-s", "packages/engine/src", "sprint.engine"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output
