"""Repository path constants and deterministic JSON helpers for the Sprint harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class HarnessPaths:
    """Resolved workspace layout used by harness commands and unit tests."""

    repo_root: Path = REPO_ROOT

    @property
    def engine_dir(self) -> Path:
        return self.repo_root / "packages" / "engine"

    @property
    def engine_src_dir(self) -> Path:
        return self.engine_dir / "src"

    @property
    def engine_pkg_dir(self) -> Path:
        return self.engine_src_dir / "sprint" / "engine"

    @property
    def engine_tests_dir(self) -> Path:
        return self.engine_dir / "tests"

    @property
    def persistence_file(self) -> Path:
        return self.engine_pkg_dir / "_persistence.py"

    @property
    def registry_dir(self) -> Path:
        return self.repo_root / "architecture" / "registry"

    @property
    def schemas_dir(self) -> Path:
        return self.registry_dir / "schemas"

    @property
    def generated_dir(self) -> Path:
        return self.repo_root / "architecture" / "generated"

    @property
    def api_snapshot_path(self) -> Path:
        return self.generated_dir / "api-snapshot.json"

    @property
    def agent_index_path(self) -> Path:
        return self.generated_dir / "agent-index.json"

    @property
    def pyproject_path(self) -> Path:
        return self.engine_dir / "pyproject.toml"

    @property
    def likec4_config_path(self) -> Path:
        return self.repo_root / "architecture" / "likec4.config.json"

    @property
    def likec4_model_dir(self) -> Path:
        return self.repo_root / "architecture" / "model"

    @property
    def wire_baseline_path(self) -> Path:
        return self.generated_dir / "wire-types-v1.json"


def rel_posix(path: Path, repo_root: Path) -> str:
    """Return a normalized POSIX path relative to ``repo_root``."""
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def serialize_json(data: Any) -> str:
    """Serialize data to canonical deterministic UTF-8 JSON."""
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def list_engine_source_files(paths: HarnessPaths) -> list[str]:
    """Return sorted repo-relative paths for all Python files in sprint.engine."""
    files: list[str] = []
    for path in sorted(paths.engine_pkg_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files.append(rel_posix(path, paths.repo_root))
    return sorted(files)
