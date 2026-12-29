"""Unit tests for pure-Python Code <-> Registry <-> LikeC4 alignment checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parents[2])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from harness.likec4_guard import (
    parse_likec4_files,
    validate_likec4_alignment,
    validate_python_domain_imports,
)
from harness.paths import HarnessPaths


def _make_aligned_repo(tmp_path: Path) -> tuple[HarnessPaths, dict[str, Any]]:
    paths = HarnessPaths(repo_root=tmp_path)
    (paths.engine_pkg_dir).mkdir(parents=True)
    (paths.engine_pkg_dir / "storage_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (paths.engine_pkg_dir / "runtime_mod.py").write_text(
        "from .storage_mod import VALUE\n",
        encoding="utf-8",
    )
    (paths.engine_pkg_dir / "engine_mod.py").write_text(
        "from sprint.engine.runtime_mod import VALUE\n",
        encoding="utf-8",
    )

    paths.pyproject_path.parent.mkdir(parents=True, exist_ok=True)
    paths.pyproject_path.write_text(
        '[tool.importlinter]\nroot_package = "sprint.engine"\n',
        encoding="utf-8",
    )

    paths.likec4_config_path.parent.mkdir(parents=True, exist_ok=True)
    paths.likec4_config_path.write_text(
        json.dumps({"name": "sprint", "title": "Sprint"}),
        encoding="utf-8",
    )
    paths.likec4_model_dir.mkdir(parents=True, exist_ok=True)
    (paths.likec4_model_dir / "spec.c4").write_text(
        "specification {\n"
        "  element system\n"
        "  element domain\n"
        "  element component\n"
        "  relationship depends\n"
        "}\n",
        encoding="utf-8",
    )
    (paths.likec4_model_dir / "domains.c4").write_text(
        "// fake -> edge in comment\n"
        "/* fake_a = domain 'no' */\n"
        "model {\n"
        "  sprint_engine = system 'Sprint Engine' {\n"
        "    storage = domain '存储' {\n"
        "      store_comp = component '持久化'\n"
        "    }\n"
        "    domain runtime '运行时'\n"
        "    engine = domain '引擎' {\n"
        "      description 'not a -> relationship { }'\n"
        "      orch = component '编排'\n"
        "    }\n"
        "    runtime .depends storage '读写'\n"
        "    engine -> runtime '调度'\n"
        "    engine.orch -> storage.store_comp '跨组件合法边'\n"
        "  }\n"
        "}\n"
        "views {\n"
        "  dynamic view flow {\n"
        "    sprint_engine.storage -> sprint_engine.engine '动态视图不计入结构依赖'\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )

    registry = {
        "modules": {
            "schema_version": 1,
            "modules": [
                {
                    "id": "storage",
                    "likec4_id": "sprint_engine.storage",
                    "paths": ["packages/engine/src/sprint/engine/storage_mod.py"],
                    "allowed_dependencies": [],
                },
                {
                    "id": "runtime",
                    "likec4_id": "sprint_engine.runtime",
                    "paths": ["packages/engine/src/sprint/engine/runtime_mod.py"],
                    "allowed_dependencies": ["storage"],
                },
                {
                    "id": "engine",
                    "likec4_id": "sprint_engine.engine",
                    "paths": ["packages/engine/src/sprint/engine/engine_mod.py"],
                    "allowed_dependencies": ["runtime"],
                },
            ],
        }
    }
    return paths, registry


def test_likec4_valid_alignment_and_comment_stripping(tmp_path: Path) -> None:
    paths, registry = _make_aligned_repo(tmp_path)
    parsed = parse_likec4_files(sorted(paths.likec4_model_dir.glob("*.c4")))
    assert {
        "sprint_engine",
        "sprint_engine.storage",
        "sprint_engine.runtime",
        "sprint_engine.engine",
        "sprint_engine.storage.store_comp",
        "sprint_engine.engine.orch",
    }.issubset(parsed.elements)
    assert "fake_a" not in parsed.elements
    assert ("sprint_engine.storage", "sprint_engine.engine") not in parsed.relationships
    assert ("sprint_engine.runtime", "sprint_engine.storage") in parsed.relationships
    assert ("sprint_engine.engine", "sprint_engine.runtime") in parsed.relationships

    # engine.orch -> storage.store_comp crosses engine -> storage which isn't allowed above
    errors = validate_likec4_alignment(paths, registry)
    assert any("sprint_engine.engine.orch -> sprint_engine.storage.store_comp" in e for e in errors)

    # Allowing storage for engine makes the entire model + code cleanly aligned
    registry["modules"]["modules"][2]["allowed_dependencies"] = ["runtime", "storage"]
    (paths.likec4_model_dir / "edges.c4").write_text(
        "model {\n"
        "  extend sprint_engine {\n"
        "    engine -> storage '允许依赖'\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    assert validate_likec4_alignment(paths, registry) == []


def test_likec4_missing_element_id_detected(tmp_path: Path) -> None:
    paths, registry = _make_aligned_repo(tmp_path)
    registry["modules"]["modules"][2]["allowed_dependencies"] = ["runtime"]
    (paths.likec4_model_dir / "domains.c4").write_text(
        "model {\n"
        "  sprint_engine = system 'Sprint Engine' {\n"
        "    storage = domain '存储'\n"
        "    runtime = domain '运行时'\n"
        "    runtime -> storage\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    errors = validate_likec4_alignment(paths, registry)
    assert any("missing domain element 'sprint_engine.engine'" in e for e in errors)
    assert any(
        "missing domain edge 'sprint_engine.engine -> sprint_engine.runtime'" in e
        for e in errors
    )


def test_likec4_extra_and_missing_domain_edges_detected(tmp_path: Path) -> None:
    paths, registry = _make_aligned_repo(tmp_path)
    (paths.likec4_model_dir / "domains.c4").write_text(
        "model {\n"
        "  sprint_engine = system 'Sprint Engine' {\n"
        "    storage = domain '存储'\n"
        "    runtime = domain '运行时'\n"
        "    engine = domain '引擎'\n"
        "    runtime -> storage\n"
        "    storage -> engine 'forbidden reverse edge'\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    errors = validate_likec4_alignment(paths, registry)
    assert any(
        "missing domain edge 'sprint_engine.engine -> sprint_engine.runtime'" in e
        for e in errors
    )
    assert any(
        "undeclared domain edge 'sprint_engine.storage -> sprint_engine.engine'" in e
        for e in errors
    )


def test_python_ast_cross_domain_import_and_ignored_imports(tmp_path: Path) -> None:
    paths, registry = _make_aligned_repo(tmp_path)
    # Introduce unauthorized reverse import storage -> runtime
    (paths.engine_pkg_dir / "storage_mod.py").write_text(
        "from .runtime_mod import VALUE\n",
        encoding="utf-8",
    )
    errors = validate_python_domain_imports(paths, registry)
    assert len(errors) == 1
    assert "sprint.engine.storage_mod (storage) -> sprint.engine.runtime_mod (runtime)" in errors[0]

    # When explicitly listed in [tool.importlinter] ignored_imports, it is allowlisted
    paths.pyproject_path.write_text(
        '[tool.importlinter]\nroot_package = "sprint.engine"\n\n'
        "[[tool.importlinter.contracts]]\n"
        'name = "test"\n'
        'type = "forbidden"\n'
        'source_modules = ["sprint.engine.storage_mod"]\n'
        'forbidden_modules = ["sprint.engine.runtime_mod"]\n'
        "ignored_imports = [\n"
        '  "sprint.engine.storage_mod -> sprint.engine.runtime_mod",\n'
        "]\n",
        encoding="utf-8",
    )
    assert validate_python_domain_imports(paths, registry) == []


def test_likec4_missing_config_or_c4_files(tmp_path: Path) -> None:
    paths, registry = _make_aligned_repo(tmp_path)
    paths.likec4_config_path.unlink()
    assert validate_likec4_alignment(paths, registry) == [
        "Missing LikeC4 config: architecture/likec4.config.json"
    ]
