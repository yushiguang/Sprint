"""Schema v2 admission and the exact ADR-0003 correction."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

_TOOLS_DIR = str(Path(__file__).resolve().parents[2])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from harness.paths import HarnessPaths
from harness.wire_guard import diff_wire_baseline, extract_wire_snapshot

_RUNTIME_IDS = {
    "sprint.engine.gateway.EndpointConfig",
    "sprint.engine.gateway.GatewayConfig",
    "sprint.engine._engine.ObserverConfig",
    "sprint.engine.gateway.ModelCallExchange",
    "sprint.engine._lm15_gateway.InterceptedExchange",
}


def test_wire_admission_preserves_all_other_v2_ids() -> None:
    paths = HarnessPaths()
    baseline = json.loads(paths.wire_baseline_path.read_text(encoding="utf-8"))
    current = extract_wire_snapshot(paths)
    assert current["schema_version"] == 2
    assert current["external_types"] == ["dspy.lm15.Usage"]
    assert current["wire_types"].keys() == baseline["wire_types"].keys() - _RUNTIME_IDS
    assert diff_wire_baseline(baseline, current) == [
        f"Breaking v2 wire type removed or renamed: {key}"
        for key in sorted(_RUNTIME_IDS.intersection(baseline["wire_types"]))
    ]


@pytest.fixture
def source_copy(tmp_path: Path) -> HarnessPaths:
    paths = HarnessPaths(repo_root=tmp_path)
    shutil.copytree(
        HarnessPaths().engine_pkg_dir,
        paths.engine_pkg_dir,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return paths


def test_wire_admission_never_discovers_new_helpers(source_copy: HarnessPaths) -> None:
    baseline = extract_wire_snapshot(source_copy)
    with (source_copy.engine_pkg_dir / "_contracts.py").open("a", encoding="utf-8") as stream:
        stream.write(
            "\nfrom enum import StrEnum\n"
            "@dataclass\nclass FutureRecord:\n    value: str\n"
            "class FutureStatus(StrEnum):\n    OK = 'OK'\n"
        )
    assert extract_wire_snapshot(source_copy) == baseline


@pytest.mark.parametrize("replacement", ["class RenamedConfig:", "class RuntimeConfig(StrEnum):"])
def test_wire_admission_rejects_stale_declarations(
    source_copy: HarnessPaths, replacement: str
) -> None:
    source = source_copy.engine_pkg_dir / "_contracts.py"
    text = source.read_text(encoding="utf-8")
    source.write_text(text.replace("class RuntimeConfig:", replacement), encoding="utf-8")
    with pytest.raises(ValueError, match="RuntimeConfig"):
        extract_wire_snapshot(source_copy)


def test_wire_admission_cannot_hide_unrelated_removal(source_copy: HarnessPaths) -> None:
    baseline = extract_wire_snapshot(source_copy)
    table = source_copy.engine_pkg_dir / "_wire_types.py"
    lines = table.read_text(encoding="utf-8").splitlines(keepends=True)
    table.write_text(
        "".join(line for line in lines if "RuntimeConfig" not in line), encoding="utf-8"
    )
    current = extract_wire_snapshot(source_copy)
    assert diff_wire_baseline(baseline, current) == [
        "Breaking v2 wire type removed or renamed: sprint.engine._contracts.RuntimeConfig"
    ]
    table.unlink()
    with pytest.raises(ValueError, match="admission"):
        extract_wire_snapshot(source_copy)
