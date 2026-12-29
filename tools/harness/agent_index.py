"""Deterministic impact-routing index generator combining registry SSOT and Griffe API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.paths import HarnessPaths, list_engine_source_files
from harness.registry import (
    _extract_capabilities_list,
    _extract_invariants_list,
    _extract_modules_list,
)


def build_agent_index(
    paths: HarnessPaths,
    registry: dict[str, Any],
    api_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Build a compact deterministic JSON index mapping every source file to its impact context."""
    modules_list = _extract_modules_list(registry.get("modules"))
    invariants_list = _extract_invariants_list(registry.get("invariants"))
    capabilities_list = _extract_capabilities_list(registry.get("capabilities"))
    all_files = list_engine_source_files(paths)

    invariants_by_module: dict[str, list[dict[str, Any]]] = {}
    invariants_index: dict[str, dict[str, Any]] = {}
    for inv in sorted(invariants_list, key=lambda x: str(x.get("id", ""))):
        inv_id = str(inv.get("id", ""))
        affected = sorted(str(m) for m in inv.get("affected_modules", []))
        ver_tests = sorted(str(t) for t in inv.get("verification_tests", []))
        invariants_index[inv_id] = {
            "affected_modules": affected,
            "enforcement_type": str(inv.get("enforcement_type", "")),
            "severity": str(inv.get("severity", "")),
            "statement": str(inv.get("statement", "")),
            "title": str(inv.get("title", "")),
            "verification_tests": ver_tests,
        }
        for mod_id in affected:
            invariants_by_module.setdefault(mod_id, []).append(invariants_index[inv_id] | {"id": inv_id})

    capabilities_by_module: dict[str, list[str]] = {}
    for cap in capabilities_list:
        cap_id = str(cap.get("id", cap.get("name", "")))
        if not cap_id:
            continue
        for mod_id in cap.get("module_ids", []):
            capabilities_by_module.setdefault(str(mod_id), []).append(cap_id)

    exports_by_source: dict[str, set[str]] = {}
    exports_index: dict[str, dict[str, Any]] = {}
    for sym_name, info in sorted(api_snapshot.get("public_symbols", {}).items()):
        src_path = str(info.get("source_path", ""))
        if src_path:
            exports_by_source.setdefault(src_path, set()).add(sym_name)
        exports_index[sym_name] = {
            "canonical_path": str(info.get("canonical_path", "")),
            "kind": str(info.get("kind", "")),
            "source_path": src_path,
        }

    for mod_path, mod_info in sorted(api_snapshot.get("submodules", {}).items()):
        src_path = str(mod_info.get("source_path", ""))
        if not src_path:
            continue
        for sym_name in mod_info.get("exports", []):
            exports_by_source.setdefault(src_path, set()).add(sym_name)

    modules_index: dict[str, dict[str, Any]] = {}
    file_to_module: dict[str, dict[str, Any]] = {}
    for mod in sorted(modules_list, key=lambda x: str(x.get("id", ""))):
        mod_id = str(mod.get("id", ""))
        mod_paths = sorted(Path(str(p)).as_posix() for p in mod.get("paths", []))
        primary_tests = sorted(str(t) for t in mod.get("primary_tests", []))
        public_mods = sorted(str(pm) for pm in mod.get("public_modules", []))
        allowed_deps = sorted(str(d) for d in mod.get("allowed_dependencies", []))
        mod_invs = sorted(invariants_by_module.get(mod_id, []), key=lambda x: x["id"])
        mod_caps = sorted(set(capabilities_by_module.get(mod_id, [])))
        modules_index[mod_id] = {
            "allowed_dependencies": allowed_deps,
            "capability_ids": mod_caps,
            "invariant_ids": [i["id"] for i in mod_invs],
            "layer": str(mod.get("layer", "")),
            "likec4_id": str(mod.get("likec4_id", "")),
            "name": str(mod.get("name", "")),
            "paths": mod_paths,
            "primary_tests": primary_tests,
            "public_modules": public_mods,
        }
        for p in mod_paths:
            full = paths.repo_root / p
            if full.is_dir():
                for child in sorted(full.rglob("*.py")):
                    if "__pycache__" in child.parts:
                        continue
                    rel = child.resolve().relative_to(paths.repo_root.resolve()).as_posix()
                    file_to_module[rel] = modules_index[mod_id] | {"id": mod_id}
            else:
                file_to_module[p] = modules_index[mod_id] | {"id": mod_id}

    files_index: dict[str, dict[str, Any]] = {}
    for file_path in all_files:
        mod_entry = file_to_module.get(file_path, {})
        mod_id = str(mod_entry.get("id", ""))
        mod_invs = sorted(invariants_by_module.get(mod_id, []), key=lambda x: x["id"])
        primary_tests = list(mod_entry.get("primary_tests", []))
        inv_ver_tests = sorted(
            {
                t
                for inv in mod_invs
                for t in inv["verification_tests"]
            }
        )
        files_index[file_path] = {
            "capabilities": list(mod_entry.get("capability_ids", [])),
            "exported_symbols": sorted(exports_by_source.get(file_path, set())),
            "invariants": [
                {
                    "id": inv["id"],
                    "severity": inv["severity"],
                    "statement": inv["statement"],
                    "title": inv["title"],
                }
                for inv in mod_invs
            ],
            "layer": str(mod_entry.get("layer", "")),
            "likec4_id": str(mod_entry.get("likec4_id", "")),
            "module_id": mod_id,
            "primary_tests": primary_tests,
            "verification_tests": inv_ver_tests,
        }

    for sym_name, info in exports_index.items():
        src_path = info["source_path"]
        info["module_id"] = str(file_to_module.get(src_path, {}).get("id", ""))

    return {
        "exports": exports_index,
        "files": files_index,
        "invariants": invariants_index,
        "modules": modules_index,
        "schema_version": 1,
        "summary": {
            "capability_count": len(capabilities_list),
            "file_count": len(files_index),
            "invariant_count": len(invariants_index),
            "module_count": len(modules_index),
            "top_level_export_count": len(exports_index),
        },
    }
