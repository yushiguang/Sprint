"""Pure-Python Code <-> Registry <-> LikeC4 alignment validator."""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.paths import HarnessPaths, rel_posix
from harness.registry import _extract_modules_list

_TOP_LEVEL_SECTIONS = {"model", "specification", "views", "deployment", "global"}
_NON_ELEMENT_KEYWORDS = {
    "border",
    "color",
    "description",
    "extend",
    "icon",
    "it",
    "link",
    "metadata",
    "multiple",
    "navigateTo",
    "opacity",
    "shape",
    "style",
    "summary",
    "tag",
    "technology",
    "this",
    "title",
    "with",
}

_IDENT = r"[A-Za-z_][A-Za-z0-9_-]*"
_FQN = rf"{_IDENT}(?:\.{_IDENT})*"

_ASSIGN_DECL_RE = re.compile(rf"^\s*({_IDENT})\s*=\s*({_IDENT})(?:\s|$)")
_KIND_DECL_RE = re.compile(rf"^\s*({_IDENT})\s+({_IDENT})(?:\s|$)")
_EXTEND_RE = re.compile(rf"^\s*extend\s+({_FQN})\s*\{{")
_SECTION_OPEN_RE = re.compile(rf"^\s*({'|'.join(sorted(_TOP_LEVEL_SECTIONS))})\s*\{{")
_SPEC_ELEMENT_RE = re.compile(rf"^\s*element\s+({_IDENT})(?:\s|\{{|$)")
_SPEC_REL_RE = re.compile(rf"^\s*relationship\s+({_IDENT})(?:\s|\{{|$)")
_ARROW_REL_RE = re.compile(
    rf"^\s*({_FQN})\s*(?:->|-\[\.?({_IDENT})\]->)\s*({_FQN})(?:\s|\{{|;|$)"
)
_DOT_REL_RE = re.compile(rf"^\s*({_FQN})\s+\.({_IDENT})\s+({_FQN})(?:\s|\{{|;|$)")


@dataclass(frozen=True, slots=True)
class LikeC4ModelData:
    """Parsed structural snapshot extracted from ``architecture/model/*.c4``."""

    elements: set[str]
    element_kinds: set[str]
    relationship_kinds: set[str]
    relationships: set[tuple[str, str]]


def _strip_comments_and_strings(text: str) -> str:
    """Strip ``//``, ``/* */`` comments and string literals while keeping newlines and braces."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        # Triple-quoted strings
        if text[i : i + 3] in ('"""', "'''"):
            quote = text[i : i + 3]
            i += 3
            while i < n:
                if text[i : i + 3] == quote:
                    i += 3
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            out.append('""')
            continue
        # Single/double-quoted strings
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _iter_c4_statements(stripped_text: str) -> list[tuple[str, int, int]]:
    """Split stripped `.c4` text into logical lines, tracking brace transitions accurately.

    Each returned item is ``(line_text, open_braces_in_line, close_braces_in_line)``.
    """
    items: list[tuple[str, int, int]] = []
    for raw_line in stripped_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Handle inline closing braces separated cleanly from leading text
        items.append((line, line.count("{"), line.count("}")))
    return items


def _resolve_endpoint(raw: str, element_scopes: list[str], known_elements: set[str]) -> str:
    """Resolve a LikeC4 relationship endpoint relative to enclosing element scopes."""
    if raw in {"this", "it"}:
        return element_scopes[-1] if element_scopes else raw
    if "." in raw:
        # Check exact match first, then relative to enclosing scopes
        if raw in known_elements:
            return raw
        for depth in range(len(element_scopes), 0, -1):
            candidate = f"{'.'.join(element_scopes[:depth])}.{raw}"
            if candidate in known_elements:
                return candidate
        return raw
    for depth in range(len(element_scopes), 0, -1):
        prefix = element_scopes[depth - 1]
        candidate = f"{prefix}.{raw}"
        if candidate in known_elements:
            return candidate
    if raw in known_elements:
        return raw
    if element_scopes:
        return f"{element_scopes[-1]}.{raw}"
    return raw


def _collect_spec_kinds(cleaned_files: list[str]) -> tuple[set[str], set[str]]:
    element_kinds: set[str] = set()
    relationship_kinds: set[str] = set()
    for text in cleaned_files:
        stack: list[str | None] = []
        in_spec = False
        for line, opens, closes in _iter_c4_statements(text):
            if not stack:
                sec = _SECTION_OPEN_RE.match(line)
                if sec:
                    in_spec = sec.group(1) == "specification"
                    stack.extend([sec.group(1)] + [None] * max(0, opens - 1))
                    for _ in range(closes):
                        if stack:
                            stack.pop()
                    if not stack:
                        in_spec = False
                    continue
            if in_spec and len(stack) == 1:
                el_match = _SPEC_ELEMENT_RE.match(line)
                if el_match:
                    element_kinds.add(el_match.group(1))
                rel_match = _SPEC_REL_RE.match(line)
                if rel_match:
                    relationship_kinds.add(rel_match.group(1))
            for _ in range(opens):
                stack.append(None)
            for _ in range(closes):
                if stack:
                    stack.pop()
            if not stack:
                in_spec = False
    return element_kinds, relationship_kinds


def parse_likec4_files(c4_files: list[Path]) -> LikeC4ModelData:
    """Parse structural elements and relationships from one or more LikeC4 ``.c4`` files."""
    cleaned_files = [
        _strip_comments_and_strings(path.read_text(encoding="utf-8"))
        for path in sorted(c4_files)
    ]
    element_kinds, relationship_kinds = _collect_spec_kinds(cleaned_files)
    elements: set[str] = set()
    raw_relationships: list[tuple[str, str, list[str]]] = []

    for text in cleaned_files:
        # Stack entries are ("section", name) | ("element", fqn) | ("other", None)
        stack: list[tuple[str, str | None]] = []
        for line, opens, closes in _iter_c4_statements(text):
            in_model = bool(stack and stack[0] == ("section", "model"))
            # Strip trailing close braces for clean single-line matching while counting accurately
            head = line.rstrip("} ").strip()

            if not stack:
                sec = _SECTION_OPEN_RE.match(line)
                if sec:
                    stack.append(("section", sec.group(1)))
                    for _ in range(max(0, opens - 1)):
                        stack.append(("other", None))
                    for _ in range(closes):
                        if stack:
                            stack.pop()
                    continue
                for _ in range(opens):
                    stack.append(("other", None))
                for _ in range(closes):
                    if stack:
                        stack.pop()
                continue

            if not in_model:
                for _ in range(opens):
                    stack.append(("other", None))
                for _ in range(closes):
                    if stack:
                        stack.pop()
                continue

            # Leading '}' lines close the current scope before checking any trailing statement
            leading_closes = 0
            rest = line
            while rest.startswith("}"):
                leading_closes += 1
                rest = rest[1:].lstrip()
            for _ in range(leading_closes):
                if stack:
                    stack.pop()
            in_model = bool(stack and stack[0] == ("section", "model"))
            if not rest or not in_model:
                remaining_closes = closes - leading_closes
                for _ in range(opens):
                    stack.append(("other", None))
                for _ in range(max(0, remaining_closes)):
                    if stack:
                        stack.pop()
                continue

            element_scopes = [val for kind, val in stack if kind == "element" and val is not None]
            # Only treat the top scope as a direct element container when not inside metadata/style
            inside_element_container = stack[-1][0] in {"section", "element"}
            pushed_entries: list[tuple[str, str | None]] = []

            if inside_element_container:
                ext_match = _EXTEND_RE.match(rest)
                arrow_match = _ARROW_REL_RE.match(rest)
                dot_match = _DOT_REL_RE.match(rest)
                assign_match = _ASSIGN_DECL_RE.match(rest)
                kind_match = _KIND_DECL_RE.match(rest)

                if ext_match:
                    pushed_entries.append(("element", ext_match.group(1)))
                elif arrow_match:
                    src_raw, _, dst_raw = arrow_match.groups()
                    raw_relationships.append((src_raw, dst_raw, element_scopes.copy()))
                elif dot_match and dot_match.group(2) in relationship_kinds:
                    src_raw, _, dst_raw = dot_match.groups()
                    raw_relationships.append((src_raw, dst_raw, element_scopes.copy()))
                elif assign_match and assign_match.group(1) not in _NON_ELEMENT_KEYWORDS:
                    el_id = assign_match.group(1)
                    fqn = f"{element_scopes[-1]}.{el_id}" if element_scopes else el_id
                    elements.add(fqn)
                    if opens > 0:
                        pushed_entries.append(("element", fqn))
                elif (
                    kind_match
                    and kind_match.group(1) in element_kinds
                    and kind_match.group(2) not in _NON_ELEMENT_KEYWORDS
                ):
                    el_id = kind_match.group(2)
                    fqn = f"{element_scopes[-1]}.{el_id}" if element_scopes else el_id
                    elements.add(fqn)
                    if opens > 0:
                        pushed_entries.append(("element", fqn))
                elif head and not head.startswith("}"):
                    # Keep track of non-element blocks (style, metadata, link, etc.)
                    pass

            stack.extend(pushed_entries)
            stack.extend(("other", None) for _ in range(max(0, opens - len(pushed_entries))))
            for _ in range(max(0, closes - leading_closes)):
                if stack:
                    stack.pop()

    relationships: set[tuple[str, str]] = set()
    for src_raw, dst_raw, scopes in raw_relationships:
        src = _resolve_endpoint(src_raw, scopes, elements)
        dst = _resolve_endpoint(dst_raw, scopes, elements)
        relationships.add((src, dst))

    return LikeC4ModelData(
        elements=elements,
        element_kinds=element_kinds,
        relationship_kinds=relationship_kinds,
        relationships=relationships,
    )


def _domain_prefix_match(fqn: str, domain_ids: set[str]) -> str | None:
    """Return the owning domain `likec4_id` if ``fqn`` is that domain or a descendant."""
    if fqn in domain_ids:
        return fqn
    for dom in sorted(domain_ids, key=len, reverse=True):
        if fqn.startswith(f"{dom}."):
            return dom
    return None


def _module_name_from_path(rel_path: str) -> str:
    path = Path(rel_path)
    parts = list(path.with_suffix("").parts)
    # Strip leading packages/engine/src prefix
    if parts[:3] == ["packages", "engine", "src"]:
        parts = parts[3:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _load_ignored_imports(pyproject_path: Path) -> set[str]:
    if not pyproject_path.is_file():
        return set()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    ignored: set[str] = set()
    for contract in data.get("tool", {}).get("importlinter", {}).get("contracts", []):
        for item in contract.get("ignored_imports", []):
            ignored.add(str(item).strip())
    return ignored


def validate_python_domain_imports(paths: HarnessPaths, registry: dict[str, Any]) -> list[str]:
    """Verify AST inter-domain imports in sprint.engine stay within modules.yaml boundaries."""
    errors: list[str] = []
    modules = _extract_modules_list(registry.get("modules"))
    mod_to_domain: dict[str, str] = {}
    allowed_by_domain: dict[str, set[str]] = {}

    for mod in modules:
        domain_id = str(mod.get("id", ""))
        allowed_by_domain[domain_id] = {str(d) for d in mod.get("allowed_dependencies", [])}
        for raw_path in mod.get("paths", []):
            mod_name = _module_name_from_path(Path(str(raw_path)).as_posix())
            mod_to_domain[mod_name] = domain_id

    ignored_imports = _load_ignored_imports(paths.pyproject_path)

    for py_file in sorted(paths.engine_pkg_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.resolve().relative_to(paths.engine_src_dir.resolve()).with_suffix("")
        parts = list(rel.parts)
        src_mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        src_domain = mod_to_domain.get(src_mod)
        if src_domain is None:
            continue

        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in mod_to_domain:
                        targets.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base_parts = list(rel.parts[:-1])
                    if node.level > 1:
                        base_parts = base_parts[: -(node.level - 1)]
                    prefix = ".".join(base_parts)
                    base_mod = f"{prefix}.{node.module}" if node.module else prefix
                elif node.module and node.module.startswith("sprint.engine"):
                    base_mod = node.module
                else:
                    continue

                matched_sub = False
                for alias in node.names:
                    cand = f"{base_mod}.{alias.name}"
                    if cand in mod_to_domain:
                        targets.append(cand)
                        matched_sub = True
                if not matched_sub and base_mod in mod_to_domain:
                    targets.append(base_mod)

            for target_mod in targets:
                edge_key = f"{src_mod} -> {target_mod}"
                if edge_key in ignored_imports:
                    continue
                dst_domain = mod_to_domain.get(target_mod)
                if (
                    dst_domain
                    and dst_domain != src_domain
                    and dst_domain not in allowed_by_domain[src_domain]
                ):
                    rel_file = rel_posix(py_file, paths.repo_root)
                    errors.append(
                        f"Unauthorized cross-domain import in {rel_file}:{node.lineno}: "
                        f"{src_mod} ({src_domain}) -> {target_mod} ({dst_domain}); "
                        f"allowed for '{src_domain}': {sorted(allowed_by_domain[src_domain])}"
                    )

    return errors


def validate_likec4_alignment(paths: HarnessPaths, registry: dict[str, Any]) -> list[str]:
    """Validate Code <-> Registry <-> LikeC4 structural alignment without requiring Node."""
    errors: list[str] = []

    if not paths.likec4_config_path.is_file():
        errors.append("Missing LikeC4 config: architecture/likec4.config.json")
        return errors

    if not paths.likec4_model_dir.is_dir():
        errors.append("Missing LikeC4 model directory: architecture/model/")
        return errors

    c4_files = sorted(paths.likec4_model_dir.glob("*.c4"))
    if not c4_files:
        errors.append("No LikeC4 model files found under architecture/model/*.c4")
        return errors

    model = parse_likec4_files(c4_files)
    modules = _extract_modules_list(registry.get("modules"))

    id_to_likec4: dict[str, str] = {}
    likec4_to_id: dict[str, str] = {}
    expected_edges: set[tuple[str, str]] = set()
    for mod in modules:
        mod_id = str(mod.get("id", ""))
        c4_id = str(mod.get("likec4_id", ""))
        if not mod_id or not c4_id:
            continue
        id_to_likec4[mod_id] = c4_id
        likec4_to_id[c4_id] = mod_id

    for mod in modules:
        mod_id = str(mod.get("id", ""))
        src_c4 = id_to_likec4.get(mod_id, "")
        for dep in mod.get("allowed_dependencies", []):
            dst_c4 = id_to_likec4.get(str(dep), "")
            if src_c4 and dst_c4 and src_c4 != dst_c4:
                expected_edges.add((src_c4, dst_c4))

    known_domain_ids = set(likec4_to_id)

    # 1. Every registry likec4_id must exist in .c4 declarations
    for c4_id in sorted(known_domain_ids):
        if c4_id not in model.elements:
            errors.append(
                f"LikeC4 model missing domain element '{c4_id}' declared in modules.yaml"
            )

    # 2. Direct domain-to-domain edges must exactly match modules.yaml allowed_dependencies
    actual_domain_edges: set[tuple[str, str]] = set()
    for src, dst in sorted(model.relationships):
        if src in known_domain_ids and dst in known_domain_ids and src != dst:
            actual_domain_edges.add((src, dst))
            continue
        src_dom = _domain_prefix_match(src, known_domain_ids)
        dst_dom = _domain_prefix_match(dst, known_domain_ids)
        if src_dom and dst_dom and src_dom != dst_dom and (src_dom, dst_dom) not in expected_edges:
            errors.append(
                f"LikeC4 sub-component edge '{src} -> {dst}' crosses domains "
                f"'{src_dom} -> {dst_dom}' which is not allowed in modules.yaml"
            )

    for src, dst in sorted(expected_edges - actual_domain_edges):
        errors.append(
            f"LikeC4 model missing domain edge '{src} -> {dst}' declared in modules.yaml allowed_dependencies"
        )
    for src, dst in sorted(actual_domain_edges - expected_edges):
        errors.append(
            f"LikeC4 model declares undeclared domain edge '{src} -> {dst}' not in modules.yaml allowed_dependencies"
        )

    # 3. Actual Python AST inter-domain imports must be a subset of allowed_dependencies
    errors.extend(validate_python_domain_imports(paths, registry))

    return errors
