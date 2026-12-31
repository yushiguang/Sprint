"""Verify clean-source packaging for direct wheel and sdist-to-wheel builds.

Builds a direct wheel and an sdist-derived wheel from a clean copy of the
package source, installs each wheel into its own isolated Python 3.12 virtual
environment, runs ``pip check``, asserts ``py.typed`` and distribution metadata
under ``python -I``, and runs workflow tests from a staged temp directory with
no source tree or ``pyproject.toml`` ``pythonpath``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
COPY_IGNORE = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
    ".DS_Store",
)

ISOLATED_PROBE = """
import importlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path

payload = json.loads(sys.argv[1])
venv_dir = Path(payload["venv_dir"]).resolve()
repo_root = Path(payload["repo_root"]).resolve()
expected_name = payload["name"]
expected_version = payload["version"]
expected_description = payload["description"]
expected_requires_python = payload["requires_python"]
expected_deps = payload["dependencies"]
import_name = "sprint.engine"

assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"

# A separately installed extension can contribute to the same PEP 420 namespace.
extension = Path.cwd() / "extension" / "sprint"
extension.mkdir(parents=True)
(extension / "probe.py").write_text("value = 42")
sys.path.append(str(extension.parent))
pkg = importlib.import_module(import_name)
assert pkg.SprintEngine and pkg.Task and pkg.ModelGateway and pkg.InferenceSpec and pkg.ClassificationSpec and pkg.TaskStorage
assert importlib.import_module("sprint").__file__ is None
assert importlib.import_module("sprint.probe").value == 42
assert pkg.__file__ is not None, (
    f"{import_name!r} has __file__=None (missing __init__.py in installed package)"
)
pkg_file = Path(pkg.__file__).resolve()
assert pkg_file.is_relative_to(venv_dir), (
    f"Package {pkg_file} is not installed inside isolated venv {venv_dir}"
)
assert not pkg_file.is_relative_to(repo_root), (
    f"Package {pkg_file} resolved into repository source tree {repo_root}"
)

py_typed = pkg_file.parent / "py.typed"
assert py_typed.is_file(), f"Missing py.typed marker at {py_typed}"

meta = importlib.metadata.metadata(expected_name)
assert meta["Name"] == expected_name, f"Name mismatch: {meta['Name']!r} != {expected_name!r}"
assert meta["Version"] == expected_version, (
    f"Version mismatch: {meta['Version']!r} != {expected_version!r}"
)
assert meta["Summary"] == expected_description, (
    f"Summary mismatch: {meta['Summary']!r} != {expected_description!r}"
)
assert set(meta["Requires-Python"].split(",")) == set(expected_requires_python.split(",")), (
    f"Requires-Python mismatch: {meta['Requires-Python']!r} != {expected_requires_python!r}"
)

def _norm(req: str) -> str:
    return re.sub(r"\\s+", "", req).lower()

installed_reqs = {_norm(r) for r in (importlib.metadata.requires(expected_name) or [])}
for dep in expected_deps:
    assert _norm(dep) in installed_reqs, (
        f"Expected dependency {dep!r} not found in installed metadata {sorted(installed_reqs)}"
    )

print(
    f"Verified {expected_name}=={meta['Version']} from {pkg_file} "
    f"(py.typed present, Python {sys.version_info.major}.{sys.version_info.minor})"
)
""".strip()


def _find_uv() -> str | None:
    return shutil.which("uv")


def _clean_env(uv_path: str | None) -> dict[str, str]:
    env = os.environ.copy()
    for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(var, None)
    if uv_path is not None:
        uv_dir = str(Path(uv_path).parent)
        path_entries = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        if uv_dir not in path_entries:
            env["PATH"] = os.pathsep.join([uv_dir, *path_entries])
    return env


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _load_project_metadata(repo_root: Path) -> dict[str, Any]:
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    return {
        "name": project["name"],
        "version": project["version"],
        "description": project["description"],
        "requires_python": project["requires-python"],
        "dependencies": list(project.get("dependencies", [])),
    }


def _copy_clean_source(repo_root: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / "pyproject.toml", dest / "pyproject.toml")
    readme = repo_root / "README.md"
    if readme.is_file():
        shutil.copy2(readme, dest / "README.md")
    shutil.copytree(
        repo_root / "src" / "sprint",
        dest / "src" / "sprint",
        ignore=COPY_IGNORE,
    )


def _single_artifact(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 {pattern} artifact in {directory}, found {matches}")
    return matches[0]


def _build_frontend_cmd(uv_path: str | None) -> list[str]:
    if importlib.util.find_spec("build") is not None:
        return [sys.executable, "-m", "build"]
    if uv_path is not None:
        return [uv_path, "run", "--with", "build", "python", "-m", "build"]
    raise RuntimeError("PyPA 'build' package or 'uv' is required to build distributions")


def _venv_python(venv_dir: Path) -> Path:
    unix_python = venv_dir / "bin" / "python"
    if unix_python.exists():
        return unix_python
    win_python = venv_dir / "Scripts" / "python.exe"
    if win_python.exists():
        return win_python
    raise FileNotFoundError(f"Could not locate python executable in {venv_dir}")


def _create_isolated_venv(venv_dir: Path, uv_path: str | None, env: dict[str, str]) -> Path:
    if uv_path is not None:
        _run(
            [uv_path, "venv", "--seed", "--python", "3.12", str(venv_dir)],
            cwd=venv_dir.parent,
            env=env,
        )
    else:
        _run([sys.executable, "-m", "venv", str(venv_dir)], cwd=venv_dir.parent, env=env)
    return _venv_python(venv_dir)


def _install_packages(
    venv_python: Path,
    packages: list[str],
    uv_path: str | None,
    *,
    cwd: Path,
    env: dict[str, str],
) -> None:
    if uv_path is not None:
        _run(
            [uv_path, "pip", "install", "--python", str(venv_python), *packages],
            cwd=cwd,
            env=env,
        )
    else:
        _run([str(venv_python), "-I", "-m", "pip", "install", *packages], cwd=cwd, env=env)


def _stage_workflow_tests(repo_root: Path, stage_dir: Path) -> list[Path]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    workflows_src = repo_root / "tests" / "workflows"
    workflows_dst = stage_dir / "tests" / "workflows"
    shutil.copytree(workflows_src, workflows_dst, ignore=COPY_IGNORE)

    examples_src = repo_root / "examples"
    if examples_src.is_dir():
        shutil.copytree(examples_src, stage_dir / "examples", ignore=COPY_IGNORE)

    acceptance = workflows_dst / "test_acceptance.py"
    if not acceptance.is_file():
        raise FileNotFoundError(f"Required workflow test missing: {acceptance}")

    return [acceptance, workflows_dst / "test_persisted.py"]


def _verify_wheel(
    label: str,
    wheel_path: Path,
    *,
    workspace: Path,
    repo_root: Path,
    expected_meta: dict[str, Any],
    uv_path: str | None,
    env: dict[str, str],
) -> None:
    print(f"\n=== Verifying {label}: {wheel_path.name} ===", flush=True)
    venv_dir = workspace / f"venv-{label}"
    isolated_cwd = workspace / f"cwd-{label}"
    isolated_cwd.mkdir(parents=True, exist_ok=True)

    venv_python = _create_isolated_venv(venv_dir, uv_path, env)
    _install_packages(venv_python, [str(wheel_path)], uv_path, cwd=isolated_cwd, env=env)
    _run([str(venv_python), "-I", "-m", "pip", "check"], cwd=isolated_cwd, env=env)

    probe_script = workspace / f"probe-{label}.py"
    probe_script.write_text(ISOLATED_PROBE + "\n", encoding="utf-8")
    probe_payload = {
        **expected_meta,
        "venv_dir": str(venv_dir),
        "repo_root": str(repo_root),
    }
    _run(
        [str(venv_python), "-I", str(probe_script), json.dumps(probe_payload)],
        cwd=isolated_cwd,
        env=env,
    )

    _install_packages(venv_python, ["pytest"], uv_path, cwd=isolated_cwd, env=env)
    _run([str(venv_python), "-I", "-m", "pip", "check"], cwd=isolated_cwd, env=env)

    test_stage = workspace / f"tests-{label}"
    workflow_tests = _stage_workflow_tests(repo_root, test_stage)
    empty_ini = workspace / f"pytest-{label}.ini"
    empty_ini.write_text("[pytest]\n", encoding="utf-8")

    _run(
        [
            str(venv_python),
            "-I",
            "-m",
            "pytest",
            "-c",
            str(empty_ini),
            "-o",
            f"cache_dir={workspace / f'pytest-cache-{label}'}",
            *[str(path) for path in workflow_tests],
        ],
        cwd=test_stage,
        env=env,
    )


def main() -> int:
    uv_path = _find_uv()
    env = _clean_env(uv_path)
    expected_meta = _load_project_metadata(REPO_ROOT)
    build_cmd = _build_frontend_cmd(uv_path)
    installer_args = ["--installer", "uv"] if uv_path is not None else []

    with tempfile.TemporaryDirectory(prefix="sprint-engine-pkg-") as tmp_name:
        workspace = Path(tmp_name)
        clean_src = workspace / "clean-src"
        _copy_clean_source(REPO_ROOT, clean_src)

        direct_wheel_dir = workspace / "dist-direct-wheel"
        sdist_dir = workspace / "dist-sdist"
        sdist_wheel_dir = workspace / "dist-sdist-wheel"

        _run(
            [*build_cmd, "--wheel", *installer_args, "--outdir", str(direct_wheel_dir), str(clean_src)],
            cwd=workspace,
            env=env,
        )
        direct_wheel = _single_artifact(direct_wheel_dir, "*.whl")

        _run(
            [*build_cmd, "--sdist", *installer_args, "--outdir", str(sdist_dir), str(clean_src)],
            cwd=workspace,
            env=env,
        )
        sdist_path = _single_artifact(sdist_dir, "*.tar.gz")

        _run(
            [*build_cmd, "--wheel", *installer_args, "--outdir", str(sdist_wheel_dir), str(sdist_path)],
            cwd=workspace,
            env=env,
        )
        sdist_wheel = _single_artifact(sdist_wheel_dir, "*.whl")

        _verify_wheel(
            "direct-wheel",
            direct_wheel,
            workspace=workspace,
            repo_root=REPO_ROOT,
            expected_meta=expected_meta,
            uv_path=uv_path,
            env=env,
        )
        _verify_wheel(
            "sdist-wheel",
            sdist_wheel,
            workspace=workspace,
            repo_root=REPO_ROOT,
            expected_meta=expected_meta,
            uv_path=uv_path,
            env=env,
        )

    print("\nPackaging verification succeeded for direct wheel and sdist->wheel.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
