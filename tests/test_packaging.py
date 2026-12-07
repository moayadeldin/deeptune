"""pyproject.toml must ship every module the tools import.

`pip install -e .` runs from the source tree and hides a missing entry; a regular `pip install .` (a wheel) only
contains what pyproject.toml lists, so `infer.py --explain` or the desktop app's Track page would fail on import.
These tests compare the lists with the folders and top-level scripts in the repository.
"""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# folders with Python that are not part of the installed library
NOT_SHIPPED = {"tests", "scripts", "docs", "build", "dist"}
# top-level Python files that are not modules of the library
NOT_MODULES = {"conftest.py", "setup.py"}

tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else pytest.importorskip("tomli")


def _config():
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["tool"]["setuptools"]


def _package_dirs():
    found = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")) or d.name in NOT_SHIPPED or d.name.endswith(".egg-info"):
            continue
        if any(p for p in d.rglob("*.py") if ".venv" not in p.parts and "__pycache__" not in p.parts):
            found.append(d.name)
    return found


def test_every_package_folder_is_shipped():
    patterns = _config()["packages"]["find"]["include"]
    missing = [d for d in _package_dirs() if not any(fnmatch.fnmatch(d, p) for p in patterns)]
    assert not missing, f"add these folders to [tool.setuptools.packages.find] include in pyproject.toml: {missing}"


def test_every_top_level_script_is_a_module():
    modules = set(_config()["py-modules"])
    scripts = sorted(p.stem for p in ROOT.glob("*.py") if p.name not in NOT_MODULES)
    missing = [s for s in scripts if s not in modules]
    assert not missing, f"add these to py-modules in pyproject.toml: {missing}"


def test_the_check_sees_the_folders_it_must():
    """Guard against the scan quietly finding nothing (it would then pass for any pyproject)."""
    dirs = _package_dirs()
    for name in ("desktop", "datasets", "src", "spatial", "explain", "localization"):
        assert name in dirs
