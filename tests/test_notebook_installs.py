#  Copyright (c) Prior Labs GmbH 2026.

"""Verify each example notebook resolves pinned packages to PyPI latest.

Reproduces the install sequence from each `examples/notebooks/*.ipynb` in a
fresh venv and asserts that `tabpfn` (always) and `tabpfn-extensions` (when
the notebook installs it) resolve to the version currently published as
latest on PyPI. Catches the case where a stale upper pin or transitive
constraint silently downgrades a package below its latest release.

Skipped by default. Requires both `RUN_NOTEBOOK_INSTALL_CHECK=1` and
`GITHUB_ACTIONS=true` so that it only runs on the CI. This is because it bypasses
uv's `exclude-newer`, so we only want to run it in the isolated CI job.
To run it manually, trigger `.github/workflows/nightly-notebook-check.yml` via
`workflow_dispatch` instead of running locally.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import cast
from urllib.request import Request, urlopen

import pytest

if (
    os.environ.get("RUN_NOTEBOOK_INSTALL_CHECK") != "1"
    or os.environ.get("GITHUB_ACTIONS") != "true"
):
    pytest.skip(
        "runs only in GitHub Actions, trigger nightly-notebook-check.yml via "
        "workflow_dispatch instead of running locally",
        allow_module_level=True,
    )

NOTEBOOK_DIR = Path(__file__).parents[1] / "examples" / "notebooks"
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
PIP_RE = re.compile(r"^\s*[!%](?:uv\s+)?pip\s+install\s+(.+?)\s*$")


def _extract_install_lines(notebook_path: Path) -> list[str]:
    """Return pip-install argument strings from a notebook's code cells."""
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    lines = []
    for cell in data.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        for line in source.splitlines():
            m = PIP_RE.match(line)
            if m:
                lines.append(m.group(1))
    return lines


@functools.cache
def _latest_pypi_version(package: str) -> str:
    """Fetch latest version of `package` from PyPI.

    Cached so we only hit PyPI once per (session, package) regardless of
    notebook count. Network failures crash the test loudly — the workflow
    surfaces them as nightly-failure issues for the maintainer to
    investigate or rerun.
    """
    req = Request(
        f"https://pypi.org/pypi/{package}/json",
        headers={"User-Agent": "tabpfn-notebook-check/1.0"},
    )
    with urlopen(req, timeout=15) as r:  # noqa: S310
        return cast("str", json.load(r)["info"]["version"])


def _installed_version(package: str, env: dict[str, str]) -> str | None:
    """Return the installed version of `package` in `env`'s venv, or None."""
    show = subprocess.run(  # noqa: S603
        ["uv", "pip", "show", package],  # noqa: S607
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if show.returncode != 0:
        return None
    return next(
        (
            line.split(":", 1)[1].strip()
            for line in show.stdout.splitlines()
            if line.startswith("Version:")
        ),
        None,
    )


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_resolves_latest_pinned_packages(
    notebook: Path,
    tmp_path: Path,
) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv not on PATH")

    install_lines = _extract_install_lines(notebook)

    # Don't inherit [tool.uv] settings from any pyproject.toml above us
    # (e.g. TabPFN's `exclude-newer`). We're simulating a fresh Colab user
    # with no project context, so any repo-local resolver constraints would
    # produce false negatives.
    base_env = {**os.environ, "UV_NO_CONFIG": "1"}

    venv = tmp_path / "venv"
    subprocess.run(  # noqa: S603
        ["uv", "venv", str(venv)],  # noqa: S607
        check=True,
        env=base_env,
    )
    bin_dir = "Scripts" if os.name == "nt" else "bin"
    env = {
        **base_env,
        "VIRTUAL_ENV": str(venv),
        "PATH": os.pathsep.join(
            filter(None, [str(venv / bin_dir), os.environ.get("PATH")]),
        ),
    }

    for line in install_lines:
        subprocess.run(  # noqa: S603
            ["uv", "pip", "install", *shlex.split(line)],  # noqa: S607
            env=env,
            check=True,
            timeout=600,
        )

    # `tabpfn` must be installed by every notebook in this directory; the
    # nightly check exists precisely to catch the case where a notebook's
    # install sequence stops resolving it to latest. `tabpfn-extensions` is
    # only installed by some notebooks (e.g. TabPFN_Demo_Local), so we only
    # check it when present — a notebook that doesn't install it isn't
    # expected to.
    required = ["tabpfn"]
    optional = ["tabpfn-extensions"]

    failures = []
    for package in required:
        installed = _installed_version(package, env)
        if installed is None:
            failures.append(f"{package} not installed")
            continue
        latest = _latest_pypi_version(package)
        if installed != latest:
            failures.append(
                f"{package}=={installed} (PyPI latest is {latest})",
            )
    for package in optional:
        installed = _installed_version(package, env)
        if installed is None:
            continue
        latest = _latest_pypi_version(package)
        if installed != latest:
            failures.append(
                f"{package}=={installed} (PyPI latest is {latest})",
            )

    assert not failures, f"{notebook.name}: " + "; ".join(failures)
