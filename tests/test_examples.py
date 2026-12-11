#  Copyright (c) Prior Labs GmbH 2026.

"""Run the example scripts in ``examples/`` and check they work.

Each example is executed as a subprocess with a fixed per-example timeout.
There are two run modes:

* **Smoke** (default): an example that *errors* fails the test; one that simply
  doesn't finish in time *passes* -- we only assert it starts and runs without
  crashing. Examples run with ``FAST_TEST_MODE=1`` so those that support it
  shrink their workload. This is the fast per-PR guard against broken example
  scripts and import errors.
* **Full** (``EXAMPLE_FULL=1``): every example must run *to completion*, and a
  timeout is a failure. ``FAST_TEST_MODE`` is stripped, so examples run at full
  size -- exactly as a user would run them. This is the scheduled GPU full run.

Usage:
    uv run --no-sync pytest tests/test_examples.py --run-examples
    EXAMPLE_FULL=1 uv run --no-sync pytest tests/test_examples.py --run-examples
"""

from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

logger = logging.getLogger(__name__)

FULL_RUN = os.environ.get("EXAMPLE_FULL", "0") == "1"
EXAMPLE_TIMEOUT_SECONDS = 900 if FULL_RUN else 120

# Examples that cannot run in CI (e.g. require external cloud endpoints).
SKIP_EXAMPLES: dict[str, str] = {
    "sagemaker.py": "Requires an AWS SageMaker endpoint and AWS credentials",
}

# Examples needing an optional third-party module not installed in all CI envs.
REQUIRES_MODULE: dict[str, str] = {
    "benchmarking_tabpfn.py": "xgboost",
    "plot_regression_distribution.py": "matplotlib",
}

# Examples that explicitly require a CUDA GPU.
GPU_ONLY: set[str] = {
    "finetune_classifier.py",
    "finetune_regressor.py",
}


def get_example_files() -> list[dict]:
    """Discover example Python scripts under ``examples/``."""
    package_root = Path(__file__).parent.parent
    examples_dir = package_root / "examples"

    files = []
    for file_path in sorted(examples_dir.glob("**/*.py")):
        name = file_path.name
        files.append(
            {
                "path": file_path,
                "name": name,
                "skip_reason": SKIP_EXAMPLES.get(name),
                "requires_module": REQUIRES_MODULE.get(name),
                "gpu_only": name in GPU_ONLY,
            },
        )
    return files


@pytest.mark.parametrize(
    "example_file",
    [pytest.param(f, id=f["name"]) for f in get_example_files()],
)
def test_example(request: pytest.FixtureRequest, example_file: dict) -> None:
    """Run a single example script as a subprocess and check the outcome."""
    name = example_file["name"]
    path = example_file["path"]

    if not request.config.getoption("--run-examples"):
        pytest.skip(f"Skipping {name} since --run-examples not set")

    if example_file["skip_reason"] is not None:
        pytest.skip(f"Skipping {name}: {example_file['skip_reason']}")

    if example_file["gpu_only"] and not torch.cuda.is_available():
        pytest.skip(f"Example {name} requires a CUDA GPU")

    required_module = example_file["requires_module"]
    if (
        required_module is not None
        and importlib.util.find_spec(required_module) is None
    ):
        pytest.skip(f"Example {name} requires optional module {required_module!r}")

    env = dict(os.environ)
    if FULL_RUN:
        env.pop("FAST_TEST_MODE", None)
    else:
        env["FAST_TEST_MODE"] = "1"
    env.setdefault("MPLBACKEND", "Agg")

    try:
        proc = subprocess.run(  # noqa: S603 - trusted, repo-local example scripts
            [sys.executable, str(path)],
            cwd=str(path.parent),
            env=env,
            timeout=EXAMPLE_TIMEOUT_SECONDS,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        if FULL_RUN:
            pytest.fail(
                f"Example {name} did not complete within "
                f"{EXAMPLE_TIMEOUT_SECONDS}s (full run: a timeout is a failure)",
            )
        logger.info(
            "%s: ran %ss without error (smoke mode; completion not verified)",
            name,
            EXAMPLE_TIMEOUT_SECONDS,
        )
        return

    if proc.returncode != 0:
        output = (proc.stdout or b"").decode("utf-8", "replace")
        tail = "\n".join(output.strip().splitlines()[-100:])
        pytest.fail(f"Example {name} exited with code {proc.returncode}:\n{tail}")
