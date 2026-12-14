#  Copyright (c) Prior Labs GmbH 2026.

"""Run every script in ``examples/`` and check that it finishes without error.

Examples run with ``FAST_TEST_MODE=1``, which the slow ones read to shrink their
workload, and on the fast TabPFN-3.5 checkpoint like the rest of the test suite.
Each must then finish within ``EXAMPLE_TIMEOUT_SECONDS`` on a CPU runner; a
timeout fails the test.

Usage:
    uv run --no-sync pytest tests/test_examples.py --run-examples
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tabpfn.constants import ModelVersion

EXAMPLE_TIMEOUT_SECONDS = 60

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"

SKIP_EXAMPLES: dict[str, str] = {
    "sagemaker.py": "Requires an AWS SageMaker endpoint and AWS credentials",
}


def _example_params() -> list:
    return [
        pytest.param(
            path,
            id=path.name,
            marks=[pytest.mark.skip(reason=SKIP_EXAMPLES[path.name])]
            if path.name in SKIP_EXAMPLES
            else [],
        )
        for path in sorted(EXAMPLES_DIR.glob("*.py"))
    ]


@pytest.mark.parametrize("example", _example_params())
def test_example(request: pytest.FixtureRequest, example: Path) -> None:
    """Run one example script as a subprocess in fast mode."""
    if not request.config.getoption("--run-examples"):
        pytest.skip("--run-examples not set")

    env = {**os.environ, "FAST_TEST_MODE": "1", "MPLBACKEND": "Agg"}
    env.setdefault("TABPFN_MODEL_VERSION", ModelVersion.V3_5_FAST.value)

    try:
        proc = subprocess.run(  # noqa: S603 - trusted, repo-local example scripts
            [sys.executable, str(example)],
            cwd=str(example.parent),
            env=env,
            timeout=EXAMPLE_TIMEOUT_SECONDS,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"{example.name} did not finish within {EXAMPLE_TIMEOUT_SECONDS}s "
            "with FAST_TEST_MODE=1"
        )

    if proc.returncode != 0:
        output = proc.stdout.decode("utf-8", "replace")
        tail = "\n".join(output.strip().splitlines()[-100:])
        pytest.fail(f"{example.name} exited with code {proc.returncode}:\n{tail}")
