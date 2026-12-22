#  Copyright (c) Prior Labs GmbH 2026.

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution
from tabpfn.visualisation.regression_distribution import plot_regression_distribution

if TYPE_CHECKING:
    from types import ModuleType

    from tabpfn.regressor import FullOutputDict

EXAMPLE_PATH = (
    Path(__file__).parent.parent / "examples" / "plot_regression_distribution.py"
)


def _make_full_output(
    borders: torch.Tensor, logits: torch.Tensor | None = None
) -> FullOutputDict:
    criterion = FullSupportBarDistribution(borders)
    if logits is None:
        logits = torch.zeros(2, len(borders) - 1)
    return {
        "logits": logits,
        "criterion": criterion,
        "mean": criterion.mean(logits).numpy(),
        "median": criterion.median(logits).numpy(),
        "mode": criterion.mode(logits).numpy(),
        "quantiles": [],
    }


def _load_example_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "plot_regression_distribution_example", EXAMPLE_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_regression_distribution_example_saves_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    # This test only checks that a plot gets saved -- device coverage is
    # exercised elsewhere (test_regressor_interface.py). MPS on GitHub's
    # macOS runners has a flaky, unrealistically low memory ceiling
    # (`RuntimeError: MPS backend out of memory`, ~5 MiB) unrelated to this
    # example, so exclude it from "auto" the same way other tests do.
    monkeypatch.setenv("TABPFN_EXCLUDE_DEVICES", "mps")

    module = _load_example_module()
    output_path = tmp_path / "regression_distribution.png"
    module.main(output_path=str(output_path), show=False)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


@pytest.mark.parametrize("zoom_quantile", [1.0, 1.0 - 1e-8])
def test_plot_regression_distribution_handles_full_zoom_quantile(
    zoom_quantile: float,
) -> None:
    """zoom_quantile=1.0 (and values rounding to 1.0 in float32) stays finite."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    plt = pytest.importorskip("matplotlib.pyplot")

    pred = _make_full_output(torch.linspace(-3.0, 3.0, 51))
    ax_zoom = plot_regression_distribution(pred, zoom_quantile=zoom_quantile)
    ax_none = plot_regression_distribution(pred, zoom_quantile=None)
    try:
        assert np.all(np.isfinite(ax_zoom.get_xlim()))
        assert np.all(np.isfinite(ax_zoom.get_ylim()))
        assert ax_zoom.get_xlim() == pytest.approx(ax_none.get_xlim())
    finally:
        plt.close(ax_zoom.figure)
        plt.close(ax_none.figure)


@pytest.mark.parametrize("smooth", [0.005, 0.0])
def test_plot_regression_distribution_handles_zero_width_interior_bars(
    smooth: float,
) -> None:
    """Zero-width interior buckets do not produce NaN/Inf densities or axis limits."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    plt = pytest.importorskip("matplotlib.pyplot")

    borders = torch.cat(
        [torch.tensor([-1.0]), torch.zeros(10), torch.linspace(0.1, 5.0, 40)]
    )
    pred = _make_full_output(borders)
    ax = plot_regression_distribution(pred, smooth=smooth)
    try:
        assert np.all(np.isfinite(ax.get_xlim()))
        assert np.all(np.isfinite(ax.get_ylim()))
        density_line = ax.lines[0]
        ydata = np.asarray(density_line.get_ydata(), dtype=float)
        assert ydata.size == int((pred["criterion"].bucket_widths > 0).sum())
        assert np.all(np.isfinite(ydata))
    finally:
        plt.close(ax.figure)
