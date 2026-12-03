#  Copyright (c) Prior Labs GmbH 2026.

"""Tests for `InferenceConfig.SOFTMAX_SCALING_MAX_KEYS`."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
from numpy.random import default_rng

from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.errors import TabPFNValidationError
from tests.test_fit_from_preprocessed import (
    ModelType,
    _batch,
    _dataset,
    _forward_on_batch,
)

_NOT_GIVEN = object()


def _record_max_keys(monkeypatch: pytest.MonkeyPatch, estimator_cls: type) -> list[Any]:
    """Let the model take `softmax_scaling_max_keys`, and record what it gets."""
    X, y = _data()
    model_cls = type(estimator_cls(n_estimators=1, device="cpu").fit(X, y).models_[0])
    original_forward = model_cls.forward
    calls: list[Any] = []

    def forward(
        self: Any,
        *args: Any,
        softmax_scaling_max_keys: Any = _NOT_GIVEN,
        **kwargs: Any,
    ) -> Any:
        calls.append(softmax_scaling_max_keys)
        return original_forward(self, *args, **kwargs)

    # The engines pass only the keyword arguments that `forward` declares.
    original_signature = inspect.signature(original_forward)
    forward.__signature__ = original_signature.replace(  # type: ignore[attr-defined]
        parameters=[
            *original_signature.parameters.values(),
            inspect.Parameter(
                "softmax_scaling_max_keys",
                inspect.Parameter.KEYWORD_ONLY,
                default=None,
            ),
        ]
    )
    monkeypatch.setattr(model_cls, "forward", forward)
    return calls


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = default_rng(seed=0)
    X = rng.standard_normal((30, 3))
    return X, (X[:, 0] > 0).astype(int)


@pytest.mark.parametrize("estimator_cls", [TabPFNClassifier, TabPFNRegressor])
@pytest.mark.parametrize(
    "fit_mode", ["low_memory", "fit_preprocessors", "fit_with_cache"]
)
def test__softmax_scaling_max_keys__reaches_every_forward(
    monkeypatch: pytest.MonkeyPatch, estimator_cls: type, fit_mode: str
) -> None:
    X, y = _data()
    calls = _record_max_keys(monkeypatch, estimator_cls)

    estimator = estimator_cls(
        n_estimators=2,
        fit_mode=fit_mode,
        device="cpu",
        inference_config={"SOFTMAX_SCALING_MAX_KEYS": 7},
    )
    estimator.fit(X, y)
    estimator.predict(X[:4])
    # With `fit_with_cache`, this includes the forward that builds the cache.
    assert calls
    assert all(call == 7 for call in calls)

    calls.clear()
    estimator_cls(n_estimators=2, fit_mode=fit_mode, device="cpu").fit(X, y).predict(
        X[:4]
    )
    assert calls
    assert all(call is _NOT_GIVEN for call in calls)


@pytest.mark.parametrize("model_type", ["classifier", "regressor"])
def test__softmax_scaling_max_keys__reaches_the_fit_from_preprocessed_forward(
    monkeypatch: pytest.MonkeyPatch, model_type: ModelType
) -> None:
    estimator_cls = TabPFNClassifier if model_type == "classifier" else TabPFNRegressor
    calls = _record_max_keys(monkeypatch, estimator_cls)
    estimator = estimator_cls(
        n_estimators=2,
        device="cpu",
        fit_mode="batched",
        inference_config={"SOFTMAX_SCALING_MAX_KEYS": 7},
    )
    X, y = _dataset(model_type, seed=0, n_features=4, y_scale=1.0)

    _forward_on_batch(estimator, _batch(estimator, X, y, model_type))

    assert calls
    assert all(call == 7 for call in calls)


@pytest.mark.parametrize("estimator_cls", [TabPFNClassifier, TabPFNRegressor])
def test__softmax_scaling_max_keys__raises_for_a_model_without_it(
    estimator_cls: type,
) -> None:
    X, y = _data()
    estimator = estimator_cls(
        n_estimators=1, device="cpu", inference_config={"SOFTMAX_SCALING_MAX_KEYS": 7}
    )
    with pytest.raises(TabPFNValidationError, match="does not support"):
        estimator.fit(X, y)


def test__softmax_scaling_max_keys__raises_below_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _data()
    _record_max_keys(monkeypatch, TabPFNClassifier)
    estimator = TabPFNClassifier(
        n_estimators=1, device="cpu", inference_config={"SOFTMAX_SCALING_MAX_KEYS": 0}
    )
    with pytest.raises(TabPFNValidationError, match="at least 1"):
        estimator.fit(X, y)
