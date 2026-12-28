#  Copyright (c) Prior Labs GmbH 2026.

"""Test the inference engines."""

from __future__ import annotations

import functools
import types
from types import SimpleNamespace
from typing import Any, Literal, overload
from typing_extensions import override

import numpy as np
import pandas as pd
import pytest
import sklearn.datasets
import torch
from numpy.random import default_rng
from torch import Tensor, nn

from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.architectures import tabpfn_v2
from tabpfn.architectures.interface import (
    DEFAULT_ESTIMATOR_BATCH_BUDGET,
    Architecture,
    PerformanceOptions,
)
from tabpfn.architectures.kv_cache import KVCacheEntry
from tabpfn.architectures.shared import workarounds_mps_bugs
from tabpfn.architectures.shared.workarounds_mps_bugs import MpsSafeLinear
from tabpfn.architectures.tabpfn_v3 import TabPFNV3Cache
from tabpfn.base import create_inference_engine, get_embeddings
from tabpfn.errors import TabPFNValidationError
from tabpfn.inference import (
    InferenceEngineCachePreprocessing,
    InferenceEngineExplicitKVCache,
    InferenceEngineOnDemand,
    MultiDeviceInferenceEngine,
    _member_rows,
    _model_input_arguments,
    _model_input_device,
    _prepare_member_inputs,
    _prepare_model_inputs,
    _resolve_kv_cache_precision,
)
from tabpfn.preprocessing import (
    ClassifierEnsembleConfig,
    EnsembleConfig,
    PreprocessorConfig,
    generate_classification_ensemble_configs,
)
from tabpfn.preprocessing.clean import overwrite_fit_input
from tabpfn.preprocessing.ensemble import TabPFNEnsemblePreprocessor
from tabpfn.preprocessing.pipeline_interface import SharedColumnsTable
from tabpfn.preprocessing.torch import FeatureSchema, TorchSoftClipOutliers
from tabpfn.preprocessing.torch.member_rows import MemberRowSource
from tabpfn.regressor import _join_outputs
from tabpfn.settings import settings

from .utils import get_pytest_devices, get_pytest_devices_with_mps_marked_slow


class _TestModel(Architecture):
    estimator_batch_budget = DEFAULT_ESTIMATOR_BATCH_BUDGET

    def __init__(self) -> None:
        """Create a new instance."""
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.tensor(1.0))
        self.received_task_type: str | None = None

    @overload
    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: Literal[True] = True,
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        task_type: str | None = None,
    ) -> Tensor: ...

    @overload
    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: Literal[False],
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        task_type: str | None = None,
    ) -> dict[str, Tensor]: ...

    @override
    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: bool = True,
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        task_type: str | None = None,
    ) -> Tensor | dict[str, Tensor]:
        """Perform a forward pass, see doc string of `Architecture`."""
        assert isinstance(x, Tensor)
        assert isinstance(y, Tensor)
        self.received_task_type = task_type
        n_train = y.shape[0]
        # (test rows, batch, 1): each test row's feature sum plus the train rows'
        # mean feature sum, per batch element, so the output depends on both
        return x[n_train:].sum(-1, keepdim=True) + x[:n_train].sum(
            -1, keepdim=True
        ).mean(0, keepdim=True)

    @property
    @override
    def embedding_dim(self) -> int:
        return 2

    @property
    def features_per_group(self) -> int:
        return 2

    def reset_save_peak_mem_factor(self, factor: int | None = None) -> None:
        pass


class _TestModelLegacy(Architecture):
    estimator_batch_budget = DEFAULT_ESTIMATOR_BATCH_BUDGET

    """A test model whose forward pass doesn't have task_type argument."""

    def __init__(self) -> None:
        """Create a new instance."""
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: bool = True,
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
    ) -> Tensor | dict[str, Tensor]:
        del (
            only_return_standard_out,
            categorical_inds,
            performance_options,
        )
        """Perform a forward pass."""
        assert isinstance(x, Tensor)
        assert isinstance(y, Tensor)
        n_train = y.shape[0]
        # (test rows, batch, 1): each test row's feature sum plus the train rows'
        # mean feature sum, per batch element, so the output depends on both
        return x[n_train:].sum(-1, keepdim=True) + x[:n_train].sum(
            -1, keepdim=True
        ).mean(0, keepdim=True)

    @property
    @override
    def embedding_dim(self) -> int:
        return 2

    @property
    def features_per_group(self) -> int:
        return 2

    def reset_save_peak_mem_factor(self, factor: int | None = None) -> None:
        pass


class _TestModelWithKVCache(Architecture):
    estimator_batch_budget = DEFAULT_ESTIMATOR_BATCH_BUDGET

    """A test model that supports explicit KV cache forward kwargs.

    Counters track how often each path runs so tests can assert that the
    engine builds caches exactly once and reuses them on predict.
    """

    def __init__(self) -> None:
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.tensor(1.0))
        self.cache_build_count = 0
        self.cache_used_count = 0
        self.cache_build_task_type: str | None = None

    @override
    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: bool = True,
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        task_type: str | None = None,
        return_kv_cache: bool = False,
        kv_cache: TabPFNV3Cache | None = None,
        x_is_test_only: bool = False,
    ) -> Tensor | tuple[Tensor, TabPFNV3Cache]:
        assert isinstance(x, Tensor)
        assert isinstance(y, Tensor)
        n_train = y.shape[0]
        batch = x.shape[1]
        # (test rows, batch, 1): each test row's feature sum, per batch element. On
        # the test-only path x carries only test rows; a train-only call (e.g.
        # _build_cache) has no test rows and its output is discarded.
        test_x = x if x_is_test_only else x[n_train:]
        output = test_x.sum(-1, keepdim=True)
        if return_kv_cache:
            self.cache_build_count += 1
            self.cache_build_task_type = task_type
            # Build a dummy cache with a single KVCacheEntry, one batch position
            # per ensemble member in the batch
            dummy_kv = KVCacheEntry(
                key=torch.zeros(batch, n_train, 1, 1, device=x.device),
                value=torch.zeros(batch, n_train, 1, 1, device=x.device),
            )
            cache = TabPFNV3Cache(
                kv={0: dummy_kv},
                decoder_keys=torch.zeros(batch, n_train, 1, 1, device=x.device),
                train_shape=(batch, n_train),
            )
            return output, cache

        if kv_cache is not None:
            self.cache_used_count += 1

        return output

    @property
    @override
    def embedding_dim(self) -> int:
        return 2

    @property
    def features_per_group(self) -> int:
        return 2

    def reset_save_peak_mem_factor(self, factor: int | None = None) -> None:
        pass


class _TestModelWithKVCacheLegacy(_TestModelWithKVCache):
    """Like _TestModelWithKVCache, but without a task_type forward argument."""

    @override
    def forward(  # type: ignore[override]
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: bool = True,
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        return_kv_cache: bool = False,
        kv_cache: TabPFNV3Cache | None = None,
        x_is_test_only: bool = False,
    ) -> Tensor | tuple[Tensor, TabPFNV3Cache]:
        return super().forward(
            x,
            y,
            only_return_standard_out=only_return_standard_out,
            categorical_inds=categorical_inds,
            performance_options=performance_options,
            return_kv_cache=return_kv_cache,
            kv_cache=kv_cache,
            x_is_test_only=x_is_test_only,
        )


def test__cache_preprocessing__result_equal_in_serial_and_in_parallel() -> None:
    rng = default_rng(seed=0)
    n_train = 100
    n_features = 4
    n_classes = 3
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    X_test = rng.standard_normal(size=(2, n_features))

    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=5,
            n_classes=3,
            num_models=1,
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        # We want to test n_preprocessing_jobs>1 as this might mean the outputs are not
        # in the same order as the input configs, and we want to check that the parallel
        # evaluation code behaves correctly in this scenario.
        n_preprocessing_jobs=5,
    )
    engine = InferenceEngineCachePreprocessing(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[_TestModel()],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
        inference_mode=True,
    )

    engine.to([torch.device("cpu")], force_inference_dtype=None, dtype_byte_size=4)
    input_kwargs = {"autocast": False, "task_type": "multiclass"}
    outputs_sequential = list(engine.iter_outputs(X_test, **input_kwargs))
    engine.to(
        [torch.device("cpu"), torch.device("cpu")],
        force_inference_dtype=None,
        dtype_byte_size=4,
    )
    outputs_parallel = list(engine.iter_outputs(X_test, **input_kwargs))

    assert len(outputs_sequential) == len(outputs_parallel)
    for par_output, par_config in outputs_parallel:
        seq_output = _find_seq_output(par_config, outputs_sequential)
        assert isinstance(seq_output, Tensor)
        assert isinstance(par_output, Tensor)
        assert torch.allclose(seq_output, par_output)


def test__cache_preprocessing__with_outlier_removal() -> None:
    def get_outputs(
        outlier_removal_std: float | None = None,
    ) -> list[tuple[torch.Tensor | dict, EnsembleConfig]]:
        rng = default_rng(seed=0)
        n_train = 50
        n_features = 4
        n_classes = 3
        X_train = rng.standard_normal(size=(n_train, n_features))
        X_train[0:10] = 500  # outliers
        y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
        X_test = rng.standard_normal(size=(2, n_features))

        num_models = 1
        models = [_TestModel() for _ in range(num_models)]
        ensemble_preprocessor = TabPFNEnsemblePreprocessor(
            configs=_create_test_ensemble_configs(
                n_configs=5,
                n_classes=3,
                num_models=num_models,
                outlier_removal_std=outlier_removal_std,
            ),
            n_samples=X_train.shape[0],
            feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
            random_state=rng,
            n_preprocessing_jobs=1,
        )
        engine = InferenceEngineOnDemand(
            X_train,
            y_train,
            ensemble_preprocessor=ensemble_preprocessor,
            models=models,
            devices=[torch.device("cpu")],
            dtype_byte_size=4,
            force_inference_dtype=None,
            save_peak_mem=True,
        )
        engine.to([torch.device("cpu")], force_inference_dtype=None, dtype_byte_size=4)
        return list(engine.iter_outputs(X_test, autocast=False, task_type="multiclass"))

    outputs_outlier_removed = get_outputs(outlier_removal_std=1.0)
    outputs_outlier_not_removed = get_outputs(outlier_removal_std=None)

    assert len(outputs_outlier_removed) == len(outputs_outlier_not_removed)
    for outlier_removed_output, outlier_not_removed_output in zip(
        outputs_outlier_removed, outputs_outlier_not_removed, strict=True
    ):
        assert isinstance(outlier_removed_output[0], Tensor)
        assert isinstance(outlier_not_removed_output[0], Tensor)
        assert not torch.allclose(
            outlier_removed_output[0], outlier_not_removed_output[0]
        )


def test__on_demand__result_equal_in_serial_and_in_parallel() -> None:
    rng = default_rng(seed=0)
    n_train = 100
    n_features = 4
    n_classes = 3
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    X_test = rng.standard_normal(size=(2, n_features))

    num_models = 3
    models = [_TestModel() for _ in range(num_models)]
    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=5,
            n_classes=3,
            num_models=num_models,
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        # We want to test n_preprocessing_jobs>1 as this might mean the outputs are not
        # in the same order as the input configs, and we want to check that the parallel
        # evaluation code behaves correctly in this scenario.
        n_preprocessing_jobs=5,
    )
    engine = InferenceEngineOnDemand(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=models,
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
    )

    engine.to([torch.device("cpu")], force_inference_dtype=None, dtype_byte_size=4)
    input_kwargs = {"autocast": False, "task_type": "multiclass"}
    outputs_sequential = list(engine.iter_outputs(X_test, **input_kwargs))
    engine.to(
        [torch.device("cpu"), torch.device("cpu")],
        force_inference_dtype=None,
        dtype_byte_size=4,
    )
    outputs_parallel = list(engine.iter_outputs(X_test, **input_kwargs))

    assert len(outputs_sequential) == len(outputs_parallel)
    for par_output, par_config in outputs_parallel:
        seq_output = _find_seq_output(par_config, outputs_sequential)
        assert isinstance(seq_output, Tensor)
        assert isinstance(par_output, Tensor)
        assert torch.allclose(seq_output, par_output)


@pytest.mark.parametrize(
    ("model_cls", "task_type"),
    [
        (_TestModel, "multiclass"),
        (_TestModel, "regression"),
        (_TestModelLegacy, "multiclass"),
        (_TestModelLegacy, "regression"),
    ],
)
def test__iter_outputs__task_type_forwarded(
    model_cls: type[_TestModel | _TestModelLegacy],
    task_type: str,
) -> None:
    """task_type is forwarded to model.forward only when the model expects it."""
    rng = default_rng(seed=0)
    n_train = 50
    n_features = 4
    n_classes = 3
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    X_test = rng.standard_normal(size=(2, n_features))

    model = model_cls()
    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=2, n_classes=n_classes, num_models=1
        ),
        random_state=rng,
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        n_preprocessing_jobs=1,
    )
    engine = InferenceEngineOnDemand(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[model],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
    )
    engine.to([torch.device("cpu")], force_inference_dtype=None, dtype_byte_size=4)
    outputs = list(engine.iter_outputs(X_test, autocast=False, task_type=task_type))
    assert len(outputs) > 0

    if isinstance(model, _TestModel):
        assert model.received_task_type == task_type
    else:
        # Models without task_type in forward should still produce outputs
        assert all(isinstance(out, Tensor) for out, _ in outputs)


def _create_test_ensemble_configs(
    n_configs: int,
    n_classes: int,
    num_models: int,
    outlier_removal_std: float | None = None,
) -> list[ClassifierEnsembleConfig]:
    preprocessor_configs = [
        PreprocessorConfig(
            "quantile_uni_coarse",
            append_original="auto",
            categorical_name="ordinal_very_common_categories_shuffled",
            global_transformer_name="svd",
            max_features_per_estimator=500,
        ),
        PreprocessorConfig(
            "none",
            categorical_name="numeric",
            max_features_per_estimator=500,
        ),
    ]
    return generate_classification_ensemble_configs(
        num_estimators=n_configs,
        add_fingerprint_feature=True,
        polynomial_features="all",
        feature_shift_decoder="shuffle",
        preprocessor_configs=preprocessor_configs,
        class_shift_method=None,
        n_classes=n_classes,
        random_state=0,
        num_models=num_models,
        outlier_removal_std=outlier_removal_std,
    )


def _find_seq_output(
    config: EnsembleConfig,
    outputs_sequential: list[tuple[Tensor | dict, EnsembleConfig]],
) -> Tensor | dict:
    """Find the sequential output corresponding to the given config.

    The configs are not hashable, so we have to resort to this search method.
    """
    for output, trial_config in outputs_sequential:
        if trial_config == config:
            return output

    return pytest.fail(f"Parallel config was not found in sequential configs: {config}")


def test__explicit_kv_cache__produces_outputs() -> None:
    """Engine builds one cache per ensemble member and reuses each on predict."""
    rng = default_rng(seed=0)
    n_train = 50
    n_features = 4
    n_classes = 3
    n_configs = 3
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    X_test = rng.standard_normal(size=(2, n_features))

    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=n_configs,
            n_classes=n_classes,
            num_models=1,
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        n_preprocessing_jobs=1,
    )
    model = _TestModelWithKVCache()
    engine = InferenceEngineExplicitKVCache(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[model],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
        autocast=False,
        task_type="multiclass",
    )
    # _build_cache runs once per group of members sharing a prepared shape; the
    # two preprocessor configs give two shapes, so two caches for three members.
    assert len(engine.kv_caches) == len(engine.cache_groups) == 2
    assert sorted(i for group in engine.cache_groups for i in group) == list(
        range(n_configs)
    )
    assert model.cache_build_count == len(engine.kv_caches)
    assert model.cache_used_count == 0

    outputs = list(engine.iter_outputs(X_test, autocast=False, task_type="multiclass"))
    assert len(outputs) == n_configs
    for output, _config in outputs:
        assert isinstance(output, Tensor)
    # Predict consumed each cache once and did not rebuild any of them.
    assert model.cache_build_count == len(engine.kv_caches)
    assert model.cache_used_count == len(engine.kv_caches)


def test__explicit_kv_cache__drops_member_train_features_after_build() -> None:
    """The caches replace each member's X_train, so the engine does not keep it.

    y_train is still read on every predict, so it stays.
    """
    rng = default_rng(seed=0)
    n_train = 50
    n_features = 4
    n_classes = 3
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    X_test = rng.standard_normal(size=(2, n_features))

    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=2,
            n_classes=n_classes,
            num_models=1,
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        n_preprocessing_jobs=1,
    )
    engine = InferenceEngineExplicitKVCache(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[_TestModelWithKVCache()],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
        autocast=False,
        task_type="multiclass",
    )

    assert all(member.X_train is None for member in engine.ensemble_members)
    assert all(member.y_train is not None for member in engine.ensemble_members)
    outputs = list(engine.iter_outputs(X_test, autocast=False, task_type="multiclass"))
    assert len(outputs) == len(engine.ensemble_members)


def test__prepare_member_inputs__forced_dtype__holds_after_gpu_preprocessing() -> None:
    """A pipeline that returns float32 still gives the model the forced dtype."""

    def upcasting_pipeline(X: Tensor, feature_schema: FeatureSchema, **_: Any) -> Any:
        return types.SimpleNamespace(
            x=X.to(torch.float32), feature_schema=feature_schema
        )

    member = types.SimpleNamespace(
        X_train=np.ones((5, 3), dtype=np.float32),
        y_train=np.zeros(5),
        gpu_preprocessor=upcasting_pipeline,
        feature_schema=FeatureSchema.from_only_categorical_indices([], 3),
    )

    X, y, _ = _prepare_member_inputs(
        member,  # type: ignore[arg-type]
        np.empty((0, 3), np.float32),
        torch.device("cpu"),
        torch.float16,
        _DeviceInputModel(),
    )

    assert X.dtype == torch.float16
    assert y.dtype == torch.float16


@pytest.mark.parametrize(
    ("force_inference_dtype", "preprocessing_dtype"),
    [
        (None, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
        (torch.float64, torch.float64),
    ],
)
def test__prepare_member_inputs__forced_dtype__gpu_preprocessing_dtype(
    force_inference_dtype: torch.dtype | None, preprocessing_dtype: torch.dtype
) -> None:
    received: list[Tensor] = []

    def recording_pipeline(X: Tensor, feature_schema: FeatureSchema, **_: Any) -> Any:
        received.append(X.clone())
        return types.SimpleNamespace(x=X, feature_schema=feature_schema)

    # Distinct in float32, equal once rounded to bfloat16.
    X_train = np.array([[1000.0], [1001.0], [1002.0]], dtype=np.float32)
    member = types.SimpleNamespace(
        X_train=X_train,
        y_train=np.zeros(3),
        gpu_preprocessor=recording_pipeline,
        feature_schema=FeatureSchema.from_only_categorical_indices([], 1),
    )

    X, y, _ = _prepare_member_inputs(
        member,  # type: ignore[arg-type]
        np.empty((0, 1), np.float32),
        torch.device("cpu"),
        force_inference_dtype,
        _DeviceInputModel(),
    )

    assert received[0].dtype == preprocessing_dtype
    torch.testing.assert_close(
        received[0][:, 0], torch.as_tensor(X_train).to(preprocessing_dtype)
    )
    assert X.dtype == y.dtype == (force_inference_dtype or torch.float32)


@pytest.mark.parametrize(
    "engine_cls",
    [
        InferenceEngineOnDemand,
        InferenceEngineCachePreprocessing,
        InferenceEngineExplicitKVCache,
    ],
)
def test__engines__bfloat16__run_the_gpu_preprocessing_with_fingerprints(
    engine_cls: type[MultiDeviceInferenceEngine],
) -> None:
    rng = default_rng(seed=0)
    n_train, n_features = 30, 4
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=2, size=(n_train, 1))
    X_test = rng.standard_normal(size=(5, n_features))
    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(n_configs=2, n_classes=2, num_models=1),
        n_samples=n_train,
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        n_preprocessing_jobs=1,
        enable_gpu_preprocessing=True,
        keep_fitted_cache=engine_cls is InferenceEngineExplicitKVCache,
    )
    kwargs_by_engine: dict[type, dict[str, Any]] = {
        InferenceEngineOnDemand: {},
        InferenceEngineCachePreprocessing: {"inference_mode": True},
        InferenceEngineExplicitKVCache: {"autocast": False, "task_type": "multiclass"},
    }
    engine = engine_cls(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[_TestModelWithKVCache()],
        devices=[torch.device("cpu")],
        dtype_byte_size=2,
        force_inference_dtype=torch.bfloat16,
        save_peak_mem=True,
        **kwargs_by_engine[engine_cls],
    )

    outputs = list(engine.iter_outputs(X_test, autocast=False, task_type="multiclass"))

    assert len(outputs) == 2
    for output, _ in outputs:
        assert isinstance(output, Tensor)
        assert output.dtype == torch.bfloat16
        assert torch.isfinite(output).all()


def test__explicit_kv_cache__outlier_removal__fits_a_block_of_columns_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache build preprocesses the train rows in place, a block at a time."""
    rng = default_rng(seed=0)
    n_train = 50
    X_train = rng.standard_normal(size=(n_train, 4))
    y_train = rng.integers(low=0, high=2, size=(n_train, 1))
    # One column per block.
    monkeypatch.setattr(
        "tabpfn.preprocessing.torch.pipeline_interface.IN_PLACE_BLOCK_BYTES",
        n_train * 4,
    )
    fitted_widths: list[int] = []
    fit = TorchSoftClipOutliers.fit

    def recording_fit(
        self: TorchSoftClipOutliers, x: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        fitted_widths.append(x.shape[-1])
        return fit(self, x)

    monkeypatch.setattr(TorchSoftClipOutliers, "fit", recording_fit)

    InferenceEngineExplicitKVCache(
        X_train,
        y_train,
        ensemble_preprocessor=TabPFNEnsemblePreprocessor(
            configs=_create_test_ensemble_configs(
                n_configs=2, n_classes=2, num_models=1, outlier_removal_std=1.0
            ),
            n_samples=n_train,
            feature_schema=FeatureSchema.from_only_categorical_indices([], 4),
            random_state=rng,
            n_preprocessing_jobs=1,
        ),
        models=[_TestModelWithKVCache()],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
        autocast=False,
        task_type="multiclass",
    )

    assert fitted_widths
    assert max(fitted_widths) == 1


@pytest.mark.parametrize(
    ("model_cls", "task_type"),
    [
        (_TestModelWithKVCache, "multiclass"),
        (_TestModelWithKVCache, "regression"),
        (_TestModelWithKVCacheLegacy, "multiclass"),
        (_TestModelWithKVCacheLegacy, "regression"),
    ],
)
def test__explicit_kv_cache__task_type_forwarded_to_cache_build(
    model_cls: type[_TestModelWithKVCache],
    task_type: str,
) -> None:
    """task_type reaches the cache build only when the model expects it."""
    rng = default_rng(seed=0)
    n_train = 50
    n_features = 4
    n_classes = 3
    n_configs = 2
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))

    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=n_configs,
            n_classes=n_classes,
            num_models=1,
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        n_preprocessing_jobs=1,
    )
    model = model_cls()
    engine = InferenceEngineExplicitKVCache(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[model],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
        autocast=False,
        task_type=task_type,
    )

    assert model.cache_build_count == n_configs
    assert len(engine.kv_caches) == n_configs
    if type(model) is _TestModelWithKVCache:
        assert model.cache_build_task_type == task_type
    else:
        # Models without task_type in forward still build their caches.
        assert model.cache_build_task_type is None


@pytest.mark.parametrize("device", get_pytest_devices())
def test__explicit_kv_cache__keep_on_device_reuses_tensors(device: str) -> None:
    """keep_cache_on_device=True reuses the on-device cache tensors across calls.

    Placement for the True/False modes is covered via the public API in
    ``test__public_keep_cache_on_device__controls_cache_placement``. This
    engine-level test guards the distinct optimization that True buys: repeated
    ``predict`` calls must not re-transfer the cache (``Tensor.to(device)`` is a
    no-op when already on the device), so the underlying storage is unchanged.
    """
    rng = default_rng(seed=0)
    n_train = 50
    n_features = 4
    n_classes = 3
    n_configs = 2
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    X_test = rng.standard_normal(size=(2, n_features))

    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=n_configs,
            n_classes=n_classes,
            num_models=1,
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        n_preprocessing_jobs=1,
    )
    model = _TestModelWithKVCache()
    engine = InferenceEngineExplicitKVCache(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[model],
        devices=[torch.device(device)],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem="auto",
        autocast=False,
        task_type="multiclass",
        keep_cache_on_device=True,
    )
    assert model.cache_build_count == n_configs

    # First predict call — caches move to device and stay there.
    outputs_first = list(
        engine.iter_outputs(X_test, autocast=False, task_type="multiclass")
    )
    assert len(outputs_first) == n_configs
    assert model.cache_build_count == n_configs
    assert model.cache_used_count == n_configs

    # Snapshot underlying tensor storage after the first predict.
    first_ptrs = [cache.kv[0].key.data_ptr() for cache in engine.kv_caches]

    # Second predict call — still no rebuild, caches reused in place.
    outputs_second = list(
        engine.iter_outputs(X_test, autocast=False, task_type="multiclass")
    )
    assert len(outputs_second) == n_configs
    assert model.cache_build_count == n_configs
    assert model.cache_used_count == 2 * n_configs

    second_ptrs = [cache.kv[0].key.data_ptr() for cache in engine.kv_caches]
    assert first_ptrs == second_ptrs, (
        "keep_cache_on_device=True must reuse on-device cache tensors, "
        "not re-transfer them on each predict call"
    )


@pytest.mark.parametrize("device", get_pytest_devices_with_mps_marked_slow())
@pytest.mark.parametrize("keep_cache_on_device", [False, True])
@pytest.mark.parametrize("estimator_cls", [TabPFNClassifier, TabPFNRegressor])
def test__public_keep_cache_on_device__controls_cache_placement(
    estimator_cls: type, *, keep_cache_on_device: bool, device: str
) -> None:
    """The public keep_cache_on_device arg controls where KV caches are stored.

    Exercises the full public path with the real model: constructor ->
    ``fit`` -> ``create_inference_engine`` -> ``InferenceEngineExplicitKVCache``.
    With ``keep_cache_on_device=True`` each cache stays on the build device;
    with ``False`` each cache is offloaded to CPU. On the GPU CI job
    (``TABPFN_EXCLUDE_DEVICES`` drops cpu/mps) ``device="cuda"`` so the True/False
    placement is genuinely distinguished; on CPU jobs it is an end-to-end smoke
    test. ``.key`` is the (int8) tensor on both the quantized and plain cache
    entries, so the placement check holds either way.
    """
    rng = default_rng(seed=0)
    n_samples, n_features = 30, 4
    X = rng.standard_normal((n_samples, n_features))
    if estimator_cls is TabPFNClassifier:
        y = (X[:, 0] > 0).astype(int)  # guaranteed two classes
    else:
        y = rng.standard_normal(n_samples)

    est = estimator_cls(
        fit_mode="fit_with_cache",
        keep_cache_on_device=keep_cache_on_device,
        n_estimators=2,
        device=device,
    )
    est.fit(X, y)

    # The public arg reached the explicit-KV-cache engine.
    assert isinstance(est.executor_, InferenceEngineExplicitKVCache)
    assert est.executor_.keep_cache_on_device is keep_cache_on_device

    # True keeps caches on the build device; False offloads them to CPU.
    expected_device = device if keep_cache_on_device else "cpu"
    for cache in est.executor_.kv_caches:
        for entry in cache.kv.values():
            assert entry.key is not None
            assert entry.key.device.type == expected_device

    # Prediction still works end-to-end (caches moved to device on demand).
    preds = est.predict(X[:5])
    assert len(preds) == 5


class _TestModelWithLinear(_TestModelWithKVCache):
    """A test model with Linear layers that also supports the KV-cache forward."""

    def __init__(self) -> None:
        """Create a new instance."""
        super().__init__()
        self.linear = nn.Linear(2, 3, bias=True)
        self.linear_no_bias = nn.Linear(3, 2, bias=False)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires the MPS backend"
)
@pytest.mark.parametrize(
    "fit_mode", ["low_memory", "fit_preprocessors", "fit_with_cache"]
)
def test__init__mps_target_device__applies_mps_linear_bug_workaround(
    fit_mode: Literal["low_memory", "fit_preprocessors", "fit_with_cache"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving an engine to MPS replaces Linears with MpsSafeLinear.

    See tabpfn.architectures.shared.workarounds_mps_bugs.
    """
    monkeypatch.setattr(workarounds_mps_bugs, "_mps_linear_bias_is_buggy", lambda: True)
    rng = default_rng(seed=0)
    X_train = rng.standard_normal((20, 4))
    y_train = rng.integers(0, 3, (20, 1))
    mps = torch.device("mps")
    engine = create_inference_engine(
        fit_mode=fit_mode,
        X_train=X_train,
        y_train=y_train,
        ensemble_preprocessor=TabPFNEnsemblePreprocessor(
            configs=_create_test_ensemble_configs(
                n_configs=2, n_classes=3, num_models=1
            ),
            n_samples=X_train.shape[0],
            feature_schema=FeatureSchema.from_only_categorical_indices([], 4),
            random_state=rng,
            n_preprocessing_jobs=1,
        ),
        models=[_TestModelWithLinear()],
        devices_=[mps],
        byte_size=4,
        forced_inference_dtype_=None,
        memory_saving_mode=True,
        use_autocast_=False,
        task_type="multiclass",
        inference_mode=True,
    )

    engine.to([torch.device(mps)], force_inference_dtype=None, dtype_byte_size=4)

    assert isinstance(engine, MultiDeviceInferenceEngine)
    model = engine.model_caches[0].get(torch.device(mps))
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    bias_linears = [m for m in linears if m.bias is not None]
    no_bias_linears = [m for m in linears if m.bias is None]

    assert bias_linears, "expected at least one bias-enabled Linear"
    assert all(isinstance(m, MpsSafeLinear) for m in bias_linears)
    assert all(type(m) is nn.Linear for m in no_bias_linears)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires the MPS backend"
)
@pytest.mark.parametrize(
    "fit_mode", ["low_memory", "fit_preprocessors", "fit_with_cache"]
)
def test__to__mps_target_device__applies_mps_linear_bug_workaround(
    fit_mode: Literal["low_memory", "fit_preprocessors", "fit_with_cache"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving an engine to MPS replaces Linears with MpsSafeLinear.

    See tabpfn.architectures.shared.workarounds_mps_bugs.
    """
    monkeypatch.setattr(workarounds_mps_bugs, "_mps_linear_bias_is_buggy", lambda: True)
    rng = default_rng(seed=0)
    X_train = rng.standard_normal((20, 4))
    y_train = rng.integers(0, 3, (20, 1))
    engine = create_inference_engine(
        fit_mode=fit_mode,
        X_train=X_train,
        y_train=y_train,
        ensemble_preprocessor=TabPFNEnsemblePreprocessor(
            configs=_create_test_ensemble_configs(
                n_configs=2, n_classes=3, num_models=1
            ),
            n_samples=X_train.shape[0],
            feature_schema=FeatureSchema.from_only_categorical_indices([], 4),
            random_state=rng,
            n_preprocessing_jobs=1,
        ),
        models=[_TestModelWithLinear()],
        devices_=[torch.device("cpu")],
        byte_size=4,
        forced_inference_dtype_=None,
        memory_saving_mode=True,
        use_autocast_=False,
        task_type="multiclass",
        inference_mode=True,
    )

    mps = torch.device("mps")
    engine.to([torch.device(mps)], force_inference_dtype=None, dtype_byte_size=4)

    assert isinstance(engine, MultiDeviceInferenceEngine)
    model = engine.model_caches[0].get(torch.device(mps))
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    bias_linears = [m for m in linears if m.bias is not None]
    no_bias_linears = [m for m in linears if m.bias is None]

    assert bias_linears, "expected at least one bias-enabled Linear"
    assert all(isinstance(m, MpsSafeLinear) for m in bias_linears)
    assert all(type(m) is nn.Linear for m in no_bias_linears)


@pytest.mark.parametrize("device", get_pytest_devices())
@pytest.mark.parametrize("estimator", ["classifier", "regressor"])
def test__kv_cache_chunking__matches_unchunked(
    estimator: str,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked cached inference must equal unchunked inference.

    We run in float64 so the only remaining
    differences are sub-tolerance floating-point rounding (in lower precisions
    GEMM rounding across differing batch sizes can accumulate beyond tolerance).
    """
    if torch.device(device).type == "mps":
        pytest.skip("float64 inference is not supported on MPS")

    # n_test must exceed the chunk size, and not be a multiple of it, so that
    # chunking actually triggers and the final (ragged) chunk is exercised.
    n_train, n_test, chunk = 32, 37, 8

    if estimator == "classifier":
        X, y = sklearn.datasets.make_classification(
            n_samples=n_train + n_test,
            n_features=5,
            n_informative=3,
            n_classes=3,
            random_state=0,
        )
        model = TabPFNClassifier(
            n_estimators=1,
            random_state=42,
            device=device,
            inference_precision=torch.float64,
            fit_mode="fit_with_cache",
        )

        def predict(m, x) -> np.ndarray:
            return m.predict_proba(x)
    else:
        X, y, _ = sklearn.datasets.make_regression(
            n_samples=n_train + n_test,
            n_features=5,
            random_state=0,
            coef=True,
        )
        model = TabPFNRegressor(
            n_estimators=1,
            random_state=42,
            device=device,
            inference_precision=torch.float64,
            fit_mode="fit_with_cache",
        )

        def predict(m, x) -> np.ndarray:
            return m.predict(x, output_type="mean")

    X_train, X_test = X[:n_train], X[n_train:]
    y_train = y[:n_train]
    model.fit(X_train, y_train)

    # Reference: chunking disabled -> a single forward pass over all test rows.
    monkeypatch.setattr(settings.tabpfn, "max_batched_test_rows", 0)
    pred_unchunked = predict(model, X_test)

    # Chunked: several forward passes over test-row chunks, then concatenated.
    monkeypatch.setattr(settings.tabpfn, "max_batched_test_rows", chunk)
    pred_chunked = predict(model, X_test)

    np.testing.assert_allclose(pred_chunked, pred_unchunked, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", get_pytest_devices())
def test__kv_cache__embeddings_test_only_and_chunk_safe(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cached path serves test embeddings only, and chunking must not inflate them.

    The cache holds the ICL KV pairs and the projected decoder keys, not the train
    embeddings, so ``data_source="train"`` is rejected outright rather than
    returning something empty or stale. Test embeddings are test-indexed and get
    concatenated across chunks, so the merge must not multiply their row count.
    """
    if torch.device(device).type == "mps":
        pytest.skip("float64 inference is not supported on MPS")

    n_train, n_test, chunk = 32, 37, 8
    X, y = sklearn.datasets.make_classification(
        n_samples=n_train + n_test, n_features=5, n_informative=3, random_state=0
    )
    model = TabPFNClassifier(
        n_estimators=1,
        random_state=42,
        device=device,
        inference_precision=torch.float64,
        fit_mode="fit_with_cache",
    )
    model.fit(X[:n_train], y[:n_train])
    X_test = X[n_train:]

    monkeypatch.setattr(settings.tabpfn, "max_batched_test_rows", chunk)
    with pytest.raises(
        TabPFNValidationError, match='not supported with fit_mode="fit_with_cache"'
    ):
        get_embeddings(model, X_test, data_source="train")

    test_emb = get_embeddings(model, X_test, data_source="test")
    assert test_emb.shape[-2] == n_test


def _assert_regression_outputs_close(blocked, single) -> None:
    if isinstance(blocked, dict):
        assert blocked.keys() == single.keys()
        for key in blocked:
            _assert_regression_outputs_close(blocked[key], single[key])
    elif isinstance(blocked, list):
        assert len(blocked) == len(single)
        for b, s in zip(blocked, single, strict=True):
            np.testing.assert_allclose(b, s, rtol=1e-10, atol=1e-10)
    else:
        assert blocked.shape == single.shape
        np.testing.assert_allclose(blocked, single, rtol=1e-10, atol=1e-10)


def _count_aggregations(
    model: TabPFNRegressor, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
    """Record the number of test rows of each `_aggregate_cleaned_logits` call."""
    rows: list[int] = []
    original = model._aggregate_cleaned_logits

    def spy(X, **kwargs):  # noqa: ANN202
        rows.append(len(X))
        return original(X, **kwargs)

    monkeypatch.setattr(model, "_aggregate_cleaned_logits", spy)
    return rows


@pytest.mark.parametrize("device", get_pytest_devices())
@pytest.mark.parametrize("mixed_input", [False, True])
def test__regressor_predict_row_blocks__match_single_pass(
    device: str,
    mixed_input: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached regression predicted in row blocks must equal one pass.

    Several estimators cover the sum over the ensemble and the members with a
    target transform. The mixed input adds a string categorical column and a
    numeric column that is NaN for a whole block.
    """
    if torch.device(device).type == "mps":
        pytest.skip("float64 inference is not supported on MPS")

    n_train, n_test, block = 32, 37, 8
    X, y, _ = sklearn.datasets.make_regression(
        n_samples=n_train + n_test, n_features=5, random_state=0, coef=True
    )
    if mixed_input:
        X = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
        X["cat"] = np.array(["a", "b", "c"])[np.arange(len(X)) % 3]
        X.loc[n_train : n_train + block - 1, "f0"] = np.nan
        X.loc[::7, "f1"] = np.nan
    model = TabPFNRegressor(
        n_estimators=4,
        random_state=42,
        device=device,
        inference_precision=torch.float64,
        fit_mode="fit_with_cache",
    )
    model.fit(X[:n_train], y[:n_train])
    X_test = X[n_train:]

    for output_type in ["mean", "median", "mode", "quantiles", "main"]:
        monkeypatch.setattr(settings.tabpfn, "max_regressor_predict_rows", 0)
        single = model.predict(X_test, output_type=output_type)

        monkeypatch.setattr(settings.tabpfn, "max_regressor_predict_rows", block)
        rows = _count_aggregations(model, monkeypatch)
        blocked = model.predict(X_test, output_type=output_type)
        monkeypatch.undo()

        assert rows == [8, 8, 8, 8, 5]
        _assert_regression_outputs_close(blocked, single)


def test__regressor_predict_row_blocks__sum_forward_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The forward-time metric covers every block and resets between calls."""
    n_train, n_test, block = 32, 37, 8
    X, y = sklearn.datasets.make_regression(
        n_samples=n_train + n_test, n_features=5, random_state=0
    )
    model = TabPFNRegressor(
        n_estimators=2, random_state=42, device="cpu", fit_mode="fit_with_cache"
    )
    model.fit(X[:n_train], y[:n_train])
    metrics = model.executor_._speed_metrics
    monkeypatch.setattr(settings.tabpfn, "max_regressor_predict_rows", block)

    original = model._aggregate_cleaned_logits
    per_block: list[float] = []

    def spy(X, **kwargs):  # noqa: ANN202
        out = original(X, **kwargs)
        per_block.append(metrics["predict_model_forward_seconds"])
        return out

    monkeypatch.setattr(model, "_aggregate_cleaned_logits", spy)

    for _ in range(2):
        per_block.clear()
        model.predict(X[n_train:])
        assert len(per_block) == 5
        assert metrics["predict_model_forward_seconds"] == pytest.approx(sum(per_block))


@pytest.mark.parametrize(
    ("fit_mode", "output_type"),
    [("fit_preprocessors", "mean"), ("fit_with_cache", "full")],
)
def test__regressor_predict_row_blocks__single_pass_outside_their_scope(
    fit_mode: str, output_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uncached fit modes and output_type="full" keep the single pass.

    Uncached modes would re-encode the context per block; "full" returns the
    logits of every row.
    """
    n_train, n_test = 32, 37
    X, y = sklearn.datasets.make_regression(
        n_samples=n_train + n_test, n_features=5, random_state=0
    )
    model = TabPFNRegressor(
        n_estimators=2, random_state=42, device="cpu", fit_mode=fit_mode
    )
    model.fit(X[:n_train], y[:n_train])

    monkeypatch.setattr(settings.tabpfn, "max_regressor_predict_rows", 8)
    rows = _count_aggregations(model, monkeypatch)
    out = model.predict(X[n_train:], output_type=output_type)

    assert rows == [n_test]
    if output_type == "full":
        assert out["logits"].shape[0] == n_test


def test__join_outputs__joins_every_output_shape() -> None:
    a, b = np.arange(3.0), np.arange(3.0, 5.0)
    np.testing.assert_array_equal(_join_outputs([a, b], "mean"), np.arange(5.0))

    joined = _join_outputs([[a, a + 10], [b, b + 10]], "quantiles")
    assert len(joined) == 2
    np.testing.assert_array_equal(joined[1], np.arange(5.0) + 10)

    part = {"mean": a, "median": a, "mode": a, "quantiles": [a]}
    other = {"mean": b, "median": b, "mode": b, "quantiles": [b]}
    main = _join_outputs([part, other], "main")
    for key in ("mean", "median", "mode"):
        np.testing.assert_array_equal(main[key], np.arange(5.0))
    np.testing.assert_array_equal(main["quantiles"][0], np.arange(5.0))

    with pytest.raises(ValueError, match="full"):
        _join_outputs([part, other], "full")


class _TestModelRecordingCacheOptions(_TestModelWithKVCache):
    """Records the performance options its cache builds receive."""

    def __init__(self) -> None:
        super().__init__()
        self.cache_build_options: list[PerformanceOptions | None] = []

    @override
    def get_supported_kv_cache_precisions(self) -> tuple[str, ...]:
        return ("auto", "int8", "fp8", "adaptive", "int4")

    @override
    def forward(self, x, y, **kwargs) -> Tensor | tuple[Tensor, TabPFNV3Cache]:
        if kwargs.get("return_kv_cache"):
            self.cache_build_options.append(kwargs.get("performance_options"))
        return super().forward(x, y, **kwargs)


def _cache_build_options(**engine_kwargs: Any) -> PerformanceOptions:
    """The performance options a `fit_with_cache` engine builds its one cache with."""
    rng = default_rng(seed=0)
    n_train, n_features, n_classes = 50, 4, 3
    X_train = rng.standard_normal(size=(n_train, n_features))
    y_train = rng.integers(low=0, high=n_classes - 1, size=(n_train, 1))
    ensemble_preprocessor = TabPFNEnsemblePreprocessor(
        configs=_create_test_ensemble_configs(
            n_configs=1, n_classes=n_classes, num_models=1
        ),
        n_samples=X_train.shape[0],
        feature_schema=FeatureSchema.from_only_categorical_indices([], n_features),
        random_state=rng,
        n_preprocessing_jobs=1,
    )
    model = _TestModelRecordingCacheOptions()
    InferenceEngineExplicitKVCache(
        X_train,
        y_train,
        ensemble_preprocessor=ensemble_preprocessor,
        models=[model],
        devices=[torch.device("cpu")],
        dtype_byte_size=4,
        force_inference_dtype=None,
        save_peak_mem=True,
        autocast=False,
        task_type="multiclass",
        **engine_kwargs,
    )

    (options,) = model.cache_build_options
    assert options is not None
    return options


@pytest.mark.parametrize(
    ("precision", "dtype", "follows_grid"),
    [
        ("adaptive", torch.int8, True),
        ("int8", torch.int8, False),
        ("int4", torch.uint8, False),
        ("auto", None, False),
    ],
)
def test__explicit_kv_cache__precision__reaches_the_cache_build(
    precision: str,
    dtype: torch.dtype | None,
    follows_grid: bool,
) -> None:
    """The "adaptive" option stores int8 unless a backend's grid applies."""
    options = _cache_build_options(kv_cache_precision=precision)

    assert options.kv_cache_dtype == dtype
    assert options.kv_cache_follows_attention_grid is follows_grid


@pytest.mark.parametrize("on_host", [None, True, False])
def test__explicit_kv_cache__on_host__reaches_the_cache_build(
    on_host: bool | None,
) -> None:
    assert _cache_build_options(kv_cache_on_host=on_host).kv_cache_on_host is on_host


def test__resolve_kv_cache_precision__unsupported__raises_except_adaptive() -> None:
    """int8 on a v2 architecture (which cannot quantize) raises; adaptive is 'auto'."""
    arch = tabpfn_v2.get_architecture(
        tabpfn_v2.TabPFNV2Config(
            max_num_classes=10,
            num_buckets=5,
            emsize=192,
            nlayers=1,
            nhead=6,
            features_per_group=2,
            seed=0,
        ),
    )
    with pytest.raises(ValueError, match="not supported"):
        _resolve_kv_cache_precision(
            "int8", architecture=arch, device=torch.device("cpu")
        )
    assert (
        _resolve_kv_cache_precision(
            "adaptive", architecture=arch, device=torch.device("cpu")
        )
        == "auto"
    )


def test__prepare_model_inputs__row_blocks__match_one_concatenation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = default_rng(0)
    X_train = rng.standard_normal((300, 7))
    X_test = rng.standard_normal((11, 7)).astype(np.float32)
    y_train = rng.integers(0, 3, 300)
    expected = torch.cat(
        [torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(X_test)]
    ).unsqueeze(1)
    monkeypatch.setattr("tabpfn.inference._MODEL_INPUT_BLOCK_BYTES", 7 * 4 * 64)

    X_full, y = _prepare_model_inputs(
        torch.device("cpu"), None, X_train, X_test, y_train
    )

    torch.testing.assert_close(X_full, expected, rtol=0, atol=0)
    assert X_full.is_contiguous()
    torch.testing.assert_close(y, torch.as_tensor(y_train, dtype=torch.float32))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "estimator_cls", [TabPFNClassifier, TabPFNRegressor], ids=lambda c: c.__name__
)
@pytest.mark.parametrize("inference_precision", ["auto", torch.float64])
def test__fit_with_cache__shared_member_tables__train_inputs_built_by_row_blocks(
    monkeypatch: pytest.MonkeyPatch,
    estimator_cls: type[TabPFNClassifier | TabPFNRegressor],
    inference_precision: torch.dtype | str,
) -> None:
    """Members that share the caller's table build their caches without ever
    building the whole table, and predict as members holding their own arrays.
    """
    rng = default_rng(0)
    X_train = rng.standard_normal((80, 6)).astype(np.float32)
    X_test = rng.standard_normal((9, 6)).astype(np.float32)
    # A categorical column, which the members encode and hold as their own.
    X_train[:, 0] = rng.integers(0, 3, 80)
    X_test[:, 0] = rng.integers(0, 3, 9)
    y_train = (
        rng.integers(0, 3, 80)
        if estimator_cls is TabPFNClassifier
        else rng.standard_normal(80)
    )

    def fit() -> TabPFNClassifier | TabPFNRegressor:
        return estimator_cls(
            n_estimators=2,
            device="cpu",
            random_state=0,
            fit_mode="fit_with_cache",
            inference_precision=inference_precision,
            categorical_features_indices=[0],
            # The members share a table only when every CPU step selects or encodes.
            inference_config={"ENABLE_GPU_PREPROCESSING": True},
        ).fit(X_train, y_train)

    expected = fit().predict(X_test)

    gathered: list[tuple[int, int]] = []
    built_widths: list[int] = []
    copy_rows_into = SharedColumnsTable.copy_rows_into
    build_whole = SharedColumnsTable.__array__

    def spy_gather(
        table: SharedColumnsTable, start: int, stop: int, out: Tensor
    ) -> None:
        gathered.append((stop - start, table.shape[1]))
        copy_rows_into(table, start, stop, out)

    def spy_build(table: SharedColumnsTable, *args: Any, **kwargs: Any) -> np.ndarray:
        built_widths.append(table.shape[1])
        return build_whole(table, *args, **kwargs)

    monkeypatch.setattr(SharedColumnsTable, "copy_rows_into", spy_gather)
    monkeypatch.setattr(SharedColumnsTable, "__array__", spy_build)
    monkeypatch.setattr("tabpfn.inference._MODEL_INPUT_BLOCK_BYTES", 6 * 4 * 16)
    with overwrite_fit_input():
        model = fit()

    assert X_train.shape[1] not in built_widths
    member_blocks = [rows for rows, width in gathered if width == X_train.shape[1]]
    assert member_blocks
    assert max(member_blocks) <= 16
    np.testing.assert_array_equal(model.predict(X_test), expected)


class _DeviceInputModel(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return x


class _HostInputModel(nn.Module):
    def forward(
        self,
        x: torch.Tensor | None,
        y: torch.Tensor,  # noqa: ARG002
        *,
        x_host: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x_host if x is None else x


@pytest.mark.parametrize(
    ("model", "device", "min_bytes", "expected"),
    [
        (_HostInputModel(), "cuda", 0, "cpu"),
        (_HostInputModel(), "cuda", 1 << 40, "cuda"),
        (_DeviceInputModel(), "cuda", 0, "cuda"),
        (_HostInputModel(), "cpu", 0, "cpu"),
    ],
)
def test__model_input_device__large_input_of_a_host_input_model__stays_on_the_host(
    model: nn.Module,
    device: str,
    min_bytes: int,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings.tabpfn, "host_model_input_min_bytes", min_bytes)
    X_train, X_test = np.zeros((30, 4)), np.zeros((5, 4))

    actual = _model_input_device(model, torch.device(device), X_train, X_test, None)

    assert actual == torch.device(expected)


@pytest.mark.parametrize(
    ("force_inference_dtype", "expected"),
    [(None, "cpu"), (torch.bfloat16, "cpu"), (torch.float16, "cuda")],
)
def test__model_input_device__forced_dtype__sizes_the_table_it_builds(
    force_inference_dtype: torch.dtype | None,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bfloat16 run builds its table in float32, so it is sized at 4 bytes."""
    X_train, X_test = np.zeros((30, 4)), np.zeros((5, 4))
    monkeypatch.setattr(settings.tabpfn, "host_model_input_min_bytes", 35 * 4 * 4)

    actual = _model_input_device(
        _HostInputModel(), torch.device("cuda"), X_train, X_test, force_inference_dtype
    )

    assert actual == torch.device(expected)


@pytest.mark.parametrize(("device", "expected"), [("cuda", True), ("mps", False)])
def test__builds_member_by_member__mps__keeps_the_default_build(
    device: str, *, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MPS runs every member alone, which only the default build ensures."""
    monkeypatch.setattr(settings.tabpfn, "host_model_input_min_bytes", 0)
    engine = SimpleNamespace(
        model_caches=[SimpleNamespace(get_any=_HostInputModel)],
        force_inference_dtype=None,
    )

    actual = InferenceEngineExplicitKVCache._builds_member_by_member(
        engine,  # type: ignore[arg-type]
        np.zeros((30, 4)),
        [torch.device(device)],
    )

    assert actual is expected


@pytest.mark.parametrize(
    ("input_device", "device", "host"),
    [("cpu", "cuda", True), ("cpu", "cpu", False), ("meta", "meta", False)],
)
def test__model_input_arguments__input_in_host_memory__passed_as_x_host(
    input_device: str, device: str, *, host: bool
) -> None:
    X = torch.zeros((5, 1, 3), device=input_device)

    x, kwargs = _model_input_arguments(X, torch.device(device))

    if host:
        assert x is None
        assert kwargs["x_host"] is X
    else:
        assert x is X
        assert kwargs == {}


def test__model_input_arguments__host_input_model__reads_the_table_from_x_host() -> (
    None
):
    model = _HostInputModel()
    X, y = torch.arange(6.0).view(3, 1, 2), torch.zeros(2)

    x, kwargs = _model_input_arguments(X, torch.device("cuda"))

    assert model(x, y, **kwargs) is X


class _FreeingHostInputModel(nn.Module):
    def forward(
        self,
        x: torch.Tensor | None,
        y: torch.Tensor,  # noqa: ARG002
        *,
        x_host: torch.Tensor | None = None,
        free_x_host: bool = False,  # noqa: ARG002
    ) -> torch.Tensor:
        return x_host if x is None else x


@pytest.mark.parametrize(
    ("model", "input_device", "device", "frees"),
    [
        (_FreeingHostInputModel(), "cpu", "cuda", True),
        # A model that cannot free the input is not told that it may.
        (_HostInputModel(), "cpu", "cuda", False),
        # An input on the model's device is not passed as `x_host`.
        (_FreeingHostInputModel(), "cpu", "cpu", False),
    ],
)
def test__model_input_arguments__input_given_up__freeing_model_is_told(
    model: nn.Module, input_device: str, device: str, *, frees: bool
) -> None:
    X = torch.zeros((5, 1, 3), device=input_device)

    _, kwargs = _model_input_arguments(X, torch.device(device), given_up_to=model)

    assert kwargs.get("free_x_host", False) is frees
    # A caller that keeps the input never says it may be freed.
    assert "free_x_host" not in _model_input_arguments(X, torch.device(device))[1]


def test__prepare_model_inputs__x_device__holds_the_rows_and_matches_device() -> None:
    rng = default_rng(0)
    X_train = rng.standard_normal((40, 3))
    X_test = rng.standard_normal((6, 3))
    y_train = rng.integers(0, 2, 40)
    cpu = torch.device("cpu")
    expected, _ = _prepare_model_inputs(cpu, None, X_train, X_test, y_train)

    X_full, y = _prepare_model_inputs(cpu, None, X_train, X_test, y_train, x_device=cpu)

    torch.testing.assert_close(X_full, expected, rtol=0, atol=0)
    assert X_full.device == cpu
    assert y.device == cpu


def test__forward__input_held_off_the_device__model_reading_row_sources_gets_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the input is held off the device, a model that reads row sources gets the
    members' rows as a row source, and predicts the same as from the built input.
    """
    rng = default_rng(0)
    X = rng.standard_normal((90, 6))
    X[:, 2] = rng.integers(0, 3, len(X))
    y = rng.integers(0, 2, 70)
    # Use steps that run by blocks, independent of the checkpoint's preprocessing.
    config = {
        "ENABLE_GPU_PREPROCESSING": True,
        "FINGERPRINT_FEATURE": False,
        "FEATURE_SHIFT_METHOD": "shuffle",
        "OUTLIER_REMOVAL_STD": 12.0,
        "PREPROCESS_TRANSFORMS": [
            PreprocessorConfig("safepower", categorical_name="ordinal_shuffled"),
            PreprocessorConfig("quantile_norm", categorical_name="ordinal"),
        ],
    }
    model = TabPFNClassifier(
        n_estimators=2, device="cpu", random_state=0, inference_config=config
    ).fit(X[:70], y)
    expected = model.predict_proba(X[70:])
    architecture = type(model.models_[0])
    forward = architecture.forward
    sources: list[MemberRowSource] = []

    @functools.wraps(forward)
    def reading_forward(
        self: nn.Module, x: Tensor | None, *args: object, **kwargs: object
    ) -> object:
        source = kwargs.pop("x_host", None)
        if x is None:
            assert isinstance(source, MemberRowSource)
            sources.append(source)
            R, _, C = source.shape
            x = source.read(slice(0, R), slice(0, C), torch.device("cpu"))
            # Make `x` contiguous like the built input. A strided `x` can round
            # differently.
            x = x.transpose(0, 1).contiguous()
        return forward(self, x, *args, **kwargs)

    monkeypatch.setattr(architecture, "forward", reading_forward)
    monkeypatch.setattr(architecture, "reads_row_sources", True, raising=False)
    # Report the input as held off the device, which a CPU run cannot show otherwise.
    # Every member takes the row-source path, so no input is built on that device.
    monkeypatch.setattr(
        "tabpfn.inference._model_input_device", lambda *_: torch.device("meta")
    )

    actual = model.predict_proba(X[70:])

    assert sources
    np.testing.assert_array_equal(actual, expected)


def test__member_rows__gpu_step_that_reads_whole_rows__warns_and_builds_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the sizes that hold the input in host memory, building it whole can run out
    of memory, so the fallback says so.
    """
    rng = default_rng(0)
    X = rng.standard_normal((60, 4))
    model = TabPFNClassifier(
        n_estimators=1,
        device="cpu",
        inference_config={"ENABLE_GPU_PREPROCESSING": True},
    ).fit(X[:40], rng.integers(0, 2, 40))
    member = model.executor_.ensemble_members[0]
    architecture = model.models_[0]
    monkeypatch.setattr(type(architecture), "reads_row_sources", True, raising=False)
    monkeypatch.setattr(
        "tabpfn.inference._model_input_device", lambda *_: torch.device("meta")
    )
    monkeypatch.setattr("tabpfn.inference.MemberRows.fit", lambda *_: None)

    with pytest.warns(UserWarning, match="reads whole rows"):
        rows = _member_rows(
            member,
            member.transform_X_test(X[40:]),
            torch.device("cpu"),
            None,
            architecture,
        )

    assert rows is None
