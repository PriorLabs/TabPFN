#  Copyright (c) Prior Labs GmbH 2026.

"""Tests for AddFingerprintFeaturesStep."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from tabpfn.preprocessing import PreprocessingPipeline
from tabpfn.preprocessing.configs import EnsembleConfig, PreprocessorConfig
from tabpfn.preprocessing.datamodel import Feature, FeatureModality, FeatureSchema
from tabpfn.preprocessing.pipeline_factory import create_preprocessing_pipeline
from tabpfn.preprocessing.pipeline_interface import PreprocessingStep
from tabpfn.preprocessing.steps import (
    AddFingerprintFeaturesStep,
    AddSVDFeaturesStep,
    add_fingerprint_features_step as fingerprint_step,
)


def _get_schema(num_columns: int) -> FeatureSchema:
    return FeatureSchema(
        features=[
            Feature(name=f"f{i}", modality=FeatureModality.NUMERICAL)
            for i in range(num_columns)
        ]
    )


def test__transform__returns_x_unchanged_numpy() -> None:
    """Test that _transform returns X unchanged, fingerprint in added_columns."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    step = AddFingerprintFeaturesStep()
    step._fit(data, _get_schema(num_columns=3))
    result, added_cols, modality = step._transform(data)

    # X should be returned unchanged
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 3)  # Same shape as input
    np.testing.assert_array_equal(result, data)

    # Fingerprint should be available via _get_added_columns
    assert added_cols is not None
    assert added_cols.shape == (2, 1)
    assert modality == FeatureModality.NUMERICAL


def test__transform__returns_x_unchanged_torch() -> None:
    """Test that _transform returns torch tensor unchanged, fingerprint separate."""
    data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    step = AddFingerprintFeaturesStep()
    step._fit(data.numpy(), _get_schema(num_columns=3))
    result, added_cols, _ = step._transform(data)

    # X should be returned unchanged
    assert isinstance(result, torch.Tensor)
    assert result.shape == (2, 3)

    # Fingerprint should be a torch tensor
    assert isinstance(added_cols, torch.Tensor)
    assert added_cols.shape == (2, 1)


def test__transform__collision_handling_with_duplicate_rows() -> None:
    """Test that duplicate rows get unique fingerprints only when is_test=False."""
    data = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    schema = _get_schema(num_columns=2)
    step = AddFingerprintFeaturesStep()
    step._fit(data, schema)

    # is_test=False: collision handling ensures unique fingerprints
    _, fingerprints_train, _ = step._transform(data, is_test=False)
    assert fingerprints_train is not None
    assert len(np.unique(fingerprints_train)) == 3

    # is_test=True: duplicate rows share the same fingerprint
    _, fingerprints_test, _ = step._transform(data, is_test=True)
    assert fingerprints_test is not None
    assert fingerprints_test[0] == fingerprints_test[1]
    assert fingerprints_test[0] != fingerprints_test[2]


def test__fit_transform__returns_added_columns() -> None:
    """Test fit_transform returns X unchanged with fingerprint in added_columns."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    schema = _get_schema(num_columns=3)

    step = AddFingerprintFeaturesStep()
    result = step.fit_transform(data, schema)

    # X should be unchanged
    assert result.X.shape == (2, 3)
    np.testing.assert_array_equal(result.X, data)

    # Metadata should be unchanged (pipeline handles adding fingerprint)
    assert result.feature_schema.num_columns == 3

    # Fingerprint should be in added_columns
    assert result.X_added is not None
    assert result.X_added.shape == (2, 1)
    assert result.modality_added == FeatureModality.NUMERICAL


def test__transform__returns_added_columns() -> None:
    """Test transform returns X unchanged with fingerprint in added_columns."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    schema = _get_schema(num_columns=3)

    step = AddFingerprintFeaturesStep()
    result = step.fit_transform(data, schema)

    # X should be unchanged
    assert result.X.shape == (2, 3)

    # Fingerprint should be in added_columns
    assert result.X_added is not None
    assert result.X_added.shape == (2, 1)
    assert result.modality_added == FeatureModality.NUMERICAL


def test__transform__no_infinite_loop_with_inf_and_large_floats() -> None:
    """Regression test: rows with inf/large floats must not cause an infinite loop.

    Previously, collision resolution added the counter to float values
    (row + add_to_hash), which is a no-op for inf and floats >= ~1e16 due to
    float64 precision limits, causing the hash to never change.
    """
    data = np.array(
        [
            [np.inf, np.inf],
            [np.inf, np.inf],
            [1e20, 1e20],
            [1e20, 1e20],
            [np.nan, np.inf],
            [np.nan, np.inf],
            [np.nan, np.nan],
            [np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    schema = _get_schema(num_columns=2)
    step = AddFingerprintFeaturesStep()
    step._fit(data, schema)

    # This must terminate (previously hung forever)
    _, fingerprints, _ = step._transform(data, is_test=False)

    assert fingerprints.shape == (8, 1)
    # All 8 rows should get unique fingerprints (including all-NaN rows,
    # which get different hashes via the hash_counter mechanism)
    assert len(np.unique(fingerprints)) == 8


def test__fit__does_not_modify_metadata() -> None:
    """Test that _fit returns metadata unchanged (pipeline handles added cols)."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    schema = _get_schema(num_columns=3)

    step = AddFingerprintFeaturesStep()
    result_schema = step._fit(data, schema)

    # Metadata should be unchanged - same number of columns
    assert result_schema.num_columns == 3
    assert result_schema.indices_for(FeatureModality.NUMERICAL) == [0, 1, 2]


def test__in_pipeline__returns_correct_shape_and_metadata() -> None:
    """Test that the step returns added columns when used in a pipeline."""
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    schema = _get_schema(num_columns=3)

    step = AddFingerprintFeaturesStep()
    pipeline = PreprocessingPipeline(steps=[(step, {FeatureModality.NUMERICAL})])
    result_with_modalities = pipeline.fit_transform(data, schema)

    assert result_with_modalities.feature_schema.num_columns == 4
    assert result_with_modalities.X.shape == (2, 4)

    pipeline = PreprocessingPipeline(steps=[step])
    result_without_modalities = pipeline.fit_transform(data, schema)

    assert result_without_modalities.feature_schema.num_columns == 4
    assert result_without_modalities.X.shape == (2, 4)


def test__num_added_features() -> None:
    """Test that the step returns the correct number of added features."""
    step = AddFingerprintFeaturesStep()
    assert step.num_added_features(-1, _get_schema(num_columns=1)) == 1


@pytest.mark.parametrize("is_test", [False, True])
@pytest.mark.parametrize("as_tensor", [False, True])
def test__transform__row_blocks__match_one_block(
    monkeypatch: pytest.MonkeyPatch, is_test: bool, as_tensor: bool
) -> None:
    """Hashing a block of rows at a time gives the fingerprints of one block, with
    collisions resolved across the blocks, and rounds no more than a block at once.
    """
    rng = np.random.default_rng(0)
    data = rng.standard_normal((40, 3)).astype(np.float32)
    data[7:30:4] = data[3]  # duplicates of one row, in several blocks
    data[[11, 25]] = np.nan
    X = torch.from_numpy(data) if as_tensor else data
    step = AddFingerprintFeaturesStep()
    step._fit(data, _get_schema(num_columns=3))
    _, expected, _ = step._transform(X, is_test=is_test)

    rounded_rows: list[int] = []
    around = np.around

    def spy(a: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        rounded_rows.append(a.shape[0])
        return around(a, *args, **kwargs)

    monkeypatch.setattr(np, "around", spy)
    monkeypatch.setattr(fingerprint_step, "_HASH_BLOCK_BYTES", 3 * 4 * 6)
    _, actual, _ = step._transform(X, is_test=is_test)

    assert max(rounded_rows) == 6
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test__transform__float16_collisions__resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rounding float16 makes every value NaN, so whether a row is all NaN is read
    from the row itself, or float16 rows would never resolve a collision.
    """
    data = np.arange(40 * 2, dtype=np.float16).reshape(40, 2)
    step = AddFingerprintFeaturesStep()
    step._fit(data, _get_schema(num_columns=2))
    hash_row_bytes = fingerprint_step._hash_row_bytes

    def coarse(row_data: bytes, salt_bytes: bytes) -> float:
        return round(hash_row_bytes(row_data, salt_bytes) * 64) / 64

    monkeypatch.setattr(fingerprint_step, "_hash_row_bytes", coarse)
    _, fingerprints, _ = step._transform(data, is_test=False)

    assert len(np.unique(fingerprints)) == 40


class _Float32LastBitStep(PreprocessingStep):
    """Rounds every value to float32 and moves it one float32 unit in the last place,
    as a float32 step on another processor's BLAS kernel can come out.
    """

    def _fit(self, X: np.ndarray, feature_schema: FeatureSchema) -> FeatureSchema:
        del X
        return feature_schema

    def _transform(
        self, X: np.ndarray, *, is_test: bool = False
    ) -> tuple[np.ndarray, None, None]:
        del is_test
        moved = np.nextafter(X.astype(np.float32), np.float32(np.inf))
        return moved.astype(X.dtype), None, None


def _fingerprint_pipeline() -> PreprocessingPipeline:
    return PreprocessingPipeline(steps=[AddFingerprintFeaturesStep()])


def test__in_pipeline__last_bit_differences_before__keep_fingerprints() -> None:
    """The step hashes the rows the pipeline was given, so earlier steps that differ
    in the last bit, as on another processor, leave the fingerprints alone (#1390).
    """
    X = np.random.default_rng(0).standard_normal((60, 4))
    schema = _get_schema(num_columns=4)
    moved = PreprocessingPipeline(
        steps=[_Float32LastBitStep(), AddFingerprintFeaturesStep()]
    )
    plain = _fingerprint_pipeline()

    moved_train = moved.fit_transform(X[:50], schema).X
    plain_train = plain.fit_transform(X[:50], schema).X
    moved_test = moved.transform(X[50:]).X
    plain_test = plain.transform(X[50:]).X

    assert not np.array_equal(moved_train[:, :-1], plain_train[:, :-1])
    np.testing.assert_array_equal(moved_train[:, -1], plain_train[:, -1])
    np.testing.assert_array_equal(moved_test[:, -1], plain_test[:, -1])


def test__in_pipeline__svd_features_off_in_low_bits__keep_fingerprints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SVD features come from BLAS, whose kernels can differ in the low bits. Such a
    difference must not reach the fingerprints (#1390).
    """
    config = EnsembleConfig(
        preprocess_config=PreprocessorConfig(
            "quantile_uni_coarse",
            categorical_name="numeric",
            global_transformer_name="svd",
        ),
        add_fingerprint_feature=True,
        polynomial_features="no",
        feature_shift_count=0,
        feature_shift_decoder=None,
        outlier_removal_std=None,
        _model_index=0,
        estimator_id=0,
        passthrough_inf=False,
    )
    X = np.random.default_rng(0).standard_normal((200, 6))
    schema = _get_schema(num_columns=6)

    def fingerprints() -> tuple[np.ndarray, np.ndarray]:
        pipeline = create_preprocessing_pipeline(config, random_state=0)
        result = pipeline.fit_transform(X[:150], schema)
        column = [
            i
            for i, feature in enumerate(result.feature_schema.features)
            if feature.name.startswith("fingerprint")
        ]
        test = pipeline.transform(X[150:]).X
        return np.asarray(result.X)[:, column], np.asarray(test)[:, column]

    expected_train, expected_test = fingerprints()
    svd_transform = AddSVDFeaturesStep._transform

    def svd_off_in_low_bits(
        self: AddSVDFeaturesStep, X: np.ndarray, *, is_test: bool = False
    ) -> tuple[np.ndarray, np.ndarray | None, FeatureModality | None]:
        X, svd_features, modality = svd_transform(self, X, is_test=is_test)
        assert svd_features is not None
        return X, svd_features * (1 + 1e-12), modality

    monkeypatch.setattr(AddSVDFeaturesStep, "_transform", svd_off_in_low_bits)
    actual_train, actual_test = fingerprints()

    np.testing.assert_array_equal(actual_train, expected_train)
    np.testing.assert_array_equal(actual_test, expected_test)


@pytest.mark.parametrize("as_tensor", [False, True])
def test__in_pipeline__with_feature_indices__hashes_those_columns(
    as_tensor: bool,
) -> None:
    """A pipeline that reads some columns of its input fingerprints them as if it had
    been given only those columns.
    """
    data = np.random.default_rng(0).standard_normal((30, 5))
    X = torch.from_numpy(data) if as_tensor else data
    columns = np.array([4, 0, 2])
    schema = _get_schema(num_columns=3)

    gathered, sliced = _fingerprint_pipeline(), _fingerprint_pipeline()
    gathered_train = gathered.fit_transform(X[:20], schema, feature_indices=columns).X
    sliced_train = sliced.fit_transform(X[:20, columns], schema).X

    np.testing.assert_array_equal(np.asarray(gathered_train), np.asarray(sliced_train))
    np.testing.assert_array_equal(
        np.asarray(gathered.transform(X[20:], feature_indices=columns).X),
        np.asarray(sliced.transform(X[20:, columns]).X),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32])
def test__in_pipeline__same_values_in_another_dtype__same_fingerprints(
    dtype: type,
) -> None:
    """Fit on float64 and predict on float32, say: a test row equal to a train row
    keeps its fingerprint, as it did when the step hashed the float64 working copy.
    """
    X = np.random.default_rng(0).integers(-50, 50, size=(30, 3)).astype(np.float64)
    schema = _get_schema(num_columns=3)
    pipeline = _fingerprint_pipeline()
    pipeline.fit_transform(X, schema)

    np.testing.assert_array_equal(
        pipeline.transform(X.astype(dtype)).X[:, -1], pipeline.transform(X).X[:, -1]
    )


def test__in_pipeline__tiny_values__keep_distinct_fingerprints() -> None:
    """The given rows are hashed unrounded, so features of order 1e-14 are not
    merged by the rounding to 12 decimal places.
    """
    X = np.random.default_rng(0).standard_normal((20, 2)) * 1e-14
    pipeline = _fingerprint_pipeline()
    pipeline.fit_transform(X, _get_schema(num_columns=2))

    assert len(np.unique(pipeline.transform(X).X[:, -1])) == len(X)
