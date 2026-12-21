#  Copyright (c) Prior Labs GmbH 2026.

"""Tests for ReshapeFeatureDistributionsStep, focusing on feature modality handling."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.preprocessing import PowerTransformer

from tabpfn.preprocessing.datamodel import (
    Feature,
    FeatureModality,
    FeatureSchema,
    GPUTransformType,
)
from tabpfn.preprocessing.steps import ReshapeFeatureDistributionsStep
from tabpfn.preprocessing.steps.reshape_feature_distribution_step import (
    get_all_reshape_feature_distribution_preprocessors,
)
from tests.test_preprocessing.test_power_transformer import (
    FAR_FROM_ZERO_COLUMNS,
    make_far_from_zero_columns,
)

pytestmark = pytest.mark.cpu_only


def _get_schema(num_columns: int) -> FeatureSchema:
    """Create a schema with all numerical features."""
    return FeatureSchema(
        features=[
            Feature(name=f"f{i}", modality=FeatureModality.NUMERICAL)
            for i in range(num_columns)
        ]
    )


def _make_metadata(n_features: int, cat_indices: list[int]) -> FeatureSchema:
    return FeatureSchema.from_only_categorical_indices(cat_indices, n_features)


def _make_test_data(
    rng: np.random.Generator,
    n_samples: int,
    n_features: int,
    cat_indices: list[int],
) -> np.ndarray:
    """Create test data with categorical and numerical features."""
    X = rng.random((n_samples, n_features))
    for i in cat_indices:
        X[:, i] = rng.integers(0, 5, size=n_samples).astype(float)
    return X


def test__reshape__append_false_apply_to_cat_false__cat_at_start():
    """Test append_to_original=False, apply_to_categorical=False.

    Categorical features should be passed through at the start, maintaining
    their relative order but with indices remapped to [0, 1, ...].

    With categorical at [2, 4] and numerical at [0, 1, 3, 5]:
    - Categorical passthrough first: [0, 1]
    - Numerical transformed after: [2, 3, 4, 5]
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 6
    # Categorical at positions 2 and 4
    cat_indices = [2, 4]

    X = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_schema = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="safepower",
        apply_to_categorical=False,
        append_to_original=False,
        random_state=42,
    )
    result = step.fit_transform(X, feature_schema)

    # Categorical features are passed through first, numerical after
    expected_cat_indices = [0, 1]
    expected_num_indices = [2, 3, 4, 5]
    assert (
        result.feature_schema.indices_for(FeatureModality.CATEGORICAL)
        == expected_cat_indices
    )
    assert (
        result.feature_schema.indices_for(FeatureModality.NUMERICAL)
        == expected_num_indices
    )
    assert result.X.shape == (n_samples, n_features)


def test__reshape__append_false_apply_to_cat_true__no_categoricals():
    """Test append_to_original=False, apply_to_categorical=True.

    When we apply transformation to categorical features, they are no longer
    considered categorical.

    With categorical at [1, 3] and numerical at [0, 2, 4, 5]:
    - All features transformed, all become numerical: [0, 1, 2, 3, 4, 5]
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 6
    cat_indices = [1, 3]

    X = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="safepower",
        apply_to_categorical=True,
        append_to_original=False,
        random_state=42,
    )
    result = step.fit_transform(X, feature_modalities)

    # All features are transformed, no categoricals remain, all numerical
    expected_cat_indices: list[int] = []
    expected_num_indices = list(range(n_features))
    assert (
        result.feature_schema.indices_for(FeatureModality.CATEGORICAL)
        == expected_cat_indices
    )
    assert (
        result.feature_schema.indices_for(FeatureModality.NUMERICAL)
        == expected_num_indices
    )
    assert result.X.shape == (n_samples, n_features)


def test__reshape__append_true_apply_to_cat_false__cat_preserved():
    """Test append_to_original=True, apply_to_categorical=False.

    Original features (including categoricals) are passed through first,
    then transformed numerical features are appended.

    With categorical at [1, 4] and numerical at [0, 2, 3, 5]:
    - Original (6 features): cat at [1, 4], num at [0, 2, 3, 5]
    - Appended transformed numerical (4 features): [6, 7, 8, 9]
    - Total numerical: [0, 2, 3, 5, 6, 7, 8, 9]
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 6
    cat_indices = [1, 4]
    num_indices = [i for i in range(n_features) if i not in cat_indices]

    X = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="none",  # Use 'none' to keep the test simple
        apply_to_categorical=False,
        append_to_original=True,
        random_state=42,
    )
    result = step.fit_transform(X, feature_modalities)

    # Original features first, then transformed numericals appended
    n_numerical = len(num_indices)
    n_output = n_features + n_numerical

    # Categorical indices stay at original positions [1, 4]
    expected_cat_indices = cat_indices
    # Numerical: original positions + appended transformed positions
    expected_num_indices = num_indices + list(range(n_features, n_output))

    assert (
        result.feature_schema.indices_for(FeatureModality.CATEGORICAL)
        == expected_cat_indices
    )
    assert (
        result.feature_schema.indices_for(FeatureModality.NUMERICAL)
        == expected_num_indices
    )
    assert result.X.shape == (n_samples, n_output)


def test__reshape__append_true_apply_to_cat_true__cat_preserved():
    """Test append_to_original=True, apply_to_categorical=True.

    Original features (including categoricals) are passed through first,
    then ALL transformed features are appended.

    With categorical at [0, 3] and numerical at [1, 2, 4, 5]:
    - Original (6 features): cat at [0, 3], num at [1, 2, 4, 5]
    - Appended transformed all (6 features): [6, 7, 8, 9, 10, 11]
    - Total numerical: [1, 2, 4, 5, 6, 7, 8, 9, 10, 11]
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 6
    cat_indices = [0, 3]
    num_indices = [i for i in range(n_features) if i not in cat_indices]

    X = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="none",
        apply_to_categorical=True,
        append_to_original=True,
        random_state=42,
    )
    result = step.fit_transform(X, feature_modalities)

    n_output = n_features + n_features

    # Categorical indices stay at original positions since original is first
    expected_cat_indices = cat_indices
    # Numerical: original positions + all appended transformed positions
    expected_num_indices = num_indices + list(range(n_features, n_output))

    assert (
        result.feature_schema.indices_for(FeatureModality.CATEGORICAL)
        == expected_cat_indices
    )
    assert (
        result.feature_schema.indices_for(FeatureModality.NUMERICAL)
        == expected_num_indices
    )
    assert result.X.shape == (n_samples, n_output)


def test__reshape__no_categoricals__all_numerical():
    """Test with no categorical features.

    All features are numerical, so all indices are numerical: [0, 1, 2, 3, 4]
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 5
    cat_indices: list[int] = []
    num_indices = list(range(n_features))

    X = rng.random((n_samples, n_features))
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="safepower",
        apply_to_categorical=False,
        append_to_original=False,
        random_state=42,
    )
    result = step.fit_transform(X, feature_modalities)

    assert result.feature_schema.indices_for(FeatureModality.CATEGORICAL) == []
    assert result.feature_schema.indices_for(FeatureModality.NUMERICAL) == num_indices
    assert result.X.shape == (n_samples, n_features)


def test__reshape__all_categoricals__apply_to_cat_false():
    """Test with all categorical features and apply_to_categorical=False.

    All features are categorical and not transformed, so no numerical indices.
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 4
    cat_indices = list(range(n_features))
    num_indices: list[int] = []

    X = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="safepower",
        apply_to_categorical=False,
        append_to_original=False,
        random_state=42,
    )
    result = step.fit_transform(X, feature_modalities)

    # All features are categorical and passed through
    expected_cat_indices = list(range(n_features))
    assert (
        result.feature_schema.indices_for(FeatureModality.CATEGORICAL)
        == expected_cat_indices
    )
    assert result.feature_schema.indices_for(FeatureModality.NUMERICAL) == num_indices
    assert result.X.shape == (n_samples, n_features)


@pytest.mark.parametrize(
    ("append_to_original", "apply_to_categorical"),
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ],
)
def test__reshape__transform_is_deterministic(
    append_to_original: bool,
    apply_to_categorical: bool,
):
    """Test that transform on test data is deterministic after fit."""
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 8
    cat_indices = [1, 5]

    X_train = _make_test_data(rng, n_samples, n_features, cat_indices)
    X_test = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="none",
        apply_to_categorical=apply_to_categorical,
        append_to_original=append_to_original,
        random_state=42,
    )
    step.fit_transform(X_train, feature_modalities)

    # Multiple transforms should give same result
    result1 = step.transform(X_test)
    result2 = step.transform(X_test)

    np.testing.assert_array_equal(result1.X, result2.X)
    assert result1.feature_schema.indices_for(
        FeatureModality.CATEGORICAL
    ) == result2.feature_schema.indices_for(FeatureModality.CATEGORICAL)
    assert result1.feature_schema.indices_for(
        FeatureModality.NUMERICAL
    ) == result2.feature_schema.indices_for(FeatureModality.NUMERICAL)


@pytest.mark.parametrize(
    ("append_to_original", "apply_to_categorical", "expected_cat_at_start"),
    [
        # Not appending, not applying to cat -> cats passthrough first
        pytest.param(False, False, True, id="no_append_no_apply_cat_first"),
        # Not appending, applying to cat -> no cats remain
        pytest.param(False, True, False, id="no_append_apply_cat_none"),
        # Appending, not applying to cat -> cats in original positions
        pytest.param(True, False, False, id="append_no_apply_cat_original_pos"),
        # Appending, applying to cat -> cats in original positions
        pytest.param(True, True, False, id="append_apply_cat_original_pos"),
    ],
)
def test__reshape__categorical_and_numerical_index_positions(
    append_to_original: bool,
    apply_to_categorical: bool,
    expected_cat_at_start: bool,
):
    """Test that categorical and numerical indices are in expected positions.

    Input: 8 features with categorical at [3, 5], numerical at [0, 1, 2, 4, 6, 7]

    Expected outputs by setting:
    - (False, False): cat=[0,1], num=[2,3,4,5,6,7] (cats first, then transformed num)
    - (False, True): cat=[], num=[0,1,2,3,4,5,6,7] (all transformed, all numerical)
    - (True, False): cat=[3,5], num=[0,1,2,4,6,7]+[8..13] (original + appended num)
    - (True, True): cat=[3,5], num=[0,1,2,4,6,7]+[8..15] (original + appended all)
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 8
    # Place categoricals in the middle to test index shuffling
    cat_indices = [3, 5]
    num_indices = [i for i in range(n_features) if i not in cat_indices]

    X = _make_test_data(rng, n_samples, n_features, cat_indices)
    feature_modalities = _make_metadata(n_features, cat_indices)

    step = ReshapeFeatureDistributionsStep(
        transform_name="none",
        apply_to_categorical=apply_to_categorical,
        append_to_original=append_to_original,
        random_state=42,
    )
    result = step.fit_transform(X, feature_modalities)

    result_cat = result.feature_schema.indices_for(FeatureModality.CATEGORICAL)
    result_num = result.feature_schema.indices_for(FeatureModality.NUMERICAL)

    if not append_to_original and apply_to_categorical:
        # Categoricals are transformed, none remain, all numerical
        assert result_cat == []
        assert result_num == list(range(n_features))
    elif expected_cat_at_start:
        # Categoricals at start [0, 1], numerical after [2, 3, 4, 5, 6, 7]
        assert result_cat == [0, 1]
        assert result_num == list(range(2, n_features))
    elif append_to_original and not apply_to_categorical:
        # Original positions + appended transformed numerical
        n_output = n_features + len(num_indices)
        assert result_cat == cat_indices
        assert result_num == num_indices + list(range(n_features, n_output))
    elif append_to_original and apply_to_categorical:
        # Original positions + appended transformed all
        n_output = n_features + n_features
        assert result_cat == cat_indices
        assert result_num == num_indices + list(range(n_features, n_output))


def test__preprocessing_large_dataset():
    num_samples = 150000
    num_features = 2
    input_shape = (num_samples, num_features)
    rng = np.random.default_rng(42)
    X = rng.random(input_shape)

    preprocessing_step = ReshapeFeatureDistributionsStep(
        transform_name="quantile_uni",
        apply_to_categorical=False,
        append_to_original=False,
        max_features_per_estimator=500,
        random_state=42,
    )

    feature_schema = _make_metadata(num_features, [])
    result = preprocessing_step.fit_transform(X, feature_schema)

    assert result is not None
    X_transformed = result.X
    assert X_transformed.shape == input_shape
    assert X_transformed.dtype == X.dtype


@pytest.mark.parametrize(
    (
        "append_to_original_setting",
        "num_features",
        "expected_output_features",
        "expected_num_added_features",
        "apply_to_categorical",
    ),
    [
        # Test 'auto' mode below the threshold: should append original features
        pytest.param("auto", 10, 20, 10, True, id="auto_below_threshold_appends"),
        # Test 'auto' mode above the threshold: should NOT append original features
        # (step no longer subsamples; all 600 features pass through)
        pytest.param("auto", 600, 600, 0, True, id="auto_above_threshold_replaces"),
        # If n features more than half of max_features_per_estimator we do not append
        pytest.param(
            "auto", 300, 300, 0, True, id="auto_below_half_threshold_replaces"
        ),
        # True: always append (no step-level capping, so 600 + 600 = 1200)
        pytest.param(True, 600, 1200, 600, True, id="true_always_appends"),
        # Test False: should never append
        pytest.param(False, 10, 10, 0, True, id="false_never_appends"),
        # Test 'auto' mode below the threshold: should append original features
        # but only numericals are added
        pytest.param(
            "auto", 10, 15, 5, False, id="auto_below_threshold_appends_no_cat"
        ),
    ],
)
def test__reshape_step_append_original_logic(
    append_to_original_setting: bool | Literal["auto"],
    num_features: int,
    expected_output_features: int,
    expected_num_added_features: int,
    apply_to_categorical: bool,
):
    """Tests the `append_to_original` logic, including the "auto" mode which
    depends on the APPEND_TO_ORIGINAL_THRESHOLD class constant (500).
    """
    assert num_features % 2 == 0
    num_samples = 100
    rng = np.random.default_rng(42)
    X = rng.random((num_samples, num_features))

    preprocessing_step = ReshapeFeatureDistributionsStep(
        transform_name="quantile_uni",
        append_to_original=append_to_original_setting,
        random_state=42,
        max_features_per_estimator=500,
        apply_to_categorical=apply_to_categorical,
    )

    half = num_features // 2
    features = [
        Feature(name=f"f{i}", modality=FeatureModality.NUMERICAL) for i in range(half)
    ] + [
        Feature(name=f"f{half + i}", modality=FeatureModality.CATEGORICAL)
        for i in range(half)
    ]
    feature_schema = FeatureSchema(features=features)
    result = preprocessing_step.fit_transform(X, feature_schema)  # type: ignore

    assert result.X.shape[0] == num_samples
    assert result.X.shape[1] == expected_output_features

    assert (
        preprocessing_step.num_added_features(num_samples, feature_schema)
        == expected_num_added_features
    )


def test__schedule_gpu_transform__auto_resolves_to_false__numerical_columns_marked():
    """When append_to_original='auto' resolves to False, numerical columns must
    be marked with GPUTransformType.QUANTILE when
    schedule_gpu_transform=GPUTransformType.QUANTILE.
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 100, 4
    feature_schema = _make_metadata(n_features, cat_indices=[])
    X = rng.random((n_samples, n_features))

    # max_features_per_estimator=6 → threshold/2=3 < n_features=4,
    # so "auto" resolves to append_to_original_decision_=False.
    step = ReshapeFeatureDistributionsStep(
        transform_name="quantile_uni",
        append_to_original="auto",
        max_features_per_estimator=6,
        schedule_gpu_transform=GPUTransformType.QUANTILE,
        random_state=42,
    )
    result = step.fit_transform(X, feature_schema)

    assert not step.append_to_original_decision_, (
        "precondition: auto must resolve to False"
    )

    numerical_indices = result.feature_schema.indices_for(FeatureModality.NUMERICAL)
    assert len(numerical_indices) > 0
    for idx in numerical_indices:
        assert (
            result.feature_schema.features[idx].scheduled_gpu_transform
            == GPUTransformType.QUANTILE
        ), f"feature {idx} should have QUANTILE scheduled for GPU"


def test__num_added_features():
    """Test that the step returns the correct number of added features."""
    step = ReshapeFeatureDistributionsStep(
        transform_name="quantile_uni",
        append_to_original="auto",
        random_state=42,
        max_features_per_estimator=500,
    )
    assert step.num_added_features(100, _get_schema(num_columns=10)) == 10
    assert step.num_added_features(100, _get_schema(num_columns=501)) == 0
    assert step.num_added_features(100, _get_schema(num_columns=250)) == 250


def test__all_preprocessors__clone_equivalence():
    """Fitting a clone of any registry preprocessor must give the same output
    as fitting the original (sklearn clones internally, e.g. in
    ColumnTransformer.fit, so parameters hidden from get_params are lost).
    """
    rng = np.random.default_rng(0)
    X = rng.uniform(0.5, 2.0, size=(100, 3))

    preprocessors = get_all_reshape_feature_distribution_preprocessors(
        num_examples=X.shape[0], random_state=0
    )
    for name, preprocessor in preprocessors.items():
        if name == "adaptive":
            # ColumnTransformer keyed on column-name patterns; needs a DataFrame.
            continue
        out_original = preprocessor.fit_transform(X.copy())
        out_clone = clone(preprocessor).fit_transform(X.copy())
        np.testing.assert_allclose(
            np.asarray(out_original, dtype=float),
            np.asarray(out_clone, dtype=float),
            err_msg=(
                f"Preprocessor {name!r} behaves differently after clone(); "
                "it likely hides constructor parameters from get_params()."
            ),
        )


def test__all_preprocessors__schema_matches_output_columns():
    """The returned FeatureSchema must match the actual output column count.

    Regression test: ``n_output_features`` assumed every preprocessor emits
    one column per input column, but FeatureUnion-based presets (e.g.
    ``norm_and_kdi``) emit one block per sub-transformer. The schema then
    undercounted, and ``num_added_features`` under-reported to the ensemble's
    feature-budget planning. This sweeps the whole registry so any future
    multi-output preset fails here instead of silently corrupting the schema.
    """
    rng = np.random.default_rng(0)
    n_features = 4
    X = rng.uniform(0.5, 2.0, size=(60, n_features))
    schema = _get_schema(num_columns=n_features)

    names = get_all_reshape_feature_distribution_preprocessors(
        num_examples=X.shape[0], random_state=0
    ).keys()
    for name in names:
        if name == "adaptive":
            continue  # raw "adaptive" preprocessing was removed; the step raises
        for append in (False, True):
            step = ReshapeFeatureDistributionsStep(
                transform_name=name,
                apply_to_categorical=False,
                append_to_original=append,
                random_state=0,
            )
            result = step.fit_transform(X.copy(), schema)
            assert result.X.shape[1] == result.feature_schema.num_columns, (
                f"{name!r} (append={append}): X has {result.X.shape[1]} columns "
                f"but the schema claims {result.feature_schema.num_columns}"
            )
            assert (
                step.num_added_features(X.shape[0], schema)
                == result.X.shape[1] - n_features
            ), f"{name!r} (append={append}): num_added_features mismatch"


def test__norm_and_kdi__output_schema_column_count():
    """norm_and_kdi emits 2 columns per transformed input column."""
    rng = np.random.default_rng(1)
    n_features = 4
    X = rng.uniform(0.5, 2.0, size=(60, n_features))
    schema = _get_schema(num_columns=n_features)

    step = ReshapeFeatureDistributionsStep(
        transform_name="norm_and_kdi",
        apply_to_categorical=False,
        append_to_original=False,
        random_state=0,
    )
    result = step.fit_transform(X, schema)
    assert result.X.shape[1] == 2 * n_features
    assert result.feature_schema.num_columns == 2 * n_features

    step_append = ReshapeFeatureDistributionsStep(
        transform_name="norm_and_kdi",
        apply_to_categorical=False,
        append_to_original=True,
        random_state=0,
    )
    result_append = step_append.fit_transform(X, schema)
    assert result_append.X.shape[1] == 3 * n_features
    assert result_append.feature_schema.num_columns == 3 * n_features


def test__reshape__transform__estimator_without_data_is_unchanged_attribute():
    """A step unpickled without ``data_is_unchanged_`` transforms through
    ``transformer_``.

    Estimators pickled by a version that predates the attribute restore without it, and
    predicting on one must not fail on the lookup.
    """
    rng = np.random.default_rng(0)
    X = rng.random((50, 4))
    schema = _get_schema(num_columns=4)

    step = ReshapeFeatureDistributionsStep(
        transform_name="safepower",
        apply_to_categorical=False,
        append_to_original=False,
        random_state=0,
    )
    expected = step.fit_transform(X, schema).X

    del step.data_is_unchanged_
    np.testing.assert_array_equal(step.transform(X).X, expected)


def test__reshape__transform__estimator_without_column_order_attribute():
    """The same, for a step unpickled without ``column_order_``.

    Both attributes were added after the class shipped, so both lookups on the way to
    ``transformer_`` have to tolerate their absence -- and this one sits between the
    other's guard and that fallthrough.
    """
    rng = np.random.default_rng(0)
    X = rng.random((50, 4))
    schema = _get_schema(num_columns=4)

    step = ReshapeFeatureDistributionsStep(
        transform_name="safepower",
        apply_to_categorical=False,
        append_to_original=False,
        random_state=0,
    )
    expected = step.fit_transform(X, schema).X

    del step.data_is_unchanged_, step.column_order_
    np.testing.assert_array_equal(step.transform(X).X, expected)


@pytest.mark.parametrize("kind", list(FAR_FROM_ZERO_COLUMNS))
@pytest.mark.parametrize("n_samples", [100, 1000])
def test__safepower__far_from_zero__columns_stay_informative(kind: str, n_samples: int):
    """Year-like columns keep unit variance and every distinction between rows."""
    X = make_far_from_zero_columns(kind, n_samples)

    preset = get_all_reshape_feature_distribution_preprocessors(n_samples)["safepower"]
    result = preset.fit_transform(X.copy())

    np.testing.assert_allclose(result.std(axis=0), 1.0, rtol=1e-6)
    order = np.argsort(X, axis=0)
    sorted_input = np.take_along_axis(X, order, axis=0)
    sorted_result = np.take_along_axis(result, order, axis=0)
    # Rows that differ in the input differ in the output, in the same order.
    assert (
        (np.diff(sorted_result, axis=0) > 0) == (np.diff(sorted_input, axis=0) > 0)
    ).all()


def test__safepower__columns_near_zero__same_as_power_transformer():
    """The preset is the Yeo-Johnson transform of the columns as they are.

    Its lambda is not invariant to shifting or rescaling a column first.
    """
    rng = np.random.default_rng(42)
    X = np.column_stack(
        [
            rng.normal(0, 1, 200),
            rng.exponential(1, 200),
            100 * rng.lognormal(0, 1, 200),
            -rng.lognormal(0, 1, 200),
            np.concatenate([rng.normal(5, 2, 100), rng.normal(-3, 1, 100)]),
        ]
    )
    X_test = 1.5 * X + 0.5
    sklearn_transformer = PowerTransformer(standardize=True).fit(X)

    preset = get_all_reshape_feature_distribution_preprocessors(len(X))["safepower"]
    result = preset.fit_transform(X.copy())

    np.testing.assert_allclose(
        result, sklearn_transformer.transform(X), rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        preset.transform(X_test.copy()),
        sklearn_transformer.transform(X_test),
        rtol=1e-6,
        atol=1e-7,
    )
