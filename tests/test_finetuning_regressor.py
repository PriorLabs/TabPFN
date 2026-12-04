#  Copyright (c) Prior Labs GmbH 2026.

"""Tests for TabPFN regressor finetuning functionality.

This module contains regressor-specific tests for:
- The FinetunedTabPFNRegressor wrapper class (.fit() / .predict()).
- Regression checkpoint metric fields (e.g. storing 'mse').

We intentionally avoid duplicating tests that primarily exercise common logic in
`FinetunedTabPFNBase`, since those are covered by the classifier finetuning tests.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer
from torch.utils.data import DataLoader

from tabpfn.architectures.shared.bar_distribution import BarDistribution
from tabpfn.constants import ModelVersion
from tabpfn.errors import TabPFNValidationError
from tabpfn.finetuning import finetuned_base, finetuned_regressor
from tabpfn.finetuning.data_util import (
    RegressorBatch,
    _target_frame_std,
    get_preprocessed_dataset_chunks,
    meta_dataset_collator,
)
from tabpfn.finetuning.finetuned_base import EvalResult
from tabpfn.finetuning.finetuned_regressor import (
    FinetunedTabPFNRegressor,
    _compute_regression_loss,
    _targets_in_estimator_space,
)
from tabpfn.preprocessing import RegressorEnsembleConfig
from tabpfn.preprocessing.target_transform import make_target_transform
from tabpfn.regressor import TabPFNRegressor
from tabpfn.settings import settings

from .utils import (
    get_pytest_devices,
    get_pytest_devices_with_mps_marked_slow,
    mark_mps_configs_as_slow,
)

rng = np.random.default_rng(42)


@pytest.fixture(autouse=True)
def _finetune_the_v3_5_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the fine-tuning tests against the multitask v3.5 architecture.

    The fast variant shares the architecture class and is cheaper on CI.
    """
    monkeypatch.setattr(settings.tabpfn, "model_version", ModelVersion.V3_5_FAST)


devices = get_pytest_devices()


@pytest.fixture(autouse=True)
def _finetune_the_fast_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fine-tuning holds the base model, its fine-tuned copy and the optimizer
    state at once; the fast checkpoint keeps that within the CI runners' memory.
    """
    monkeypatch.setattr(settings.tabpfn, "model_version", ModelVersion.V3_5_FAST)


def create_mock_architecture_forward_regression() -> Callable[..., torch.Tensor]:
    """Return a side_effect for mocking the internal Architecture forward in regression.

    The Architecture.forward method signature is:
    forward(x, y, *, only_return_standard_out=True, categorical_inds=None)

    Where:
    - x has shape (train+test rows, batch_size, num_features)
    - y has shape (train rows, batch_size) or (train rows, batch_size, 1)
    - returns shape (test rows, batch_size, n_out), with n_out determined by the model.
    """

    def mock_forward(
        self: torch.nn.Module,
        x: torch.Tensor | dict[str, torch.Tensor],
        y: torch.Tensor | dict[str, torch.Tensor] | None,
        **_kwargs: bool,
    ) -> torch.Tensor:
        """Mock forward pass that returns random logits with the correct shape."""
        if isinstance(x, dict):
            x = x["main"]

        if y is not None:
            y_tensor = y["main"] if isinstance(y, dict) else y
            num_train_rows = y_tensor.shape[0]
        else:
            num_train_rows = 0

        total_rows = x.shape[0]
        batch_size = x.shape[1]
        num_test_rows = total_rows - num_train_rows

        # Touch a model parameter so gradients flow during backward pass.
        # This mirrors the classifier tests and avoids GradScaler issues on CUDA.
        first_param = next(self.parameters())
        param_contribution = 0.0 * first_param.sum()

        # v3 exposes the bar count as `n_out`; the multitask v3.5 model only
        # carries the borders.
        n_out = getattr(self, "n_out", None) or self.regression_borders.numel() - 1
        return (
            torch.randn(
                num_test_rows,
                batch_size,
                n_out,
                requires_grad=True,
                device=x.device,
            )
            + param_contribution
        )

    return mock_forward


def make_improving_regression_eval_side_effect() -> Callable[..., EvalResult]:
    """Side effect for ``_evaluate_model`` returning a strictly improving metric.

    The regressor's primary metric is the mse (lower is better), so a steadily
    decreasing mse guarantees an improvement over the default model and thus a
    saved "best" checkpoint — independent of the mocked forward's randomness.
    """
    call_count = 0

    def _evaluate(*_args: object, **_kwargs: object) -> EvalResult:
        nonlocal call_count
        mse = 1.0 - 0.1 * call_count
        call_count += 1
        return EvalResult(primary=mse)

    return _evaluate


@pytest.fixture(scope="module")
def synthetic_regression_data() -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic regression data for testing."""
    result = make_regression(
        n_samples=120,
        n_features=6,
        n_informative=4,
        noise=0.1,
        random_state=42,
        coef=False,
    )
    X = np.asarray(result[0], dtype=np.float32)
    y = np.asarray(result[1], dtype=np.float32)
    return X, y


@pytest.fixture(params=devices)
def regressor_instance(request: pytest.FixtureRequest) -> TabPFNRegressor:
    """Provide a basic regressor instance, parameterized by device."""
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device requested but not available.")
    return TabPFNRegressor(
        n_estimators=2,
        device=device,
        random_state=42,
        inference_precision=torch.float32,
        fit_mode="batched",
        differentiable_input=False,
    )


@pytest.fixture
def variable_synthetic_regression_dataset_collection() -> list[
    tuple[np.ndarray, np.ndarray]
]:
    """Create a small collection of synthetic regression datasets with varying sizes."""
    datasets = []
    dataset_sizes = [10, 20, 30]
    num_features = 3
    for num_samples in dataset_sizes:
        X = rng.normal(size=(num_samples, num_features)).astype(np.float32)
        y = rng.normal(size=(num_samples,)).astype(np.float32)
        datasets.append((X, y))
    return datasets


@pytest.mark.parametrize(
    ("device", "early_stopping", "use_lr_scheduler"),
    mark_mps_configs_as_slow(
        (device, early_stopping, use_lr_scheduler)
        for device in devices
        for early_stopping in [True, False]
        for use_lr_scheduler in [True, False]
    ),
)
def test__finetuned_tabpfn_regressor__fit_and_predict(
    device: str,
    early_stopping: bool,
    use_lr_scheduler: bool,
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test FinetunedTabPFNRegressor fit/predict with a mocked forward pass."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device requested but not available.")

    X, y = synthetic_regression_data
    X_train, X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)
    y_train = np.asarray(y_train)

    epochs = 4 if early_stopping else 2
    finetuned_reg = FinetunedTabPFNRegressor(
        device=device,
        epochs=epochs,
        learning_rate=1e-4,
        validation_split_ratio=0.2,
        n_finetune_ctx_plus_query_samples=60,
        finetune_ctx_query_split_ratio=0.2,
        n_inference_subsample_samples=120,
        random_state=42,
        early_stopping=early_stopping,
        early_stopping_patience=2,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
        use_lr_scheduler=use_lr_scheduler,
        lr_warmup_only=False,
    )

    mock_forward = create_mock_architecture_forward_regression()
    with mock.patch(
        "tabpfn.architectures.tabpfn_v3_5.TabPFNV3p5.forward",
        autospec=True,
        side_effect=mock_forward,
    ):
        finetuned_reg.fit(X_train, y_train)

    assert finetuned_reg.is_fitted_
    assert hasattr(finetuned_reg, "finetuned_estimator_")
    assert hasattr(finetuned_reg, "finetuned_inference_regressor_")

    predictions = finetuned_reg.predict(X_test)
    assert predictions.shape == (X_test.shape[0],)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("device", get_pytest_devices_with_mps_marked_slow())
def test__regressor_checkpoint_contains_mse_metric(
    device: str,
    tmp_path: Path,
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Ensure regressor checkpoints store regression metrics (mse).

    This also checks that classifier-only metric fields are not stored.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device requested but not available.")

    X, y = synthetic_regression_data
    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    output_folder = tmp_path / "checkpoints_regressor"

    finetuned_reg = FinetunedTabPFNRegressor(
        device=device,
        epochs=2,
        learning_rate=1e-4,
        validation_split_ratio=0.2,
        n_finetune_ctx_plus_query_samples=60,
        finetune_ctx_query_split_ratio=0.2,
        n_inference_subsample_samples=120,
        random_state=42,
        # Best checkpoints are only saved under early stopping; the improving
        # eval side effect below keeps it from actually triggering.
        early_stopping=True,
        use_lr_scheduler=False,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
        save_checkpoint_interval=1,
    )

    mock_forward = create_mock_architecture_forward_regression()
    with (
        mock.patch(
            "tabpfn.architectures.tabpfn_v3_5.TabPFNV3p5.forward",
            autospec=True,
            side_effect=mock_forward,
        ),
        mock.patch.object(
            FinetunedTabPFNRegressor,
            "_evaluate_model",
            autospec=True,
            side_effect=make_improving_regression_eval_side_effect(),
        ),
    ):
        finetuned_reg.fit(X_train, y_train, output_dir=output_folder)

    best_checkpoint_candidates = list(output_folder.glob("checkpoint_*_best.pth"))
    assert len(best_checkpoint_candidates) == 1, "Expected exactly one best checkpoint."
    best_checkpoint_path = best_checkpoint_candidates[0]

    best_checkpoint = torch.load(best_checkpoint_path, weights_only=False)
    assert "state_dict" in best_checkpoint
    assert "config" in best_checkpoint
    assert "optimizer" in best_checkpoint
    assert "epoch" in best_checkpoint
    assert "mse" in best_checkpoint
    assert "roc_auc" not in best_checkpoint
    assert "log_loss" not in best_checkpoint


def test__targets_in_estimator_space__applies_the_estimator_target_transform() -> None:
    """Members with a target transform are scored on transformed targets."""
    y = torch.tensor([0.5, -1.0, 2.0])

    with pytest.raises(ValueError, match="fitted target pipeline"):
        _targets_in_estimator_space(
            y, mock.Mock(target_transform=None, flip_target=False)
        )

    negate = FunctionTransformer(lambda x: -x)
    transformed = _targets_in_estimator_space(
        y, mock.Mock(target_transform=negate, flip_target=False)
    )
    torch.testing.assert_close(transformed, -y)

    # A member that saw the negated target is scored on the negated target.
    flipped = _targets_in_estimator_space(
        y, mock.Mock(target_transform=negate, flip_target=True)
    )
    torch.testing.assert_close(flipped, y)


def test__compute_regression_loss__correct_mse_and_mae_with_nan_targets() -> None:
    """Ensure NaN targets are ignored for auxiliary regression losses."""
    borders = torch.linspace(-2.0, 2.0, steps=9, dtype=torch.float32)
    bardist_loss_fn = BarDistribution(borders=borders, ignore_nan_targets=True)

    # Deterministic setup: zero logits -> uniform bar probabilities.
    # For symmetric borders, this yields an exact mean prediction of 0.0.
    logits_BQL = torch.zeros((1, 4, bardist_loss_fn.num_bars), dtype=torch.float32)
    predictions_mean_BQ = bardist_loss_fn.mean(logits_BQL)
    assert torch.equal(predictions_mean_BQ, torch.zeros_like(predictions_mean_BQ))

    targets_BQ = torch.tensor([[0.0, 0.5, float("nan"), -0.5]], dtype=torch.float32)
    assert torch.isnan(targets_BQ[0, 2]).item()

    mse_mae_only_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=targets_BQ,
        bardist_loss_fn=bardist_loss_fn,
        ce_loss_weight=0.0,
        mse_loss_weight=1.0,
        mse_loss_clip=None,
        mae_loss_weight=1.0,
        mae_loss_clip=None,
    )
    assert torch.isfinite(mse_mae_only_loss).item()
    # MSE terms (valid only): (0.0 - 0.0)^2 + (0.0 - 0.5)^2 + (0.0 - (-0.5))^2 = 0.5
    # Mean is over all 4 positions (NaN position contributes 0.0): 0.5 / 4 = 0.125
    expected_mse = 0.125
    # MAE terms (valid only): |0.0 - 0.0| + |0.0 - 0.5| + |0.0 - (-0.5)| = 1.0
    # Mean over all 4 positions: 1.0 / 4 = 0.25
    expected_mae = 0.25
    expected_total = expected_mse + expected_mae
    assert mse_mae_only_loss.item() == expected_total


def test__compute_regression_loss__masks_nan_targets() -> None:
    borders = torch.linspace(-2.0, 2.0, steps=9, dtype=torch.float32)
    bardist_loss_fn = BarDistribution(borders=borders, ignore_nan_targets=True)
    logits_BQL = torch.zeros((1, 4, bardist_loss_fn.num_bars), dtype=torch.float32)

    rps_only_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=torch.full((1, 4), float("nan"), dtype=torch.float32),
        bardist_loss_fn=bardist_loss_fn,
        ce_loss_weight=0.0,
        crps_loss_weight=1.0,
        mse_loss_weight=1.0,
        mse_loss_clip=None,
        mae_loss_weight=1.0,
        mae_loss_clip=None,
    )
    assert torch.isfinite(rps_only_loss).item()
    assert rps_only_loss.item() == 0.0

    rls_only_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=torch.full((1, 4), float("nan"), dtype=torch.float32),
        bardist_loss_fn=bardist_loss_fn,
        ce_loss_weight=0.0,
        crls_loss_weight=1.0,
        mse_loss_weight=1.0,
        mse_loss_clip=None,
        mae_loss_weight=1.0,
        mae_loss_clip=None,
    )
    assert torch.isfinite(rls_only_loss).item()
    assert rls_only_loss.item() == 0.0


def test__compute_regression_loss__rps_vs_rls_matches_expected_value() -> None:
    """Check RPS (squared) vs RLS (log) ranked probability loss.

    Uses a deterministic 2-bin toy example so expected values are easy to verify.
    """
    borders = torch.tensor([0.0, 1.0, 2.0])
    bardist_loss_fn = BarDistribution(borders=borders, ignore_nan_targets=True)

    # Two bins. Desired probs: [0.25, 0.75] -> pred CDF: [0.25, 1.0]
    probs_L = torch.tensor([0.25, 0.75])
    logits_L = probs_L.log()
    logits_BQL = logits_L.view(1, 1, -1)

    # Target y in bin 1 -> target CDF: [0.0, 1.0]
    targets_BQ = torch.tensor([[1.2]])

    rps_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=targets_BQ,
        bardist_loss_fn=bardist_loss_fn,
        ce_loss_weight=0.0,
        crps_loss_weight=1.0,
        mse_loss_weight=0.0,
        mse_loss_clip=None,
        mae_loss_weight=0.0,
        mae_loss_clip=None,
    )

    rls_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=targets_BQ,
        bardist_loss_fn=bardist_loss_fn,
        ce_loss_weight=0.0,
        crls_loss_weight=1.0,
        mse_loss_weight=0.0,
        mse_loss_clip=None,
        mae_loss_weight=0.0,
        mae_loss_clip=None,
    )

    # second term is zero but is added for clarity
    expected_rps = (0.25 - 0) ** 2 + (1 - 1) ** 2

    # second term is zero but just added here for clarity
    expected_rls = -np.log(abs(0.25 + 0 - 1)) - np.log(abs(1 + 1 - 1))

    assert rls_loss.item() == pytest.approx(expected_rls)
    assert rps_loss.item() == pytest.approx(expected_rps)

    combined_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=targets_BQ,
        bardist_loss_fn=bardist_loss_fn,
        ce_loss_weight=0.0,
        crps_loss_weight=1.0,
        crls_loss_weight=1.0,
        mse_loss_weight=0.0,
        mse_loss_clip=None,
        mae_loss_weight=0.0,
        mae_loss_clip=None,
    )
    assert combined_loss.item() == pytest.approx(expected_rps + expected_rls)


@pytest.mark.parametrize(
    "loss_weights",
    [
        {"ce_loss_weight": 1.0},
        {"crps_loss_weight": 1.0},
        {"crls_loss_weight": 1.0},
        {"mse_loss_weight": 1.0},
        {"mae_loss_weight": 1.0},
        {"ce_loss_weight": 1.0, "crps_loss_weight": 1.0, "crls_loss_weight": 1.0},
    ],
)
def test__compute_regression_loss__reduces_every_term_to_a_scalar(
    loss_weights: dict[str, float],
) -> None:
    """Every term must be reduced before it is summed into the total.

    `ranked_probability_score_loss_from_bar_logits` returns one loss per query, so a
    term that forgets `.mean()` broadcasts `total_loss` to (B, Q) and `backward()`
    fails. More than one query is essential here: with Q=1 an unreduced term still
    holds a single element, so `.item()` succeeds and hides the missing reduction.
    """
    borders = torch.linspace(-2.0, 2.0, steps=9, dtype=torch.float32)
    bardist_loss_fn = BarDistribution(borders=borders, ignore_nan_targets=True)
    torch.manual_seed(0)
    logits_BQL = torch.randn(
        (2, 3, bardist_loss_fn.num_bars), dtype=torch.float32, requires_grad=True
    )
    targets_BQ = torch.tensor([[0.5, -1.0, 1.5], [-0.5, 1.0, 0.25]])

    total_loss = _compute_regression_loss(
        logits_BQL=logits_BQL,
        targets_BQ=targets_BQ,
        bardist_loss_fn=bardist_loss_fn,
        **{"ce_loss_weight": 0.0, **loss_weights},
    )

    assert total_loss.shape == ()
    # The symptom a non-scalar total actually produces during finetuning.
    total_loss.backward()
    assert logits_BQL.grad is not None


def test_regressor_dataset_and_collator_batches_type(
    variable_synthetic_regression_dataset_collection: list[
        tuple[np.ndarray, np.ndarray]
    ],
    regressor_instance: TabPFNRegressor,
) -> None:
    """Test that dataset and collator produce correctly-typed RegressorBatch objects."""
    X_list = [X for X, _ in variable_synthetic_regression_dataset_collection]
    y_list = [y for _, y in variable_synthetic_regression_dataset_collection]
    dataset_collection = get_preprocessed_dataset_chunks(
        regressor_instance,
        X_list,
        y_list,
        train_test_split,
        100,
        model_type="regressor",
        equal_split_size=True,
        data_shuffle_seed=42,
        preprocessing_random_state=0,
    )

    dl = DataLoader(
        dataset_collection,
        batch_size=1,
        collate_fn=meta_dataset_collator,
    )
    for batch in dl:
        assert isinstance(batch, RegressorBatch)
        for est_tensor in batch.X_context:
            assert isinstance(est_tensor, torch.Tensor)
            assert est_tensor.shape[0] == 1
        for est_tensor in batch.y_context:
            assert isinstance(est_tensor, torch.Tensor)
            assert est_tensor.shape[0] == 1

        assert isinstance(batch.cat_indices, list)
        for conf in batch.configs:
            for c in conf:
                assert isinstance(c, RegressorEnsembleConfig)

        assert isinstance(batch.X_query_raw, torch.Tensor)
        assert isinstance(batch.y_query_raw, torch.Tensor)
        assert batch.X_query_raw.shape[0] == 1
        assert batch.y_query_raw.shape[0] == 1
        assert batch.y_query.shape[0] == 1

        # The frame relating the two bar distributions. `fit_from_preprocessed`
        # never sees the target, so the regressor can only get it from here, and
        # the forward pass needs it to map an estimator's borders back.
        assert batch.y_train_std > 0.0
        np.testing.assert_allclose(
            batch.raw_space_bardist.borders.cpu().numpy(),
            batch.znorm_space_bardist.borders.cpu().double().numpy() * batch.y_train_std
            + batch.y_train_mean,
            rtol=1e-5,
        )
        break


@pytest.mark.parametrize(
    ("mean", "std", "expected_std"),
    [
        (3.0, 2.0, 2.0),  # Borders stay increasing: the std is kept.
        (0.0, 1e-20, 1e-20),  # A constant 0 target keeps distinct borders.
        (3.0, 1e-20, 3.0),  # Constant: the borders collapse onto the mean.
        (0.5, 1e-20, 1.0),
        (-1e9, 1e-20, 1e9),
        (1000.0, 1e-9, 1000.0),  # Nearly constant: collapses in float32.
    ],
)
def test__target_frame_std__falls_back_when_raw_borders_collapse(
    mean: float, std: float, expected_std: float
) -> None:
    znorm_borders = torch.linspace(-3.0, 3.0, steps=101)
    assert _target_frame_std(znorm_borders, mean, std) == expected_std


@pytest.mark.parametrize(
    ("constant", "expected_std"), [(3.0, 3.0), (0.5, 1.0), (-1e9, 1e9)]
)
def test__dataset_getitem__constant_context_target__keeps_borders_increasing(
    regressor_instance: TabPFNRegressor, constant: float, expected_std: float
) -> None:
    """A constant context target must not collapse the raw-space borders."""
    X = rng.normal(size=(40, 3))
    y = np.full(40, constant)
    dataset_collection = get_preprocessed_dataset_chunks(
        regressor_instance,
        [X],
        [y],
        train_test_split,
        100,
        model_type="regressor",
        equal_split_size=True,
        data_shuffle_seed=42,
        preprocessing_random_state=0,
    )

    batch = dataset_collection[0]

    assert isinstance(batch, RegressorBatch)
    assert batch.y_train_mean == constant
    assert batch.y_train_std == expected_std
    assert bool((batch.raw_space_bardist.borders.diff() > 0).all())
    np.testing.assert_array_equal(batch.y_query.numpy(), 0.0)


def test__finetuned_tabpfn_regressor__fit_with_target_constant_in_most_chunks(
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Chunks whose context target is constant must not abort finetuning."""
    X, _ = synthetic_regression_data
    y = np.full(X.shape[0], 3.0)
    y[0] = 4.0  # Not constant overall, but constant in most chunks.

    finetuned_reg = FinetunedTabPFNRegressor(
        device="cpu",
        epochs=1,
        n_finetune_ctx_plus_query_samples=50,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
        random_state=0,
    )
    with mock.patch(
        "tabpfn.architectures.tabpfn_v3_5.TabPFNV3p5.forward",
        autospec=True,
        side_effect=create_mock_architecture_forward_regression(),
    ):
        finetuned_reg.fit(X, y)

    assert finetuned_reg.is_fitted_


@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.int64, torch.float32, torch.float64]
)
def test__forward_with_loss__uses_raw_targets_for_member_pipeline(
    dtype: torch.dtype,
) -> None:
    """The member pipeline must receive query targets in their original units."""
    y_train = torch.tensor([100, 200, 300], dtype=dtype).numpy()
    pipeline = make_target_transform(None).fit(y_train.reshape(-1, 1))
    raw = torch.tensor([[150, 250]], dtype=dtype)
    standardized = ((raw - y_train.mean()) / y_train.std()).float()
    batch = mock.Mock(
        y_query=standardized,
        y_query_raw=raw,
        configs=[[mock.Mock(target_transform=pipeline, flip_target=False)]],
    )
    reg = FinetunedTabPFNRegressor(
        device="cpu",
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
    )
    reg._local_n_estimators_ = 1
    reg._bardist_loss = mock.Mock(num_bars=3)
    logits = torch.zeros(2, 1, 3)
    with (
        mock.patch.object(reg, "_training_forward", return_value=(None, [logits], [])),
        mock.patch(
            "tabpfn.finetuning.finetuned_regressor._compute_regression_loss"
        ) as loss,
    ):
        reg._forward_with_loss(batch)
    torch.testing.assert_close(loss.call_args.kwargs["targets_BQ"], standardized)


def test__forward_with_loss__target_sign_flip__own_buckets_and_negated_target() -> None:
    """forward() mirrors a flipped member's buckets; the loss must undo that."""
    y_train = np.array([100.0, 200.0, 300.0])
    pipeline = make_target_transform(None).fit(y_train.reshape(-1, 1))
    raw = torch.tensor([[150.0, 250.0]])
    standardized = ((raw - y_train.mean()) / y_train.std()).float()
    batch = mock.Mock(
        y_query=standardized,
        y_query_raw=raw,
        configs=[
            [mock.Mock(target_transform=pipeline, flip_target=False)],
            [mock.Mock(target_transform=pipeline, flip_target=True)],
        ],
    )
    reg = FinetunedTabPFNRegressor(
        device="cpu",
        n_estimators_finetune=2,
        n_estimators_validation=2,
        n_estimators_final_inference=2,
    )
    reg._local_n_estimators_ = 2
    reg._bardist_loss = mock.Mock(num_bars=3)
    plain = torch.arange(6.0).reshape(2, 1, 3)
    mirrored = torch.arange(6.0, 12.0).reshape(2, 1, 3)
    with (
        mock.patch.object(
            reg, "_training_forward", return_value=(None, [plain, mirrored], [])
        ),
        mock.patch(
            "tabpfn.finetuning.finetuned_regressor._compute_regression_loss"
        ) as loss,
    ):
        reg._forward_with_loss(batch)

    logits_BQL = loss.call_args.kwargs["logits_BQL"]
    torch.testing.assert_close(logits_BQL[0], plain[:, 0])
    torch.testing.assert_close(logits_BQL[1], mirrored[:, 0].flip(-1))
    torch.testing.assert_close(
        loss.call_args.kwargs["targets_BQ"], torch.cat([standardized, -standardized])
    )


@pytest.mark.parametrize("explicit_validation", [False, True])
def test__finetuned_tabpfn_regressor__2d_target__one_task_per_target(
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
    explicit_validation: bool,
) -> None:
    """A 2D target finetunes one model on one (X, y_k) task per target column."""
    X, y = synthetic_regression_data
    Y = np.stack([y, -2.0 * y + 1.0, X[:, 0]], axis=1).astype(np.float32)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=42
    )
    validation = {"X_val": X_test, "y_val": Y_test} if explicit_validation else {}
    finetuned_reg = FinetunedTabPFNRegressor(
        device="cpu",
        epochs=1,
        learning_rate=1e-4,
        validation_split_ratio=0.2,
        n_finetune_ctx_plus_query_samples=60,
        finetune_ctx_query_split_ratio=0.2,
        random_state=42,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
    )
    eval_results: list[EvalResult] = []
    evaluate_model = FinetunedTabPFNRegressor._evaluate_model

    def evaluate_and_record(self: FinetunedTabPFNRegressor, *args) -> EvalResult:
        eval_results.append(evaluate_model(self, *args))
        return eval_results[-1]

    with (
        mock.patch(
            "tabpfn.architectures.tabpfn_v3_5.TabPFNV3p5.forward",
            autospec=True,
            side_effect=create_mock_architecture_forward_regression(),
        ),
        mock.patch.object(
            finetuned_base,
            "get_preprocessed_dataset_chunks",
            wraps=finetuned_base.get_preprocessed_dataset_chunks,
        ) as chunks,
        mock.patch.object(
            FinetunedTabPFNRegressor, "_evaluate_model", evaluate_and_record
        ),
    ):
        finetuned_reg.fit(X_train, Y_train, **validation)

    y_raw = chunks.call_args.kwargs["y_raw"]
    assert len(y_raw) == 3
    assert all(col.ndim == 1 for col in y_raw)
    # A failing evaluation is logged and reported as NaN, so check it ran.
    assert eval_results
    assert all(np.isfinite(result.primary) for result in eval_results)
    inference = finetuned_reg.finetuned_inference_regressor_
    assert len({id(est.models_[0]) for est in inference.target_estimators_}) == 1
    assert finetuned_reg.predict(X_test).shape == (X_test.shape[0], 3)


def test__finetuned_tabpfn_regressor__2d_target__constant_column_is_not_trained_on(
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """A target that is constant in training cannot be standardized in the training
    loop. It is left out of training, and the final regressor still predicts it.
    """
    X, y = synthetic_regression_data
    Y = np.stack([y, 1000.0 * X[:, 1], np.full(len(y), 3.0)], axis=1)
    Y = Y.astype(np.float32)
    finetuned_reg = FinetunedTabPFNRegressor(
        device="cpu",
        epochs=1,
        n_finetune_ctx_plus_query_samples=50,
        random_state=0,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
    )

    with (
        mock.patch(
            "tabpfn.architectures.tabpfn_v3_5.TabPFNV3p5.forward",
            autospec=True,
            side_effect=create_mock_architecture_forward_regression(),
        ),
        mock.patch.object(
            finetuned_base,
            "get_preprocessed_dataset_chunks",
            wraps=finetuned_base.get_preprocessed_dataset_chunks,
        ) as chunks,
    ):
        finetuned_reg.fit(X, Y)

    assert len(chunks.call_args.kwargs["y_raw"]) == 2
    predictions = finetuned_reg.predict(X[:10])
    assert predictions.shape == (10, 3)
    np.testing.assert_allclose(predictions[:, 2], 3.0)


@pytest.mark.parametrize("n_targets", [1, 2])
def test__finetuned_tabpfn_regressor__only_constant_targets__raises_clear_error(
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
    n_targets: int,
) -> None:
    X, _ = synthetic_regression_data
    shape = (len(X),) if n_targets == 1 else (len(X), n_targets)
    y = np.full(shape, 3.0)
    finetuned_reg = FinetunedTabPFNRegressor(device="cpu", epochs=1)

    with pytest.raises(TabPFNValidationError, match="constant"):
        finetuned_reg.fit(X, y)


def _evaluate_with_predictions(
    y_train: np.ndarray, y_val: np.ndarray, predictions: np.ndarray
) -> EvalResult:
    """Run `_evaluate_model` with an eval regressor that predicts `predictions`."""
    eval_regressor = mock.Mock()
    eval_regressor.predict.return_value = predictions
    finetuned_reg = FinetunedTabPFNRegressor(device="cpu")
    finetuned_reg.finetuned_estimator_ = mock.Mock()
    with mock.patch.object(
        finetuned_regressor, "clone_model_for_evaluation", return_value=eval_regressor
    ):
        return finetuned_reg._evaluate_model(
            {}, np.zeros((len(y_train), 3)), y_train, np.zeros((len(y_val), 3)), y_val
        )


def test__evaluate_model__2d_target__weighs_targets_equally_whatever_their_scale() -> (
    None
):
    """The validation metric measures each target's error in standard deviations of
    its training values, so a large-scale target does not decide early stopping.
    """
    local_rng = np.random.default_rng(0)
    scales = np.array([1.0, 1000.0])
    y_train = local_rng.normal(size=(50, 2)) * scales
    y_val = local_rng.normal(size=(20, 2)) * scales
    # Half a standard deviation off on the first target, a quarter on the second.
    errors = np.std(y_train, axis=0) * [0.5, 0.25]

    result = _evaluate_with_predictions(y_train, y_val, y_val + errors)

    assert result.primary == pytest.approx((0.25 + 0.0625) / 2)


def test__evaluate_model__2d_target__constant_training_target_keeps_raw_error() -> None:
    """A target that is constant in training must not be divided by its ~0 std:
    its error would be inf, and early stopping would never see an improvement.
    """
    local_rng = np.random.default_rng(0)
    y_train = np.stack([local_rng.normal(size=50), np.full(50, 0.1)], axis=1).astype(
        np.float32
    )
    y_val = np.stack([local_rng.normal(size=20), np.ones(20)], axis=1)
    predictions = y_val.copy()
    predictions[:, 1] = 0.1

    result = _evaluate_with_predictions(y_train, y_val, predictions)

    assert result.primary == pytest.approx((0.0 + 0.81) / 2)


@pytest.mark.parametrize("y_val_columns", [slice(0, 2), 0])
def test__finetuned_tabpfn_regressor__validation_targets_of_another_shape__raise(
    synthetic_regression_data: tuple[np.ndarray, np.ndarray],
    y_val_columns: slice | int,
) -> None:
    """A validation target that does not match the training targets is rejected
    up front; every evaluation would otherwise fail and only log a warning.
    """
    X, y = synthetic_regression_data
    Y = np.stack([y, -y, 2.0 * y], axis=1)
    finetuned_reg = FinetunedTabPFNRegressor(
        device="cpu",
        epochs=1,
        n_finetune_ctx_plus_query_samples=60,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_final_inference=1,
        random_state=42,
    )

    with pytest.raises(TabPFNValidationError, match="y_val has shape"):
        finetuned_reg.fit(X, Y, X_val=X, y_val=Y[:, y_val_columns])
