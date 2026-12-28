#  Copyright (c) Prior Labs GmbH 2026.

"""Tests for the attention readout (`get_attention_readout`)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
import torch

from tabpfn import ModelSpecs, TabPFNClassifier, TabPFNRegressor
from tabpfn.architectures import tabpfn_v2_5, tabpfn_v3, tabpfn_v3_5
from tabpfn.architectures.shared.attention_readout import (
    head_averaged_attention_weights,
)
from tabpfn.constants import ModelVersion
from tabpfn.errors import TabPFNValidationError
from tabpfn.inference_config import InferenceConfig
from tabpfn.settings import settings

Version = Literal["v3", "v3.5"]
Task = Literal["classifier", "regressor"]
FitMode = Literal["low_memory", "fit_preprocessors", "fit_with_cache"]

N_TRAIN, N_TEST, N_FEATURES, N_CLASSES = 30, 7, 4, 3


def _architecture(
    version: Version, task: Task, *, icl_num_heads: int | None = None
) -> tuple[
    tabpfn_v3.TabPFNV3 | tabpfn_v3_5.TabPFNV3p5,
    tabpfn_v3.TabPFNV3Config | tabpfn_v3_5.TabPFNV3p5Config,
]:
    torch.manual_seed(0)
    if version == "v3":
        # v3 checkpoints are single-task: no classes means a regression model.
        config = tabpfn_v3.TabPFNV3Config(
            max_num_classes=N_CLASSES if task == "classifier" else 0,
            num_buckets=10,
            embed_dim=48,
            nlayers=2,
            icl_num_heads=icl_num_heads or 3,
            dist_embed_num_heads=3,
            feat_agg_num_heads=3,
        )
        return tabpfn_v3.get_architecture(config).eval(), config
    # Two query heads share one test KV head: exercises grouped-query attention.
    config_v35 = tabpfn_v3_5.TabPFNV3p5Config(
        max_num_classes=N_CLASSES,
        num_buckets=10,
        embed_dim=16,
        nlayers=2,
        icl_num_heads=icl_num_heads or 2,
        icl_num_kv_heads_test=1,
        dist_embed_num_heads=2,
        dist_embed_num_blocks=1,
        dist_embed_num_inducing_points=4,
        feat_agg_num_heads=2,
        feat_agg_num_blocks=1,
        feat_agg_num_cls_tokens=1,
    )
    return tabpfn_v3_5.get_architecture(config_v35).eval(), config_v35


def _estimator(
    version: Version,
    task: Task,
    *,
    fit_mode: FitMode = "fit_preprocessors",
    n_estimators: int = 2,
    specs: ModelSpecs | None = None,
    **kwargs: object,
) -> TabPFNClassifier | TabPFNRegressor:
    if specs is None:
        model, config = _architecture(version, task)
        task_type = "multiclass" if task == "classifier" else "regression"
        specs = ModelSpecs(
            model, config, InferenceConfig.get_default(task_type, ModelVersion.V2_5)
        )
    cls = TabPFNClassifier if task == "classifier" else TabPFNRegressor
    return cls(
        model_path=specs,
        device="cpu",
        n_estimators=n_estimators,
        random_state=0,
        fit_mode=fit_mode,
        inference_precision=torch.float32,
        **kwargs,
    )


def _data(task: Task) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N_TRAIN + N_TEST, N_FEATURES))
    y = (
        np.arange(N_TRAIN) % N_CLASSES
        if task == "classifier"
        else X[:N_TRAIN, 0] + 0.1 * rng.normal(size=N_TRAIN)
    )
    return X[:N_TRAIN], y, X[N_TRAIN:]


# --- Architecture level ------------------------------------------------------


def test__head_averaged_attention_weights__matches_attention_kernel() -> None:
    """Weights times values equal the dispatcher's output, head by head (GQA)."""
    torch.manual_seed(0)
    B, M, N, H, J, D = 2, 5, 9, 4, 2, 8
    q = torch.randn(B, M, H, D)
    k = torch.randn(B, N, J, D)
    v = torch.randn(B, N, J, D)
    scaling = tabpfn_v3_5.SoftmaxScalingMLP(num_heads=H, head_dim=D, n_hidden=16)
    torch.nn.init.normal_(scaling.query_mlp[-1].weight)

    out = tabpfn_v3_5._batched_scaled_dot_product_attention(
        q, k, v, softmax_scaling_layer=scaling
    )
    q_scaled = scaling(q, N)
    per_head = []
    for h in range(H):
        kv = h // (H // J)
        w_h = head_averaged_attention_weights(
            q_scaled[:, :, h : h + 1], k[:, :, kv : kv + 1]
        )
        torch.testing.assert_close(
            torch.einsum("bmn,bnd->bmd", w_h, v[:, :, kv]), out[:, :, h]
        )
        per_head.append(w_h)
    weights = head_averaged_attention_weights(q, k, scaling)
    torch.testing.assert_close(weights, torch.stack(per_head).mean(0))
    torch.testing.assert_close(weights.sum(-1), torch.ones(B, M))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA autocast")
def test__head_averaged_attention_weights__fp32_under_cuda_autocast() -> None:
    """Large scores stay finite under autocast, which would compute them in fp16.

    q . k = 8 * 100 * 100 = 80000 overflows fp16 (max 65504), so fp16 scores give
    `inf - inf = NaN` in the softmax. The attention kernel itself stays finite.
    """
    q = torch.full((1, 1, 1, 8), 100.0, device="cuda")
    k = torch.cat([q, -q], dim=1)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        weights = head_averaged_attention_weights(q, k)
    assert weights.dtype == torch.float32
    torch.testing.assert_close(weights.cpu(), torch.tensor([[[1.0, 0.0]]]))


@pytest.mark.parametrize("version", ["v3", "v3.5"])
def test__icl_attention_weights__reproduce_test_row_output(version: Version) -> None:
    """With one head, the test rows' attention output is weights @ values."""
    model, _ = _architecture(version, "classifier", icl_num_heads=1)
    attention = model.icl_blocks[-1].icl_attention
    torch.nn.init.normal_(attention.out_projection.weight)
    torch.manual_seed(1)
    n_train, emsize = 6, attention.head_dim
    x = torch.randn(2, n_train + 4, emsize)

    with torch.no_grad():
        out, _ = attention(x, n_train)
        weights = attention.attention_weights(x, n_train)
        values = attention.v_projection(x[:, :n_train])
        expected = attention.out_projection(weights @ values)
    assert weights.shape == (2, 4, n_train)
    torch.testing.assert_close(out[:, n_train:], expected)


@pytest.mark.parametrize("version", ["v3", "v3.5"])
@pytest.mark.parametrize("storage", [None, torch.int8])
def test__icl_attention_weights__cached_path(
    version: Version, storage: torch.dtype | None
) -> None:
    """From a KV cache entry, the weights match the uncached ones and the output."""
    model, _ = _architecture(version, "classifier", icl_num_heads=1)
    attention = model.icl_blocks[-1].icl_attention
    torch.nn.init.normal_(attention.out_projection.weight)
    torch.manual_seed(1)
    n_train = 6
    x = torch.randn(2, n_train + 4, attention.head_dim)

    with torch.no_grad():
        _, entry = attention(x, n_train, return_kv=True)
        entry = entry.at_storage_dtype(storage)
        x_test = x[:, n_train:]
        out, _ = attention(x_test, 0, cached_kv=entry)
        weights = attention.attention_weights(x_test, 0, cached_kv=entry)
        values = entry.value.float()
        if storage is not None:
            values = values * entry.value_scale.float()
        values = values[:, :, 0]  # the one KV head
        expected = attention.out_projection(weights @ values)
        uncached = attention.attention_weights(x, n_train)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    # int8 keys move the weights slightly away from the full-precision ones.
    tol = 1e-6 if storage is None else 2e-2
    torch.testing.assert_close(weights, uncached, atol=tol, rtol=tol)


# --- Estimator level ---------------------------------------------------------


@pytest.mark.parametrize("version", ["v3", "v3.5"])
@pytest.mark.parametrize(
    ("task", "layer"),
    [("classifier", "decoder"), ("classifier", "last_icl"), ("regressor", "last_icl")],
)
def test__get_attention_readout__shape_and_normalisation(
    version: Version, task: Task, layer: str
) -> None:
    X_train, y_train, X_test = _data(task)
    est = _estimator(version, task, n_estimators=3).fit(X_train, y_train)

    weights = est.get_attention_readout(X_test, layer)
    per_member = est.get_attention_readout(X_test, layer, average_over_estimators=False)

    assert weights.shape == (N_TEST, N_TRAIN)
    assert per_member.shape == (3, N_TEST, N_TRAIN)
    assert (per_member >= 0).all()
    np.testing.assert_allclose(per_member.sum(-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(weights, per_member.mean(0), atol=1e-6)


def test__get_attention_readout__defaults() -> None:
    X_train, y_train, X_test = _data("classifier")
    clf = _estimator("v3.5", "classifier").fit(X_train, y_train)
    np.testing.assert_array_equal(
        clf.get_attention_readout(X_test), clf.get_attention_readout(X_test, "decoder")
    )
    X_train, y_train, X_test = _data("regressor")
    reg = _estimator("v3.5", "regressor").fit(X_train, y_train)
    np.testing.assert_array_equal(
        reg.get_attention_readout(X_test), reg.get_attention_readout(X_test, "last_icl")
    )


@pytest.mark.parametrize("version", ["v3", "v3.5"])
def test__decoder_readout__class_vote_is_predict_proba(version: Version) -> None:
    """Summing the decoder weights per training label gives the class vote."""
    X_train, y_train, X_test = _data("classifier")
    clf = _estimator(
        version,
        "classifier",
        softmax_temperature=1.0,
        balance_probabilities=False,
    ).fit(X_train, y_train)

    per_member = clf.get_attention_readout(X_test, average_over_estimators=False)
    votes = np.stack(
        [per_member[..., y_train == c].sum(-1) for c in range(N_CLASSES)], axis=-1
    ).mean(0)

    np.testing.assert_allclose(votes, clf.predict_proba(X_test), atol=1e-3)


@pytest.mark.cpu_only
@pytest.mark.parametrize("version", ["v3", "v3.5"])
@pytest.mark.parametrize(
    ("task", "layer"),
    [("classifier", "decoder"), ("classifier", "last_icl"), ("regressor", "last_icl")],
)
@pytest.mark.parametrize("fit_mode", ["low_memory", "fit_with_cache"])
def test__get_attention_readout__same_for_every_fit_mode(
    version: Version, task: Task, layer: str, fit_mode: FitMode
) -> None:
    X_train, y_train, X_test = _data(task)
    reference = (
        _estimator(version, task)
        .fit(X_train, y_train)
        .get_attention_readout(X_test, layer, average_over_estimators=False)
    )
    est = _estimator(version, task, fit_mode=fit_mode).fit(X_train, y_train)
    # The cached forward computes the train rows' keys in a separate pass, which
    # moves the model's own outputs by up to ~1e-3; the readout moves with them.
    # `test__icl_attention_weights__cached_path` checks the cached path exactly.
    atol = 1e-3 if fit_mode == "fit_with_cache" and layer == "last_icl" else 1e-5
    np.testing.assert_allclose(
        est.get_attention_readout(X_test, layer, average_over_estimators=False),
        reference,
        atol=atol,
    )


@pytest.mark.parametrize("version", ["v3", "v3.5"])
def test__get_attention_readout__test_row_chunks(
    version: Version, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The KV-cache engine may predict in test-row chunks; the readout is the same."""
    X_train, y_train, X_test = _data("regressor")
    est = _estimator(version, "regressor", fit_mode="fit_with_cache").fit(
        X_train, y_train
    )
    full = est.get_attention_readout(X_test)
    monkeypatch.setattr(settings.tabpfn, "max_batched_test_rows", 2)
    np.testing.assert_allclose(est.get_attention_readout(X_test), full, atol=1e-6)


@pytest.mark.parametrize("task", ["classifier", "regressor"])
def test__get_attention_readout__row_subsampling(task: Task) -> None:
    """Each member's weights land on the rows it was given; the rest stay 0."""
    X_train, y_train, X_test = _data(task)
    est = _estimator("v3.5", task, inference_config={"SUBSAMPLE_SAMPLES": 12}).fit(
        X_train, y_train
    )

    per_member = est.get_attention_readout(
        X_test, "last_icl", average_over_estimators=False
    )

    rows = est.ensemble_preprocessor_.subsample_row_indices
    assert rows is not None
    assert per_member.shape == (2, N_TEST, N_TRAIN)
    for member, member_rows in enumerate(rows):
        unseen = np.setdiff1d(np.arange(N_TRAIN), member_rows)
        assert (per_member[member][:, unseen] == 0).all()
        np.testing.assert_allclose(per_member[member].sum(-1), 1.0, atol=1e-5)


def test__get_attention_readout__regressor_has_no_decoder() -> None:
    X_train, y_train, X_test = _data("regressor")
    reg = _estimator("v3.5", "regressor").fit(X_train, y_train)
    with pytest.raises(TabPFNValidationError, match="no attention decoder"):
        reg.get_attention_readout(X_test, "decoder")  # type: ignore[arg-type]


def test__get_attention_readout__unsupported_architecture() -> None:
    config = tabpfn_v2_5.TabPFNV2p5Config(
        emsize=8, features_per_group=1, max_num_classes=3, nhead=2, nlayers=1
    )
    specs = ModelSpecs(
        tabpfn_v2_5.get_architecture(config).eval(),
        config,
        InferenceConfig.get_default("multiclass", ModelVersion.V2_5),
    )
    X_train, y_train, X_test = _data("classifier")
    clf = TabPFNClassifier(model_path=specs, device="cpu", n_estimators=1).fit(
        X_train, y_train
    )
    with pytest.raises(TabPFNValidationError, match=r"v3 and v3\.5"):
        clf.get_attention_readout(X_test)


def test__get_attention_readout__constant_target_regressor() -> None:
    X_train, y_train, X_test = _data("regressor")
    reg = _estimator("v3.5", "regressor").fit(X_train, np.ones_like(y_train))
    with pytest.raises(TabPFNValidationError, match="constant target"):
        reg.get_attention_readout(X_test)


def test__get_attention_readout__constant_target_refit_does_not_reuse_old_fit() -> None:
    """A constant-target refit keeps no model, so an older executor must not leak."""
    X_train, y_train, X_test = _data("regressor")
    reg = _estimator("v3.5", "regressor").fit(X_train, y_train)
    reg.get_attention_readout(X_test)
    reg.fit(X_train + 20, np.ones_like(y_train))
    with pytest.raises(TabPFNValidationError, match="constant target"):
        reg.get_attention_readout(X_test)


@pytest.mark.parametrize("layer", ["decoder", "last_icl"])
def test__get_attention_readout__concurrent_calls_do_not_interfere(layer: str) -> None:
    """The readout is computed from each forward's own input, on no shared state.

    Two estimators share one model object, as threads serving one fitted model do.
    A readout call of the second, nested in the first one's ICL stage as a stand-in
    for another thread, has other training labels, so other weights over as many
    training rows. Neither call may break, or return the other one's weights.
    """
    X_train, y_train, X_test = _data("classifier")
    clf = _estimator("v3.5", "classifier").fit(X_train, y_train)
    specs = clf.model_path
    assert isinstance(specs, ModelSpecs)
    other = _estimator("v3.5", "classifier", specs=specs).fit(
        X_train, (y_train + 1) % N_CLASSES
    )
    first_icl_block = clf.executor_.model_caches[0].get_any().icl_blocks[0]
    assert other.executor_.model_caches[0].get_any().icl_blocks[0] is first_icl_block

    outer_alone = clf.get_attention_readout(X_test, layer=layer)
    nested_alone = other.get_attention_readout(X_test, layer="last_icl")
    assert not np.allclose(clf.get_attention_readout(X_test, "last_icl"), nested_alone)

    nested: list[np.ndarray] = []
    started: list[bool] = []

    def other_caller(*_: object, **__: object) -> None:
        # The nested call's own forward fires this hook too: run it only once.
        if not started:
            started.append(True)
            nested.append(other.get_attention_readout(X_test, layer="last_icl"))

    handle = first_icl_block.register_forward_pre_hook(other_caller)
    try:
        outer = clf.get_attention_readout(X_test, layer=layer)
    finally:
        handle.remove()

    np.testing.assert_array_equal(outer, outer_alone)
    np.testing.assert_array_equal(nested[0], nested_alone)


def test__get_attention_readout__several_targets() -> None:
    """A fit on several targets returns one readout per target, as fitted alone."""
    X_train, y_train, X_test = _data("regressor")
    Y = np.stack([y_train, -2.0 * y_train + X_train[:, 1]], axis=1)
    reg = _estimator("v3.5", "regressor").fit(X_train, Y)

    weights = reg.get_attention_readout(X_test)
    per_member = reg.get_attention_readout(X_test, average_over_estimators=False)

    assert weights.shape == (2, N_TEST, N_TRAIN)
    assert per_member.shape == (2, 2, N_TEST, N_TRAIN)
    for k in range(2):
        alone = _estimator("v3.5", "regressor").fit(X_train, Y[:, k])
        np.testing.assert_allclose(
            weights[k], alone.get_attention_readout(X_test), atol=1e-6
        )
