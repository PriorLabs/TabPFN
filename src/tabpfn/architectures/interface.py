#  Copyright (c) Prior Labs GmbH 2026.

"""Defines the interface for modules containing architectures."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import asdict
from typing import Any, Literal, Protocol, overload
from typing_extensions import override

import torch
from pydantic.dataclasses import dataclass
from torch import Tensor, nn

AttentionReadout = Literal["decoder", "last_icl"]
"""An attention layer whose weights over the training rows can be read out.

- `"decoder"`: the classification decoder, whose weights are the class vote.
- `"last_icl"`: the last in-context-learning attention layer, for both tasks.
"""

RegressorAttentionReadout = Literal["last_icl"]
"""The attention readouts of a regressor: it has no attention decoder."""


@dataclass
class ArchitectureConfig:
    """Base configuration class that each architecture config should inherit from.

    Contains config keys common to all the architectures.
    """

    max_num_classes: int = -1
    """Maximum number of classes the model should support.

    Must be set to a value greater than 0 to support classification."""
    num_buckets: int = -1
    """In regression models: the number of buckets in the output bar distribution.

    Must be set to a value greater than 0 to support regression.
    """

    def get_unused_config(self, unparsed_config: dict[str, Any]) -> dict[str, Any]:
        """Returns items in the given config that were not parsed by this config.

        This emulates Pydantic's extra="allow" and __pydantic_extra__ feature, which
        unfortunately isn't supported for dataclasses.
        """
        return _get_unused_items(full_config=unparsed_config, used_config=asdict(self))


def _get_unused_items(
    full_config: dict[str, Any], used_config: dict[str, Any]
) -> dict[str, Any]:
    unused = {}
    for k, v in full_config.items():
        if k not in used_config:
            unused[k] = v
        elif isinstance(v, dict):
            subconfig_unused = _get_unused_items(v, used_config[k])
            if len(subconfig_unused) > 0:
                unused[k] = subconfig_unused
    return unused


@dataclasses.dataclass(frozen=True)
class PerformanceOptions:
    """Options controlling performance/memory trade-offs in the forward pass.

    Pass an instance of this class as the `performance_options` argument to
    `Architecture.forward` to tune memory usage and compute behaviour for a
    single call without changing model weights or configuration.

    These are purely optional performance tweaks.  Each architecture may
    choose to support, partially support, or silently ignore any individual
    option — they will never raise an error if an unsupported option is passed.
    """

    save_peak_memory_factor: int | None = None
    """Chunk factor for within-layer memory saving (attention, MLP, layer norm).

    When set, the attention computation, MLP, and layer-norm steps are split into
    `save_peak_memory_factor` chunks and executed sequentially, avoiding the need
    to materialise the full intermediate tensors.  `None` disables chunking
    (default).  Higher values reduce peak GPU memory, and can also increase
    throughput by reducing memory pressure and the number of CPU<->GPU
    synchronisation points required for memory allocations."""

    force_recompute_layer: bool | int = False
    """Enable activation checkpointing (gradient recomputation) for all layers.

    When ``True``, intermediate activations are not stored during the forward pass;
    instead they are recomputed from scratch during the backward pass.  This trades
    compute for memory and is useful when training with very large context sizes.
    Has no effect during inference (``torch.no_grad`` / ``torch.inference_mode``).

    Some models support passing an integer value, where 0 corresponds to no
    checkpointing, and higher values correspond to more aggressive checkpointing.
    This allows for finer tuning of the compute/memory tradeoff. Models will clip the
    value to their maximum supported level of checkpointing.
    """

    use_chunkwise_inference: bool = False
    """Use the chunked inference path that avoids materialising `(B, Ri, C, E)`.

    When `True`, the decoder iterates over test rows and feature groups in small
    chunks so that the full `(batch, rows, cols, embed)` tensor is never fully
    resident in memory at once.
    """

    enable_torch_compile: bool = False
    """If set to True, the model may decide to compile all or selected parts.

    Setting this to `True` can enable speedups for repeated inference but may
    result in longer inference time for the first forward pass, during which
    compile and autotune will be run. Tuning results are cached, so should
    persist across runs."""

    kv_cache_dtype: torch.dtype | None = None
    """Quantize each KV-cache layer to this dtype as it is constructed.

    ``None`` keeps the model's compute dtype. Architectures that support explicit
    KV-cache quantization can use this to avoid retaining a complete full-precision
    cache before converting it to its storage dtype.
    """

    kv_cache_follows_attention_grid: bool = False
    """Store a KV-cache layer at the grid its attention backend left the keys and
    values on (``kv_grid_dtype``), when there is one, instead of ``kv_cache_dtype``.
    """

    kv_cache_on_host: bool | None = None
    """Whether a KV cache keeps its keys and values in host memory.

    ``True`` keeps them there, and a forward on the cache copies to the device only
    what it reads. ``False`` keeps them on the device. ``None`` (default) lets the
    architecture decide. An architecture whose cache cannot be read from host memory
    ignores this option.

    The placement belongs to the cache: one built with its keys and values in host
    memory keeps them there when it is moved with ``to``, so a forward on the cache
    does not take this option again.
    """


class ArchitectureModule(Protocol):
    """Interface that modules containing model architectures should implement."""

    def parse_config(
        self, config: dict[str, Any]
    ) -> tuple[ArchitectureConfig, dict[str, Any]]:
        """Parses the given config dict into ArchitectureConfig or a subclass.

        This config will then be passed to get_architecture(), in order to construct the
        architecture object. This architecture should subclass ArchitectureConfig as
        necessary, to add its own keys.

        Unrecognised keys should be ignored during parsing, and returned in the `unused
        config items` dict.

        Args:
            config: Config dict to parse. This function should use Pydantic to
                verify that it matches the expected schema.

        Returns: a tuple (the parsed config, dict containing unused config items)

        Raises:
            pydantic.ValidationError: one or more of the values have the wrong type
        """
        ...

    def get_architecture(self, config: ArchitectureConfig) -> Architecture:
        """Construct a new instance of the model based on the given config.

        Args:
            config: The config returned by parse_config(). This method should use a
                runtime isinstance() check to downcast the config to this architecture's
                specific config class.

        Returns: the constructed architecture
        """
        ...


@dataclasses.dataclass(frozen=True)
class EstimatorBatchBudget:
    """What one forward pass may carry summed over batched estimators.

    Attributes:
        rows: Train plus test rows, or test rows when predicting from a KV cache.
        cells: Rows times prepared columns.
    """

    rows: int
    cells: int


#: The budget of the architectures that batch estimators, unless their config says
#: otherwise: the rows keep the ICL activations of a batch bounded, the cells are
#: the widest and tallest table a single estimator already supports.
DEFAULT_ESTIMATOR_BATCH_BUDGET = EstimatorBatchBudget(
    rows=32_768, cells=768 * 1_000_000
)


class Architecture(nn.Module, ABC):
    """The interface that all architectures must implement.

    Architectures are PyTorch modules, which is then wrapped by e.g.
    TabPFNClassifier or TabPFNRegressor to form the complete model.
    """

    supported_attention_readouts: frozenset[AttentionReadout] = frozenset()
    """The attention readouts `forward` can return, see its `attention_readout`.

    An architecture that lists any here takes an `attention_readout` keyword
    argument in `forward`. When it is given, `forward` must also get
    `only_return_standard_out=False`, and its output gains an
    `"attention_readout"` entry of shape `(test rows, batch size, train rows)`:
    the attention each test row pays to the training rows, averaged over heads,
    summing to 1 over the training rows. The readout is an argument of the call,
    not state of the model, so concurrent calls on one model do not interfere.
    """

    @overload
    @abstractmethod
    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: Literal[True] = True,
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        task_type: str | None = None,
        estimator_ids: list[int] | None = None,
    ) -> Tensor: ...

    @overload
    @abstractmethod
    def forward(
        self,
        x: Tensor | dict[str, Tensor],
        y: Tensor | dict[str, Tensor] | None,
        *,
        only_return_standard_out: Literal[False],
        categorical_inds: list[list[int]] | None = None,
        performance_options: PerformanceOptions | None = None,
        task_type: str | None = None,
        estimator_ids: list[int] | None = None,
    ) -> dict[str, Tensor]: ...

    @abstractmethod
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
        estimator_ids: list[int] | None = None,
    ) -> Tensor | dict[str, Tensor]:
        """Perform a forward pass.

        Args:
            x: The input data. Either:
                - A Tensor with shape
                  `[(train+test) rows, batch size, num input features]`.
                - A dictionary containing at least `{"main": x}`, where `x` is the
                  Tensor above. The dictionary may also contain additional keys, which
                  are relevant for particular encoders.

            y: The target data. Either:
                - A Tensor with shape `(train rows)`, `(train_rows, batch_size)`, or
                  shape `(train_rows, batch_size, 1)`.
                - A dictionary containing at least `{"main": y}`, where `y` is the
                  Tensor above. The dictionary may also contain additional keys, which
                  are relevant for particular encoders.
                - `None`, if there are no training rows, as when making predictions
                  using the KV cache.

            only_return_standard_out: Configures the return value, see "Returns" section
                below.

            categorical_inds: The indices of categorical features.

            performance_options: Performance and memory options for this forward pass.
                If None, uses defaults (no memory saving, no recomputation).
            task_type: The type of task, typically "classification" or "regression".
            estimator_ids: Zero-based ensemble positions, one per batch element.
                These stay fixed across batching, cache construction, and prediction.

        An architecture may also take an `additional_input` keyword argument: the
        `additional_model_input` given to `fit`, passed unchanged. It is passed
        only when given.
        An architecture that supports attention readouts also takes an
        `attention_readout` keyword argument, see `supported_attention_readouts`.
        It is passed only when a readout is asked for.

        Returns:
            If `only_return_standard_out`, then a Tensor of shape
            `(test rows, batch size, num classes)`, which is the output of the
            standard decoder.
            Otherwise, a dictionary containing the output of each decoder, and also:
                - "train_embeddings": The output of the encoder on the training data.
                  Only present when the forward pass actually ran the training
                  rows; a pass served from a `kv_cache` may omit it.
                - "test_embeddings": The output of the encoder on the test data.
            Particular models may also return additional information.
        """
        ...

    def get_default_performance_options(self) -> PerformanceOptions:
        """Return the default :class:`PerformanceOptions` for this architecture.

        Subclasses may override this to change the defaults, e.g. to enable
        memory-efficient inference by default for large models.
        """
        return PerformanceOptions(
            save_peak_memory_factor=None,
            force_recompute_layer=False,
            use_chunkwise_inference=False,
        )

    def get_supported_kv_cache_precisions(self) -> tuple[str, ...]:
        """KV cache storage dtypes this architecture supports (``fit_with_cache``).

        ``"auto"`` (keep the computed dtype) is always supported. Architectures
        whose cache implements quantization override this to additionally list
        e.g. ``"int8"``.
        """
        return ("auto",)

    def get_supported_sample_weight_modes(self) -> tuple[str, ...]:
        """The `SAMPLE_WEIGHT_MODE` values this architecture supports.

        An architecture that lists any mode takes two more keyword arguments in
        `forward`, passed only when `fit` was given per-row weights:
        `row_weights_NB2`, a tensor of shape `(train rows, batch size, 2)` in the
        dtype of `x`, holding `(sample_weight, label_reliability)` per train
        row with 1 as neutral, and `sample_weight_mode`, one of the listed
        modes. A cached
        predict passes them again, for a mode that acts in the decoder.
        Supporting `"learned"` also means taking `label_reliability`.
        """
        return ()

    @property
    def estimator_batch_budget(self) -> EstimatorBatchBudget:
        """How much one forward may carry summed over batched estimators.

        A zero budget means the architecture cannot run equal-shape estimators as
        one batched forward pass; the ``TABPFN_MAX_BATCHED_*`` settings override
        any other budget.
        """
        return EstimatorBatchBudget(rows=0, cells=0)

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """The row-level embedding dimension produced by this architecture.

        This is the size of each per-row latent representation, which can be
        used for downstream tasks such as clustering, feature analysis, search,
        or meta-learning.
        """
