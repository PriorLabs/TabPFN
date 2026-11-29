#  Copyright (c) Prior Labs GmbH 2026.

"""Add Fingerprint Features Step."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterator
from typing_extensions import override

import numpy as np
import torch

from tabpfn.preprocessing.datamodel import FeatureModality, FeatureSchema
from tabpfn.preprocessing.pipeline_interface import (
    PipelineInput,
    PreprocessingStep,
    pipeline_input,
)

_CONSTANT = 2**64 - 1  # Use this to efficiently compute modulo 2**64
_MAX_COLLISION_RETRIES = 100

# Round to 12 decimal places before hashing to absorb floating-point
# noise (~1e-16) that prior preprocessing steps may introduce between
# batch and single-sample transforms. This applies to a step called on its own,
# as the GPU pipeline does; in a pipeline the step hashes `_given_rows` instead.
_HASH_ROUND_DECIMALS = 12

_HASH_BLOCK_BYTES = 1 << 26
"""Bytes of rows `_rows_and_rounded` and `_given_rows` copy to the host at a time.
Larger blocks cost host memory; smaller ones add a transfer per block, which the
per-row hashing outweighs until blocks get very small."""


def _to_host(X: np.ndarray | torch.Tensor) -> np.ndarray:
    return X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else X


def _rows_and_rounded(
    X: np.ndarray | torch.Tensor,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """`X`'s rows on the host, each with its rounding for hashing.

    The host holds one block of rows at a time.
    """
    itemsize = X.element_size() if isinstance(X, torch.Tensor) else X.itemsize
    rows = max(1, _HASH_BLOCK_BYTES // max(1, X.shape[1] * itemsize))
    for start in range(0, X.shape[0], rows):
        block = _to_host(X[start : start + rows])
        rounded = np.ascontiguousarray(np.around(block, decimals=_HASH_ROUND_DECIMALS))
        yield from zip(block, rounded, strict=True)


def _given_rows(given: PipelineInput) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The rows a pipeline was given, on the host as float64, each paired with
    itself as the values to hash.

    float64 holds every float32, float16 and integer below 2**53 exactly, so equal
    values hash alike whatever the caller's dtype. They are not rounded: no step has
    touched them, so there is no noise to absorb, and rounding to 12 decimal places
    would merge values below 5e-13. The host holds one block of rows at a time.
    """
    X, columns = given.X, given.feature_indices
    width = X.shape[1] if columns is None else len(columns)
    rows = max(1, _HASH_BLOCK_BYTES // max(1, width * np.dtype(np.float64).itemsize))
    for start in range(0, X.shape[0], rows):
        block = X[start : start + rows]
        if columns is not None and isinstance(block, torch.Tensor):
            block = block.index_select(1, torch.as_tensor(columns, device=block.device))
        elif columns is not None:
            block = block[:, columns]
        values = np.ascontiguousarray(_to_host(block), dtype=np.float64)
        yield from zip(values, values, strict=True)


def _hash_row_bytes(row_data: bytes, salt_bytes: bytes) -> float:
    """Hash pre-rounded row bytes with salt. Avoids repeated rounding."""
    _hash = int(hashlib.sha256(row_data + salt_bytes).hexdigest(), 16)
    return (_hash & _CONSTANT) / _CONSTANT


class AddFingerprintFeaturesStep(PreprocessingStep):
    """Adds a fingerprint feature to the features based on hash of each row.

    If `is_test = True`, it keeps the first hash even if there are collisions.
    If `is_test = False`, it handles hash collisions by counting up and rehashing
    until a unique hash is found.

    The idea is basically to add a random feature to help the model distinguish between
    identical rows. We use hashing to make sure the result does not depend on the order
    of the rows.

    In a `PreprocessingPipeline`, it hashes the rows the pipeline was given rather than
    the values earlier steps computed from them. Those values can differ in their last
    bits between processors and BLAS libraries, and a different last bit gives a row a
    different hash.

    The fingerprint column is returned via `added_columns` in the result, and the
    pipeline handles concatenation. The step does NOT modify the input array.
    """

    def __init__(self):
        super().__init__()
        self.added_fingerprint: np.ndarray | torch.Tensor | None = None

    @override
    def _fit(
        self,
        X: np.ndarray | torch.Tensor,
        feature_schema: FeatureSchema,
    ) -> FeatureSchema:
        # Store n_cells as a deterministic salt appended to every hash input.
        # This prevents the fingerprint for a given row from being the same
        # across different datasets, reducing the chance the model learns to
        # overfit on this feature.
        self.n_cells_ = X.shape[0] * X.shape[1]
        # Return input schema unchanged - pipeline handles adding fingerprint column
        return feature_schema

    @override
    def _transform(  # type: ignore
        self,
        X: np.ndarray | torch.Tensor,
        *,
        is_test: bool = False,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, FeatureModality]:
        """Transform the input and compute fingerprint.

        Args:
            X: Input array of shape (n_samples, n_features).
            is_test: If True, duplicate rows share the same fingerprint.

        Returns:
            The input X unchanged. Fingerprint is available via _get_added_columns().
        """
        salt = self.n_cells_
        salt_bytes = salt.to_bytes(8, "little", signed=False)

        given = pipeline_input()
        if given is None:
            rows = _rows_and_rounded(X)
        else:
            assert given.X.shape[0] == X.shape[0], "a step before this dropped rows"
            rows = _given_rows(given)

        X_h = np.zeros(X.shape[0], dtype=_to_host(X[:0]).dtype)
        if is_test:
            for i, (_, rounded) in enumerate(rows):
                X_h[i] = _hash_row_bytes(rounded.tobytes(), salt_bytes)
        else:
            # Handle hash collisions by counting up and rehashing
            seen_hashes = set()
            hash_counter: dict[float, int] = defaultdict(int)

            def _hash_with_offset(row_bytes: bytes, offset: int) -> float:
                ob = (salt + offset).to_bytes(8, "little", signed=False)
                return _hash_row_bytes(row_bytes, ob)

            for i, (row, rounded) in enumerate(rows):
                row_data = rounded.tobytes()

                # Calculate the base hash to identify the row content
                h_base = _hash_row_bytes(row_data, salt_bytes)

                # Start checking from the last known count for this row content
                add_to_hash = hash_counter[h_base]

                h = (
                    h_base
                    if add_to_hash == 0
                    else _hash_with_offset(row_data, add_to_hash)
                )

                # Resolve remaining collisions
                retries = 0
                while h in seen_hashes and not np.isnan(row).all():
                    add_to_hash += 1
                    retries += 1
                    if retries > _MAX_COLLISION_RETRIES:
                        raise RuntimeError(
                            f"Fingerprint hash collision not resolved after "
                            f"{_MAX_COLLISION_RETRIES} retries for row {i}."
                        )
                    h = _hash_with_offset(row_data, add_to_hash)

                X_h[i] = h
                seen_hashes.add(h)
                hash_counter[h_base] = add_to_hash + 1

        if isinstance(X, torch.Tensor):
            added_fingerprint = (
                torch.from_numpy(X_h).float().reshape(-1, 1).to(X.device)
            )
        else:
            added_fingerprint = X_h.reshape(-1, 1)

        return X, added_fingerprint, FeatureModality.NUMERICAL

    @override
    def num_added_features(self, n_samples: int, feature_schema: FeatureSchema) -> int:
        """Return the number of added features."""
        del n_samples, feature_schema
        return 1

    @override
    def added_feature_prefix(self) -> str:
        return "fingerprint"


__all__ = [
    "AddFingerprintFeaturesStep",
]
