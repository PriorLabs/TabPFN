# mypy: ignore-errors
# taken from https://github.com/sklearn-compat/sklearn-compat
"""Ease developer experience to support multiple versions of scikit-learn.

This file is intended to be vendored in your project if you do not want to depend on
`sklearn-compat` as a package. Then, you can import directly from this file.

Be aware that depending on `sklearn-compat` does not add any additional dependencies:
we are only depending on `scikit-learn`.

Version: 0.1.7
"""

from __future__ import annotations

import functools
import inspect
import platform
import sys
import types
from dataclasses import dataclass, field
from typing import Callable, Literal

import sklearn
from sklearn.utils.fixes import parse_version

# `packaging.version.Version`, without adding a `packaging` dependency
_BaseVersion = type(parse_version("1.0"))


class _SklearnVersion(_BaseVersion):
    """Version of the installed scikit-learn, comparable with plain strings.

    Version strings compare lexicographically: `"1.10.0" < "1.4"` is True, which
    broke maintained libraries (e.g. mlxtend 0.25.0) as soon as scikit-learn 1.10
    was installed. Comparing against `sklearn_version` is always semantic, even
    with the `sklearn_version < "1.4"` spelling.
    """

    __hash__ = _BaseVersion.__hash__  # defining `__eq__` below would drop it

    def _coerce(self, other):
        return parse_version(other) if isinstance(other, str) else other

    def __lt__(self, other):
        return super().__lt__(self._coerce(other))

    def __le__(self, other):
        return super().__le__(self._coerce(other))

    def __gt__(self, other):
        return super().__gt__(self._coerce(other))

    def __ge__(self, other):
        return super().__ge__(self._coerce(other))

    def __eq__(self, other):
        return super().__eq__(self._coerce(other))

    def __ne__(self, other):
        return super().__ne__(self._coerce(other))


sklearn_version = _SklearnVersion(parse_version(sklearn.__version__).base_version)


########################################################################################
# The following code does not depend on the sklearn version
########################################################################################


# tags infrastructure
def _dataclass_args():
    if sys.version_info < (3, 10):
        return {}
    return {"slots": True}


def get_tags(estimator):
    """Get estimator tags in a consistent format across different sklearn versions.

    This function provides compatibility between sklearn versions before and after 1.6.
    It returns either a Tags object (sklearn >= 1.6) or a converted Tags object from
    the dictionary format (sklearn < 1.6) containing metadata about the estimator's
    requirements and capabilities.

    Parameters
    ----------
    estimator : estimator object
        A scikit-learn estimator instance.

    Returns
    -------
    tags : Tags
        An object containing metadata about the estimator's requirements and
        capabilities (e.g., input types, fitting requirements, classifier/regressor
        specific tags).
    """
    try:
        from sklearn.utils._tags import get_tags

        return get_tags(estimator)
    except ImportError:
        from sklearn.utils._tags import _safe_tags

        return _to_new_tags(_safe_tags(estimator), estimator)


def _to_new_tags(old_tags, estimator=None):
    """Utility function convert old tags (dictionary) to new tags (dataclass)."""
    input_tags = InputTags(
        one_d_array="1darray" in old_tags["X_types"],
        two_d_array="2darray" in old_tags["X_types"],
        three_d_array="3darray" in old_tags["X_types"],
        sparse="sparse" in old_tags["X_types"],
        categorical="categorical" in old_tags["X_types"],
        string="string" in old_tags["X_types"],
        dict="dict" in old_tags["X_types"],
        positive_only=old_tags["requires_positive_X"],
        allow_nan=old_tags["allow_nan"],
        pairwise=old_tags["pairwise"],
    )
    target_tags = TargetTags(
        required=old_tags["requires_y"],
        one_d_labels="1dlabels" in old_tags["X_types"],
        two_d_labels="2dlabels" in old_tags["X_types"],
        positive_only=old_tags["requires_positive_y"],
        multi_output=old_tags["multioutput"] or old_tags["multioutput_only"],
        single_output=not old_tags["multioutput_only"],
    )
    if estimator is not None and (
        hasattr(estimator, "transform") or hasattr(estimator, "fit_transform")
    ):
        transformer_tags = TransformerTags(
            preserves_dtype=old_tags["preserves_dtype"],
        )
    else:
        transformer_tags = None
    estimator_type = getattr(estimator, "_estimator_type", None)
    if estimator_type == "classifier":
        classifier_tags = ClassifierTags(
            poor_score=old_tags["poor_score"],
            multi_class=not old_tags["binary_only"],
            multi_label=old_tags["multilabel"],
        )
    else:
        classifier_tags = None
    if estimator_type == "regressor":
        regressor_tags = RegressorTags(
            poor_score=old_tags["poor_score"],
        )
    else:
        regressor_tags = None
    return Tags(
        estimator_type=estimator_type,
        target_tags=target_tags,
        transformer_tags=transformer_tags,
        classifier_tags=classifier_tags,
        regressor_tags=regressor_tags,
        input_tags=input_tags,
        # Array-API was introduced in 1.3, we need to default to False if not inside
        # the old-tags.
        array_api_support=old_tags.get("array_api_support", False),
        no_validation=old_tags["no_validation"],
        non_deterministic=old_tags["non_deterministic"],
        requires_fit=old_tags["requires_fit"],
        _skip_test=old_tags["_skip_test"],
    )


########################################################################################
# Upgrading for scikit-learn 1.3
########################################################################################

if sklearn_version < parse_version("1.3"):
    # parameter validation
    def _fit_context(*, prefer_skip_nested_validation):
        """Decorator to run the fit methods of estimators within context managers."""

        def decorator(fit_method):
            @functools.wraps(fit_method)
            def wrapper(estimator, *args, **kwargs):
                estimator._validate_params()
                return fit_method(estimator, *args, **kwargs)

            return wrapper

        return decorator

    def validate_params(parameter_constraints, *, prefer_skip_nested_validation):
        """Validate the parameters of an estimator."""
        from sklearn.utils._param_validation import validate_params

        return validate_params(parameter_constraints)

else:
    # parameter validation

    from sklearn.base import _fit_context  # noqa: F401
    from sklearn.utils._param_validation import validate_params  # noqa: F401


########################################################################################
# Upgrading for scikit-learn 1.4
########################################################################################


if sklearn_version < parse_version("1.4"):

    def _is_fitted(estimator, attributes=None, all_or_any=all):
        """Determine if an estimator is fitted

        Parameters
        ----------
        estimator : estimator instance
            Estimator instance for which the check is performed.

        attributes : str, list or tuple of str, default=None
            Attribute name(s) given as string or a list/tuple of strings
            Eg.: ``["coef_", "estimator_", ...], "coef_"``

            If `None`, `estimator` is considered fitted if there exist an
            attribute that ends with a underscore and does not start with double
            underscore.

        all_or_any : callable, {all, any}, default=all
            Specify whether all or any of the given attributes must exist.

        Returns
        -------
        fitted : bool
            Whether the estimator is fitted.
        """
        if attributes is not None:
            if not isinstance(attributes, (list, tuple)):
                attributes = [attributes]
            return all_or_any([hasattr(estimator, attr) for attr in attributes])

        if hasattr(estimator, "__sklearn_is_fitted__"):
            return estimator.__sklearn_is_fitted__()

        fitted_attrs = [
            v for v in vars(estimator) if v.endswith("_") and not v.startswith("__")
        ]
        return len(fitted_attrs) > 0

    if sklearn_version < parse_version("1.3"):

        def process_routing(_obj, _method, /, **kwargs):
            raise NotImplementedError(
                "Metadata routing is not implemented in scikit-learn < 1.3"
            )

        def _raise_for_params(params, owner, method):
            raise NotImplementedError(
                "Metadata routing is not implemented in scikit-learn < 1.3"
            )

    else:

        def process_routing(_obj, _method, /, **kwargs):
            """Validate and route input parameters."""
            from sklearn.utils._metadata_requests import process_routing

            return process_routing(_obj, _method, other_params=None, **kwargs)

        def _raise_for_params(params, owner, method):
            """Raise an error if metadata routing is not enabled and params are passed."""
            from sklearn.utils._metadata_requests import _routing_enabled

            caller = (
                f"{owner.__class__.__name__}.{method}"
                if method
                else owner.__class__.__name__
            )
            if not _routing_enabled() and params:
                raise ValueError(
                    f"Passing extra keyword arguments to {caller} is only supported if"
                    " enable_metadata_routing=True, which you can set using"
                    " `sklearn.set_config`. See the User Guide"
                    " <https://scikit-learn.org/stable/metadata_routing.html> for more"
                    f" details. Extra parameters passed are: {set(params)}"
                )

else:
    from sklearn.utils.metadata_routing import (
        _raise_for_params,  # noqa: F401
        process_routing,  # noqa: F401
    )
    from sklearn.utils.validation import (
        _is_fitted,  # noqa: F401
    )


########################################################################################
# Upgrading for scikit-learn 1.5
########################################################################################


if sklearn_version < parse_version("1.5"):
    # chunking
    # extmath
    # fixes
    from sklearn.utils import (
        _IS_32BIT,  # noqa: F401
        _approximate_mode,  # noqa: F401
        _in_unstable_openblas_configuration,  # noqa: F401
        gen_batches,  # noqa: F401
        gen_even_slices,  # noqa: F401
        get_chunk_n_rows,  # noqa: F401
        safe_sqr,  # noqa: F401
    )
    from sklearn.utils import _chunk_generator as chunk_generator  # noqa: F401

    _IS_WASM = platform.machine() in ["wasm32", "wasm64"]
    # indexing
    # mask
    # missing
    # optional dependencies
    # user interface
    # validation
    from sklearn.utils import (
        _determine_key_type,  # noqa: F401
        _get_column_indices,  # noqa: F401
        _print_elapsed_time,  # noqa: F401
        _safe_assign,  # noqa: F401
        _safe_indexing,  # noqa: F401
        _to_object_array,  # noqa: F401
        axis0_safe_slice,  # noqa: F401
        check_matplotlib_support,  # noqa: F401
        check_pandas_support,  # noqa: F401
        indices_to_mask,  # noqa: F401
        is_scalar_nan,  # noqa: F401
        resample,  # noqa: F401
        safe_mask,  # noqa: F401
        shuffle,  # noqa: F401
    )
    from sklearn.utils import _is_pandas_na as is_pandas_na  # noqa: F401
else:
    # chunking
    from sklearn.utils._chunking import (
        chunk_generator,  # noqa: F401
        gen_batches,  # noqa: F401
        gen_even_slices,  # noqa: F401
        get_chunk_n_rows,  # noqa: F401
    )

    # indexing
    from sklearn.utils._indexing import (
        _determine_key_type,  # noqa: F401
        _get_column_indices,  # noqa: F401
        _safe_assign,  # noqa: F401
        _safe_indexing,  # noqa: F401
        resample,  # noqa: F401
        shuffle,  # noqa: F401
    )

    # mask
    from sklearn.utils._mask import (
        axis0_safe_slice,  # noqa: F401
        indices_to_mask,  # noqa: F401
        safe_mask,  # noqa: F401
    )

    # missing
    from sklearn.utils._missing import (
        is_pandas_na,  # noqa: F401
        is_scalar_nan,  # noqa: F401
    )

    # optional dependencies
    from sklearn.utils._optional_dependencies import (  # noqa: F401
        check_matplotlib_support,
        check_pandas_support,  # noqa: F401
    )

    # user interface
    from sklearn.utils._user_interface import _print_elapsed_time  # noqa: F401

    # extmath
    from sklearn.utils.extmath import (
        _approximate_mode,  # noqa: F401
        safe_sqr,  # noqa: F401
    )

    # fixes
    from sklearn.utils.fixes import (
        _IS_32BIT,  # noqa: F401
        _IS_WASM,  # noqa: F401
        _in_unstable_openblas_configuration,  # noqa: F401
    )

    # validation
    from sklearn.utils.validation import _to_object_array  # noqa: F401

########################################################################################
# Upgrading for scikit-learn 1.6
########################################################################################


if sklearn_version < parse_version("1.6"):
    # base
    def is_clusterer(estimator):
        """Return True if the given estimator is (probably) a clusterer."""
        return get_tags(estimator).estimator_type == "clusterer"

    # test_common
    def type_of_target(y, input_name="", *, raise_unknown=False):
        # fix for raise_unknown which is introduced in scikit-learn 1.6
        from sklearn.utils.multiclass import type_of_target

        def _raise_or_return(target_type):
            """Depending on the value of raise_unknown, either raise an error or
            return 'unknown'.
            """
            if raise_unknown and target_type == "unknown":
                input = input_name if input_name else "data"
                raise ValueError(f"Unknown label type for {input}: {y!r}")
            else:
                return target_type

        target_type = type_of_target(y, input_name=input_name)
        return _raise_or_return(target_type)

    def _construct_instances(Estimator):
        # Imported lazily so that `import tabpfn` does not pull in
        # sklearn.utils.estimator_checks (see module __getattr__ below).
        from sklearn.utils.estimator_checks import (  # noqa: PLC0415
            _construct_instance,
        )

        yield _construct_instance(Estimator)

    # validation
    def validate_data(
        _estimator,
        /,
        X="no_validation",
        y="no_validation",
        reset=True,
        validate_separately=False,
        skip_check_array=False,
        **kwargs,
    ):
        """Validate input data and set or check feature names and counts of the input.

        See the original scikit-learn documentation:
        https://scikit-learn.org/stable/modules/generated/sklearn.utils.validation.validate_data.html#sklearn.utils.validation.validate_data
        """
        if skip_check_array:
            _check_n_features(_estimator, X, reset=reset)
            _check_feature_names(_estimator, X, reset=reset)

            no_val_X = isinstance(X, str) and X == "no_validation"
            no_val_y = y is None or isinstance(y, str) and y == "no_validation"
            if not no_val_X and no_val_y:
                out = X
            elif no_val_X and not no_val_y:
                out = y
            else:
                out = X, y
            return out
        else:
            if "ensure_all_finite" in kwargs:
                force_all_finite = kwargs.pop("ensure_all_finite")
            else:
                force_all_finite = True
            return _estimator._validate_data(
                X=X,
                y=y,
                reset=reset,
                validate_separately=validate_separately,
                force_all_finite=force_all_finite,
                **kwargs,
            )

    def _check_n_features(estimator, X, *, reset):
        """Set the `n_features_in_` attribute, or check against it on an estimator."""
        return estimator._check_n_features(X, reset=reset)

    def _check_feature_names(estimator, X, *, reset):
        """Check `input_features` and generate names if needed."""
        return estimator._check_feature_names(X, reset=reset)

    def check_array(
        array,
        accept_sparse=False,
        *,
        accept_large_sparse=True,
        dtype="numeric",
        order=None,
        copy=False,
        force_writeable=False,
        ensure_all_finite=None,
        ensure_non_negative=False,
        ensure_2d=True,
        allow_nd=False,
        ensure_min_samples=1,
        ensure_min_features=1,
        estimator=None,
        input_name="",
    ):
        """Input validation on an array, list, sparse matrix or similar.

        Check the original documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.utils.check_array.html
        """
        from sklearn.utils.validation import check_array as _check_array

        if ensure_all_finite is not None:
            force_all_finite = ensure_all_finite
        else:
            force_all_finite = True

        check_array_params = inspect.signature(_check_array).parameters
        kwargs = {}
        if "force_writeable" in check_array_params:
            kwargs["force_writeable"] = force_writeable
        if "ensure_non_negative" in check_array_params:
            kwargs["ensure_non_negative"] = ensure_non_negative

        return _check_array(
            array,
            accept_sparse=accept_sparse,
            accept_large_sparse=accept_large_sparse,
            dtype=dtype,
            order=order,
            copy=copy,
            force_all_finite=force_all_finite,
            ensure_2d=ensure_2d,
            allow_nd=allow_nd,
            ensure_min_samples=ensure_min_samples,
            ensure_min_features=ensure_min_features,
            estimator=estimator,
            input_name=input_name,
            **kwargs,
        )

    def check_X_y(
        X,
        y,
        accept_sparse=False,
        *,
        accept_large_sparse=True,
        dtype="numeric",
        order=None,
        copy=False,
        force_writeable=False,
        ensure_all_finite=None,
        ensure_2d=True,
        allow_nd=False,
        multi_output=False,
        ensure_min_samples=1,
        ensure_min_features=1,
        y_numeric=False,
        estimator=None,
    ):
        """Input validation for standard estimators.

        Check the original documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.utils.check_X_y.html
        """
        from sklearn.utils.validation import check_X_y as _check_X_y

        if ensure_all_finite is not None:
            force_all_finite = ensure_all_finite
        else:
            force_all_finite = True

        check_X_y_params = inspect.signature(_check_X_y).parameters
        kwargs = {}
        if "force_writeable" in check_X_y_params:
            kwargs["force_writeable"] = force_writeable

        return _check_X_y(
            X,
            y,
            accept_sparse=accept_sparse,
            accept_large_sparse=accept_large_sparse,
            dtype=dtype,
            order=order,
            copy=copy,
            force_all_finite=force_all_finite,
            ensure_2d=ensure_2d,
            allow_nd=allow_nd,
            multi_output=multi_output,
            ensure_min_samples=ensure_min_samples,
            ensure_min_features=ensure_min_features,
            y_numeric=y_numeric,
            estimator=estimator,
            **kwargs,
        )

    # tags infrastructure
    @dataclass(**_dataclass_args())
    class InputTags:
        """Tags for the input data.

        Parameters
        ----------
        one_d_array : bool, default=False
            Whether the input can be a 1D array.

        two_d_array : bool, default=True
            Whether the input can be a 2D array. Note that most common
            tests currently run only if this flag is set to ``True``.

        three_d_array : bool, default=False
            Whether the input can be a 3D array.

        sparse : bool, default=False
            Whether the input can be a sparse matrix.

        categorical : bool, default=False
            Whether the input can be categorical.

        string : bool, default=False
            Whether the input can be an array-like of strings.

        dict : bool, default=False
            Whether the input can be a dictionary.

        positive_only : bool, default=False
            Whether the estimator requires positive X.

        allow_nan : bool, default=False
            Whether the estimator supports data with missing values encoded as `np.nan`.

        pairwise : bool, default=False
            This boolean attribute indicates whether the data (`X`),
            :term:`fit` and similar methods consists of pairwise measures
            over samples rather than a feature representation for each
            sample.  It is usually `True` where an estimator has a
            `metric` or `affinity` or `kernel` parameter with value
            'precomputed'. Its primary purpose is to support a
            :term:`meta-estimator` or a cross validation procedure that
            extracts a sub-sample of data intended for a pairwise
            estimator, where the data needs to be indexed on both axes.
            Specifically, this tag is used by
            `sklearn.utils.metaestimators._safe_split` to slice rows and
            columns.
        """

        one_d_array: bool = False
        two_d_array: bool = True
        three_d_array: bool = False
        sparse: bool = False
        categorical: bool = False
        string: bool = False
        dict: bool = False
        positive_only: bool = False
        allow_nan: bool = False
        pairwise: bool = False

    @dataclass(**_dataclass_args())
    class TargetTags:
        """Tags for the target data.

        Parameters
        ----------
        required : bool
            Whether the estimator requires y to be passed to `fit`,
            `fit_predict` or `fit_transform` methods. The tag is ``True``
            for estimators inheriting from `~sklearn.base.RegressorMixin`
            and `~sklearn.base.ClassifierMixin`.

        one_d_labels : bool, default=False
            Whether the input is a 1D labels (y).

        two_d_labels : bool, default=False
            Whether the input is a 2D labels (y).

        positive_only : bool, default=False
            Whether the estimator requires a positive y (only applicable
            for regression).

        multi_output : bool, default=False
            Whether a regressor supports multi-target outputs or a classifier supports
            multi-class multi-output.

        single_output : bool, default=True
            Whether the target can be single-output. This can be ``False`` if the
            estimator supports only multi-output cases.
        """

        required: bool
        one_d_labels: bool = False
        two_d_labels: bool = False
        positive_only: bool = False
        multi_output: bool = False
        single_output: bool = True

    @dataclass(**_dataclass_args())
    class TransformerTags:
        """Tags for the transformer.

        Parameters
        ----------
        preserves_dtype : list[str], default=["float64"]
            Applies only on transformers. It corresponds to the data types
            which will be preserved such that `X_trans.dtype` is the same
            as `X.dtype` after calling `transformer.transform(X)`. If this
            list is empty, then the transformer is not expected to
            preserve the data type. The first value in the list is
            considered as the default data type, corresponding to the data
            type of the output when the input data type is not going to be
            preserved.
        """

        preserves_dtype: list[str] = field(default_factory=lambda: ["float64"])

    @dataclass(**_dataclass_args())
    class ClassifierTags:
        """Tags for the classifier.

        Parameters
        ----------
        poor_score : bool, default=False
            Whether the estimator fails to provide a "reasonable" test-set
            score, which currently for classification is an accuracy of
            0.83 on ``make_blobs(n_samples=300, random_state=0)``. The
            datasets and values are based on current estimators in scikit-learn
            and might be replaced by something more systematic.

        multi_class : bool, default=True
            Whether the classifier can handle multi-class
            classification. Note that all classifiers support binary
            classification. Therefore this flag indicates whether the
            classifier is a binary-classifier-only or not.

        multi_label : bool, default=False
            Whether the classifier supports multi-label output.
        """

        poor_score: bool = False
        multi_class: bool = True
        multi_label: bool = False

    @dataclass(**_dataclass_args())
    class RegressorTags:
        """Tags for the regressor.

        Parameters
        ----------
        poor_score : bool, default=False
            Whether the estimator fails to provide a "reasonable" test-set
            score, which currently for regression is an R2 of 0.5 on
            ``make_regression(n_samples=200, n_features=10,
            n_informative=1, bias=5.0, noise=20, random_state=42)``. The
            dataset and values are based on current estimators in scikit-learn
            and might be replaced by something more systematic.
        """

        poor_score: bool = False

    @dataclass(**_dataclass_args())
    class Tags:
        """Tags for the estimator.

        See :ref:`estimator_tags` for more information.

        Parameters
        ----------
        estimator_type : str or None
            The type of the estimator. Can be one of:
            - "classifier"
            - "regressor"
            - "transformer"
            - "clusterer"
            - "outlier_detector"
            - "density_estimator"

        target_tags : :class:`TargetTags`
            The target(y) tags.

        transformer_tags : :class:`TransformerTags` or None
            The transformer tags.

        classifier_tags : :class:`ClassifierTags` or None
            The classifier tags.

        regressor_tags : :class:`RegressorTags` or None
            The regressor tags.

        array_api_support : bool, default=False
            Whether the estimator supports Array API compatible inputs.

        no_validation : bool, default=False
            Whether the estimator skips input-validation. This is only meant for
            stateless and dummy transformers!

        non_deterministic : bool, default=False
            Whether the estimator is not deterministic given a fixed ``random_state``.

        requires_fit : bool, default=True
            Whether the estimator requires to be fitted before calling one of
            `transform`, `predict`, `predict_proba`, or `decision_function`.

        _skip_test : bool, default=False
            Whether to skip common tests entirely. Don't use this unless
            you have a *very good* reason.

        input_tags : :class:`InputTags`
            The input data(X) tags.
        """

        estimator_type: str | None
        target_tags: TargetTags
        transformer_tags: TransformerTags | None = None
        classifier_tags: ClassifierTags | None = None
        regressor_tags: RegressorTags | None = None
        array_api_support: bool = False
        no_validation: bool = False
        non_deterministic: bool = False
        requires_fit: bool = True
        _skip_test: bool = False
        input_tags: InputTags = field(default_factory=InputTags)

    def _patched_more_tags(estimator, expected_failed_checks):
        original_class_more_tags = estimator.__class__._more_tags

        def patched_instance_more_tags(self):
            """Instance-level _more_tags that combines class tags with _xfail_checks"""
            # Get tags from class-level _more_tags
            tags = original_class_more_tags(self)
            # Update with the xfail checks
            tags.update({"_xfail_checks": expected_failed_checks})
            return tags

        # Patch both class and instance level
        estimator.__class__._more_tags = patched_instance_more_tags
        estimator._more_tags = types.MethodType(patched_instance_more_tags, estimator)
        return estimator

    def check_estimator(
        estimator=None,
        generate_only=False,
        *,
        legacy: bool = True,
        expected_failed_checks: dict[str, str] | None = None,
        on_skip: Literal["warn"] | None = "warn",
        on_fail: Literal["raise", "warn"] | None = "raise",
        callback: Callable | None = None,
    ):
        # legacy, on_skip, on_fail, and callback are not supported and ignored
        from sklearn.utils.estimator_checks import check_estimator

        return check_estimator(
            _patched_more_tags(estimator, expected_failed_checks),
            generate_only=generate_only,
        )

    def parametrize_with_checks(
        estimators,
        *,
        legacy: bool = True,
        expected_failed_checks: Callable | None = None,
    ):
        # legacy is not supported and ignored
        from sklearn.utils.estimator_checks import parametrize_with_checks

        estimators = [
            _patched_more_tags(estimator, expected_failed_checks(estimator))
            for estimator in estimators
        ]

        return parametrize_with_checks(estimators)

else:
    # base
    from sklearn.base import is_clusterer  # noqa: F401

    # test_common
    # tags infrastructure
    from sklearn.utils import (
        ClassifierTags,
        InputTags,
        RegressorTags,
        Tags,
        TargetTags,
        TransformerTags,
    )
    from sklearn.utils.multiclass import type_of_target  # noqa: F401

    # validation
    from sklearn.utils.validation import (
        _check_feature_names,  # noqa: F401
        _check_n_features,  # noqa: F401
        check_array,  # noqa: F401
        check_X_y,  # noqa: F401
        validate_data,  # noqa: F401
    )

########################################################################################
# Upgrading for scikit-learn 1.8
########################################################################################

if sklearn_version < parse_version("1.8"):
    if sklearn_version < parse_version("1.4"):

        def is_pandas_df(X):
            """Return True if the X is a pandas dataframe."""
            try:
                pd = sys.modules["pandas"]
            except KeyError:
                return False
            return isinstance(X, pd.DataFrame)

        def is_pandas_df_or_series(X):
            """Return True if the X is a pandas dataframe or series."""
            try:
                pd = sys.modules["pandas"]
            except KeyError:
                return False
            return isinstance(X, (pd.DataFrame, pd.Series))

        def is_polars_df(X):
            """Return True if the X is a polars dataframe."""
            try:
                pl = sys.modules["polars"]
            except KeyError:
                return False
            return isinstance(X, pl.DataFrame)

    else:
        from sklearn.utils.validation import _is_pandas_df as is_pandas_df  # noqa: F401
        from sklearn.utils.validation import (
            _is_pandas_df_or_series as is_pandas_df_or_series,
        )  # noqa: F401
        from sklearn.utils.validation import _is_polars_df as is_polars_df  # noqa: F401

    if sklearn_version < parse_version("1.5"):

        def is_polars_df_or_series(X):
            """Return True if the X is a polars dataframe or series."""
            try:
                pl = sys.modules["polars"]
            except KeyError:
                return False
            return isinstance(X, (pl.DataFrame, pl.Series))

    else:
        from sklearn.utils.validation import (
            _is_polars_df_or_series as is_polars_df_or_series,
        )  # noqa: F401

    if sklearn_version < parse_version("1.7"):

        def is_pyarrow_data(X):
            """Return True if the X is a pyarrow Table, RecordBatch, Array or
            ChunkedArray."""
            try:
                pa = sys.modules["pyarrow"]
            except KeyError:
                return False
            return isinstance(X, (pa.Table, pa.RecordBatch, pa.Array, pa.ChunkedArray))

    else:
        from sklearn.utils.validation import (
            _is_pyarrow_data as is_pyarrow_data,
        )  # noqa: F401

    def is_df_or_series(X):
        """Return True if the X is a dataframe or series.

        Parameters
        ----------
        X : {array-like, dataframe}
            The array-like or dataframe object to check.

        Returns
        -------
        bool
            True if the X is a dataframe or series, False otherwise.
        """
        return (
            is_pandas_df_or_series(X) or is_polars_df_or_series(X) or is_pyarrow_data(X)
        )

    from sklearn.metrics._classification import (
        _check_targets as _check_targets_without_weights,
    )

    def _check_targets(y_true, y_pred, sample_weight=None, xp=None, device=None):
        """Check that y_true and y_pred belong to the same classification task.

        This converts multiclass or binary types to a common shape, and raises a
        ValueError for a mix of multilabel and multiclass targets, a mix of
        multilabel formats, for the presence of continuous-valued or multioutput
        targets, or for targets of different lengths.

        Column vectors are squeezed to 1d, while multilabel formats are returned
        as CSR sparse label indicators.

        Parameters
        ----------
        y_true : array-like

        y_pred : array-like

        sample_weight : array-like, default=None

        xp : module, default=None
            Ignored: only used by scikit-learn >= 1.10, kept for a stable signature.

        device : device, default=None
            Ignored: only used by scikit-learn >= 1.10, kept for a stable signature.

        Returns
        -------
        type_true : one of {'multilabel-indicator', 'multiclass', 'binary'}
            The type of the true target data, as output by
            ``utils.multiclass.type_of_target``.

        unique_labels : array
            An ordered array of unique labels occurring either in `y_true`,
            `y_pred` or both.

        y_true : array or indicator matrix

        y_pred : array or indicator matrix

        sample_weight : array or None
        """
        from sklearn.utils.multiclass import unique_labels
        from sklearn.utils.validation import (
            _check_sample_weight,
            check_consistent_length,
        )

        y_type, y_true, y_pred = _check_targets_without_weights(y_true, y_pred)
        labels = unique_labels(y_true, y_pred)

        if sample_weight is not None:
            check_consistent_length(y_true, y_pred, sample_weight)
            sample_weight = _check_sample_weight(sample_weight, y_true)
        return y_type, labels, y_true, y_pred, sample_weight

else:
    from sklearn.utils._dataframe import (
        is_df_or_series,  # noqa: F401
        is_pandas_df_or_series,  # noqa: F401
        is_polars_df,  # noqa: F401
        is_polars_df_or_series,  # noqa: F401
        is_pyarrow_data,  # noqa: F401
    )

    if sklearn_version < parse_version("1.9"):
        from sklearn.metrics._classification import (
            _check_targets as _check_targets_without_labels,
        )

        def _check_targets(y_true, y_pred, sample_weight=None, xp=None, device=None):
            """Check that y_true and y_pred belong to the same classification task.

            In scikit-learn 1.9, `_check_targets` started returning an additional
            `unique_labels` value as its second element. We backport that behavior
            so that the function always returns 5 values
            `(y_type, unique_labels, y_true, y_pred, sample_weight)`.

            `xp` and `device` were added in scikit-learn 1.10 and are ignored here.
            """
            from sklearn.utils.multiclass import unique_labels

            y_type, y_true, y_pred, sample_weight = _check_targets_without_labels(
                y_true, y_pred, sample_weight=sample_weight
            )
            labels = unique_labels(y_true, y_pred)
            return y_type, labels, y_true, y_pred, sample_weight

    else:
        from sklearn.metrics._classification import (
            _check_targets as _sklearn_check_targets,
        )

        def _check_targets(y_true, y_pred, sample_weight=None, xp=None, device=None):
            """Check that y_true and y_pred belong to the same classification task.

            `xp` and `device` were added in scikit-learn 1.10. They are forwarded
            when supported and ignored otherwise, such that the signature is the same
            for all the supported scikit-learn versions.
            """
            kwargs = {"sample_weight": sample_weight}
            if sklearn_version >= parse_version("1.10"):
                kwargs.update(xp=xp, device=device)
            return _sklearn_check_targets(y_true, y_pred, **kwargs)

    try:
        # `is_pandas_df` is being removed from `sklearn.utils._dataframe` in favor of
        # `narwhals.dependencies.is_pandas_dataframe` (scikit-learn PR #34089). At the
        # time of writing this lands in a release *after* 1.9, so we rely on feature
        # detection rather than a version check: import it while it is still available
        # and fall back to a dependency-free backport once it is gone.
        from sklearn.utils._dataframe import is_pandas_df  # noqa: F401
    except ImportError:

        def is_pandas_df(X):
            """Return True if the X is a pandas dataframe."""
            try:
                pd = sys.modules["pandas"]
            except KeyError:
                return False
            return isinstance(X, pd.DataFrame)


########################################################################################
# Upgrading for scikit-learn 1.9
########################################################################################


def _convert_container(
    container,
    constructor_name,
    columns_name=None,
    dtype=None,
    minversion=None,
    categorical_feature_names=None,
    column_names=None,
):
    """Convert a container to a specific array-like, with backward compatibility.

    This is a thin wrapper around ``sklearn.utils._testing._convert_container`` that
    smooths out two breaking changes introduced in scikit-learn 1.9:

    - the ``"dataframe"`` value of ``constructor_name`` was renamed to ``"pandas"``;
    - the ``columns_name`` parameter was renamed to ``column_names``.

    Both the old and new spellings are accepted here regardless of the installed
    scikit-learn version. See the original scikit-learn documentation for the full
    list of supported parameters and ``constructor_name`` values.
    """
    from sklearn.utils._testing import _convert_container as _sklearn_convert_container

    # In scikit-learn 1.9, the "dataframe" constructor name was renamed to "pandas".
    # Older versions only recognize "dataframe" (and silently return `None` for an
    # unknown name), so we map to the spelling supported by the installed version.
    if constructor_name in ("dataframe", "pandas"):
        if sklearn_version < parse_version("1.9"):
            constructor_name = "dataframe"
        else:
            constructor_name = "pandas"

    # In scikit-learn 1.9, the `columns_name` parameter was renamed to `column_names`.
    if columns_name is not None and column_names is not None:
        raise TypeError("Provide either `columns_name` or `column_names`, not both.")
    names = column_names if column_names is not None else columns_name

    params = inspect.signature(_sklearn_convert_container).parameters
    kwargs = {}
    if "column_names" in params:
        kwargs["column_names"] = names
    elif "columns_name" in params:
        kwargs["columns_name"] = names
    for key, value in (
        ("dtype", dtype),
        ("minversion", minversion),
        ("categorical_feature_names", categorical_feature_names),
    ):
        if key in params:
            kwargs[key] = value

    return _sklearn_convert_container(container, constructor_name, **kwargs)


########################################################################################
# Upgrading for scikit-learn 1.10
########################################################################################


if sklearn_version >= parse_version("1.10"):
    from sklearn.utils._array_api import array_device  # noqa: F401
    from sklearn.utils.fixes import _is_gil_enabled  # noqa: F401
    from sklearn.utils.metadata_routing import AutoRequestMixin  # noqa: F401

else:
    try:
        from sklearn.utils._array_api import device as _sklearn_device
    except ImportError:  # scikit-learn 1.2 has no array API helpers yet
        _sklearn_device = None

    def array_device(*array_list, remove_none=True, remove_types=(str, list, tuple)):
        """Return the hardware device the arrays reside on.

        `device` was renamed to `array_device` in scikit-learn 1.10, and it only
        accepted a single array before scikit-learn 1.5.
        """
        arrays = [
            array
            for array in array_list
            if not isinstance(array, remove_types)
            and (array is not None or not remove_none)
        ]
        if not arrays:
            return None
        if _sklearn_device is None:
            return getattr(arrays[0], "device", None)
        devices = [_sklearn_device(array) for array in arrays]
        if any(other != devices[0] for other in devices[1:]):
            raise ValueError(f"Input arrays use different devices: {devices}")
        return devices[0]

    def _is_gil_enabled():
        """Return whether the GIL is enabled.

        `_is_gil_enabled` was added to `sklearn.utils.fixes` in scikit-learn 1.10.
        """
        return getattr(sys, "_is_gil_enabled", lambda: True)()

    class AutoRequestMixin:
        """Mix in to auto-request metadata, a no-op before scikit-learn 1.10.

        `AutoRequestMixin` was added in scikit-learn 1.10. Inheriting from this
        no-op version keeps a single class definition across versions; there is
        nothing to auto-request on older versions.
        """


########################################################################################
# Lazy test-only helpers (local deviation from upstream sklearn-compat)
########################################################################################
# `check_estimator`, `parametrize_with_checks` and `_construct_instances` are only
# used by the test suite. Importing them eagerly pulls in
# sklearn.utils.estimator_checks / sklearn.utils._test_common.instance_generator,
# which transitively import a large number of estimators on every `import tabpfn`
# (hundreds of modules, ~0.1s). Expose them lazily so the public import surface is
# unchanged while keeping `import tabpfn` lean.
#
# Note: for scikit-learn < 1.6 `_construct_instances` is defined above as a real
# module-level function, so this __getattr__ is only consulted for it on >= 1.6.


def __getattr__(name):
    if name in ("check_estimator", "parametrize_with_checks"):
        from sklearn.utils import estimator_checks  # noqa: PLC0415

        return getattr(estimator_checks, name)
    if name == "_construct_instances":
        from sklearn.utils._test_common.instance_generator import (  # noqa: PLC0415
            _construct_instances,
        )

        return _construct_instances
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
