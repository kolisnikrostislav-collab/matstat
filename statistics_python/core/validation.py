"""Reusable input validation helpers and the validated-function decorator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
from inspect import Signature, signature
from math import isfinite
from numbers import Integral, Real
from typing import ParamSpec, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

_P = ParamSpec("_P")
_R = TypeVar("_R")
_Validator = Callable[..., object]

__all__ = [
    "as_1d_float_array",
    "validate_alpha",
    "validate_alternative",
    "validate_confidence",
    "validate_counts",
    "validate_sample_size",
    "validated",
]


def as_1d_float_array(
    data: ArrayLike,
    *,
    parameter_name: str = "data",
) -> NDArray[np.float64]:
    """Convert one-dimensional numeric input to a finite float array.

    Lists, tuples, NumPy arrays, and pandas Series are accepted. Empty arrays,
    arrays with more than one dimension, and non-finite values are rejected.

    Parameters
    ----------
    data : array_like
        One-dimensional numeric observations.
    parameter_name : str, default="data"
        Parameter name used in any validation error.

    Returns
    -------
    numpy.ndarray
        One-dimensional array with ``float64`` dtype.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional array-like of real numbers, or if
        ``parameter_name`` is not a non-empty string.
    ValueError
        If ``data`` is empty, is not one-dimensional, or contains NaN or
        infinite values.

    Examples
    --------
    >>> as_1d_float_array([1, 2.5]).tolist()
    [1.0, 2.5]
    """
    if not isinstance(parameter_name, str):
        raise TypeError(f"parameter_name must be a string, got {parameter_name!r}")
    if not parameter_name.strip():
        raise ValueError(f"parameter_name must not be empty, got {parameter_name!r}")
    if isinstance(data, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"{parameter_name} must be a one-dimensional numeric array, got {data!r}"
        )

    try:
        raw = np.asarray(data)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(
            f"{parameter_name} must be a one-dimensional numeric array, got {data!r}"
        ) from error

    if raw.ndim == 0:
        raise TypeError(
            f"{parameter_name} must be a one-dimensional numeric array, got {data!r}"
        )
    if raw.ndim != 1:
        raise ValueError(f"{parameter_name} must be one-dimensional, got {data!r}")
    if raw.size == 0:
        raise ValueError(f"{parameter_name} must not be empty, got {data!r}")

    if raw.dtype.kind == "O":
        for item in raw:
            if not isinstance(item, Real) or isinstance(item, bool):
                raise TypeError(
                    f"{parameter_name} must contain real numbers, got {data!r}"
                )
    elif raw.dtype.kind not in "iuf":
        raise TypeError(f"{parameter_name} must contain real numbers, got {data!r}")

    try:
        values = np.asarray(raw, dtype=np.float64)
    except OverflowError as error:
        raise ValueError(
            f"{parameter_name} values must be representable as finite float64, "
            f"got {data!r}"
        ) from error
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{parameter_name} must contain real numbers, got {data!r}"
        ) from error
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{parameter_name} must contain only finite numbers, got {data!r}"
        )
    return values


def validate_alpha(alpha: float) -> None:
    """Validate a significance level in the open interval (0, 1).

    Parameters
    ----------
    alpha : float
        Significance level.

    Returns
    -------
    None
        This function raises an exception if the level is invalid.

    Raises
    ------
    TypeError
        If ``alpha`` is not a real number.
    ValueError
        If ``alpha`` is not finite or is outside (0, 1).

    Examples
    --------
    >>> validate_alpha(0.05)
    """
    _validate_probability_parameter(alpha, "alpha")


def validate_confidence(confidence: float) -> None:
    """Validate a confidence level in the open interval (0, 1).

    Parameters
    ----------
    confidence : float
        Confidence level.

    Returns
    -------
    None
        This function raises an exception if the level is invalid.

    Raises
    ------
    TypeError
        If ``confidence`` is not a real number.
    ValueError
        If ``confidence`` is not finite or is outside (0, 1).

    Examples
    --------
    >>> validate_confidence(0.95)
    """
    _validate_probability_parameter(confidence, "confidence")


def validate_alternative(alternative: str) -> None:
    """Validate a hypothesis-test alternative.

    Parameters
    ----------
    alternative : str
        Alternative hypothesis. Must be ``"two-sided"``, ``"less"``, or
        ``"greater"``.

    Returns
    -------
    None
        This function raises an exception if the alternative is invalid.

    Raises
    ------
    TypeError
        If ``alternative`` is not a string.
    ValueError
        If it is not one of the supported alternatives.

    Examples
    --------
    >>> validate_alternative("two-sided")
    """
    if not isinstance(alternative, str):
        raise TypeError(f"alternative must be a string, got {alternative!r}")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(
            "alternative must be 'two-sided', 'less', or 'greater', "
            f"got {alternative!r}"
        )


def validate_sample_size(
    n: int,
    *,
    minimum: int = 1,
    parameter_name: str = "n",
) -> None:
    """Validate an integer sample size against a minimum.

    Parameters
    ----------
    n : int
        Sample size.
    minimum : int, default=1
        Smallest accepted sample size.
    parameter_name : str, default="n"
        Name used in validation errors.

    Returns
    -------
    None
        This function raises an exception if the sample size is invalid.

    Raises
    ------
    TypeError
        If ``n`` or ``minimum`` is not an integer, or if
        ``parameter_name`` is not a string.
    ValueError
        If ``minimum`` is less than one or ``n`` is below ``minimum``.

    Examples
    --------
    >>> validate_sample_size(8, minimum=2)
    """
    if not isinstance(parameter_name, str):
        raise TypeError(f"parameter_name must be a string, got {parameter_name!r}")
    if not parameter_name.strip():
        raise ValueError(f"parameter_name must not be empty, got {parameter_name!r}")
    if not isinstance(minimum, Integral) or isinstance(minimum, bool):
        raise TypeError(f"minimum must be an integer, got {minimum!r}")
    if minimum < 1:
        raise ValueError(f"minimum must be at least 1, got {minimum!r}")
    if not isinstance(n, Integral) or isinstance(n, bool):
        raise TypeError(f"{parameter_name} must be an integer, got {n!r}")
    if n < minimum:
        raise ValueError(f"{parameter_name} must be at least {minimum}, got {n!r}")


def validate_counts(successes: int, n: int) -> None:
    """Validate success and trial counts for a sample proportion.

    Parameters
    ----------
    successes : int
        Number of successes.
    n : int
        Number of trials.

    Returns
    -------
    None
        This function raises an exception if either count is invalid.

    Raises
    ------
    TypeError
        If either count is not an integer.
    ValueError
        If ``successes`` is negative, ``n`` is not positive, or successes
        exceeds ``n``.

    Examples
    --------
    >>> validate_counts(3, 10)
    """
    if not isinstance(successes, Integral) or isinstance(successes, bool):
        raise TypeError(f"successes must be an integer, got {successes!r}")
    if not isinstance(n, Integral) or isinstance(n, bool):
        raise TypeError(f"n must be an integer, got {n!r}")
    if successes < 0:
        raise ValueError(f"successes must be non-negative, got {successes!r}")
    if n < 1:
        raise ValueError(f"n must be positive, got {n!r}")
    if successes > n:
        raise ValueError(
            f"successes must not exceed n; got successes={successes!r}, n={n!r}"
        )


def validated(
    **checks: _Validator,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorate a function with validators keyed by parameter name.

    Each validator receives the current argument. A non-``None`` return value
    replaces that argument, allowing validators to normalize inputs as well as
    check them.

    Parameters
    ----------
    **checks : callable
        Validators indexed by the decorated function's parameter names.

    Returns
    -------
    callable
        A decorator that validates arguments before calling the function.

    Raises
    ------
    TypeError
        If a validator is not callable, or the decorated object is not callable.
    ValueError
        If a validator names a parameter absent from the decorated function.

    Examples
    --------
    >>> @validated(data=as_1d_float_array)
    ... def sample_size(data):
    ...     return data.size
    >>> sample_size([1, 2, 3])
    3
    """
    for parameter, validator in checks.items():
        if not callable(validator):
            raise TypeError(
                f"validator for parameter {parameter!r} must be callable, "
                f"got {validator!r}"
            )

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        if not callable(function):
            raise TypeError(f"function must be callable, got {function!r}")
        function_signature = signature(function)
        _validate_check_names(checks, function_signature)

        @wraps(function)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            bound = function_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for parameter, validator in checks.items():
                value = bound.arguments[parameter]
                if "parameter_name" in signature(validator).parameters:
                    validated_value = validator(value, parameter_name=parameter)
                else:
                    validated_value = validator(value)
                if validated_value is not None:
                    bound.arguments[parameter] = validated_value
            return function(*bound.args, **bound.kwargs)

        return cast(Callable[_P, _R], wrapper)

    return decorate


def _validate_probability_parameter(value: object, parameter: str) -> None:
    """Validate a finite probability-like scalar strictly between zero and one."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{parameter} must be a real number, got {value!r}")
    try:
        finite = isfinite(float(value))
    except OverflowError:
        finite = False
    if not finite or not 0.0 < value < 1.0:
        raise ValueError(f"{parameter} must be in (0, 1), got {value!r}")


def _validate_check_names(
    checks: Mapping[str, _Validator],
    function_signature: Signature,
) -> None:
    """Ensure every declared validator references a function parameter."""
    for parameter in checks:
        if parameter not in function_signature.parameters:
            raise ValueError(
                f"validator parameter {parameter!r} is not in function "
                f"signature {function_signature!s}"
            )
