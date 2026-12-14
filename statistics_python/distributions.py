"""Critical values and tail probabilities for statistical distributions."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from numbers import Real
from typing import Literal, TypeAlias

from scipy.stats import chi2, norm, t

from statistics_python.core.results import Result
from statistics_python.core.steps import StepLog
from statistics_python.core.validation import validate_alpha, validate_alternative

_DistributionName: TypeAlias = Literal["normal", "t", "chi2"]
_ProbabilityFunction: TypeAlias = Callable[[float], float]
_DistributionFunctions: TypeAlias = tuple[
    _ProbabilityFunction, _ProbabilityFunction, _ProbabilityFunction
]

__all__ = ["critical_value", "tail_probability"]


def critical_value(
    distribution: str,
    alpha: float,
    alternative: str = "two-sided",
    df: float | None = None,
) -> Result:
    """Calculate critical value(s) for a supported statistical distribution.

    For a two-sided alternative, the result value is a tuple containing the
    lower and upper critical values. For a one-sided alternative, it is the
    single critical value.

    Parameters
    ----------
    distribution : str
        Distribution name: ``"normal"``, ``"t"``, or ``"chi2"``.
    alpha : float
        Significance level in the open interval (0, 1).
    alternative : str, default="two-sided"
        Tail direction: ``"two-sided"``, ``"less"``, or ``"greater"``.
    df : float or None, default=None
        Degrees of freedom, required for ``"t"`` and ``"chi2"``. It must be
        positive and finite when provided.

    Returns
    -------
    Result
        Critical value or values with a one-step calculation log.

    Raises
    ------
    TypeError
        If an input has an unsupported type.
    ValueError
        If the distribution, significance level, alternative, or degrees of
        freedom is invalid or required degrees of freedom are missing.

    Examples
    --------
    >>> result = critical_value("normal", 0.05)
    >>> isinstance(result.value, tuple) and len(result.value) == 2
    True
    >>> critical_value("t", 0.05, "greater", df=10).value > 0
    True
    """
    distribution_name = _validate_distribution(distribution)
    validate_alpha(alpha)
    validate_alternative(alternative)
    degrees = _validate_degrees_of_freedom(
        df, required=distribution_name in {"t", "chi2"}
    )
    quantile, _, _ = _distribution_functions(distribution_name, degrees)

    if alternative == "two-sided":
        tail_alpha = alpha / 2.0
        value: float | tuple[float, ...] = (
            float(quantile(tail_alpha)),
            float(quantile(1.0 - tail_alpha)),
        )
        formula = "Lower and upper critical values: F⁻¹(α / 2), F⁻¹(1 - α / 2)"
        substitution = (
            f"F⁻¹({tail_alpha}), F⁻¹({1.0 - tail_alpha}) "
            f"for the {distribution_name} distribution"
        )
    else:
        probability = alpha if alternative == "less" else 1.0 - alpha
        value = float(quantile(probability))
        formula = "Critical value: F⁻¹(α) for 'less' or F⁻¹(1 - α) for 'greater'"
        substitution = f"F⁻¹({probability}) for the {distribution_name} distribution"

    steps = StepLog()
    steps.add(
        "Critical value(s)",
        formula=formula,
        substitution=substitution,
        value=value,
    )
    return Result(
        name=f"{distribution_name} critical value",
        value=value,
        steps=steps,
    )


def tail_probability(
    distribution: str,
    x: float,
    alternative: str = "two-sided",
    df: float | None = None,
) -> Result:
    """Calculate a tail probability for a supported statistical distribution.

    A two-sided probability is twice the smaller tail probability, capped at
    one.

    Parameters
    ----------
    distribution : str
        Distribution name: ``"normal"``, ``"t"``, or ``"chi2"``.
    x : float
        Observed value at which to calculate the tail probability.
    alternative : str, default="two-sided"
        Tail direction: ``"two-sided"``, ``"less"``, or ``"greater"``.
    df : float or None, default=None
        Degrees of freedom, required for ``"t"`` and ``"chi2"``. It must be
        positive and finite when provided.

    Returns
    -------
    Result
        Tail probability with a one-step calculation log.

    Raises
    ------
    TypeError
        If an input has an unsupported type.
    ValueError
        If the distribution, observed value, alternative, or degrees of
        freedom is invalid or required degrees of freedom are missing.

    Examples
    --------
    >>> tail_probability("normal", 0.0).value
    1.0
    >>> tail_probability("t", 0.0, "greater", df=8).value
    0.5
    """
    distribution_name = _validate_distribution(distribution)
    observed_value = _validate_real_parameter(x, "x")
    validate_alternative(alternative)
    degrees = _validate_degrees_of_freedom(
        df, required=distribution_name in {"t", "chi2"}
    )
    _, cumulative_probability, survival_probability = _distribution_functions(
        distribution_name, degrees
    )

    if alternative == "less":
        probability = float(cumulative_probability(observed_value))
        formula = "P(X ≤ x) = F(x)"
    elif alternative == "greater":
        probability = float(survival_probability(observed_value))
        formula = "P(X ≥ x) = 1 - F(x)"
    else:
        lower_tail = float(cumulative_probability(observed_value))
        upper_tail = float(survival_probability(observed_value))
        probability = min(1.0, 2.0 * min(lower_tail, upper_tail))
        formula = "Two-sided p-value = min(1, 2 · min(F(x), 1 - F(x)))"

    steps = StepLog()
    steps.add(
        "Tail probability",
        formula=formula,
        substitution=f"x = {observed_value} for the {distribution_name} distribution",
        value=probability,
    )
    return Result(
        name=f"{distribution_name} tail probability",
        value=probability,
        steps=steps,
    )


def _validate_distribution(distribution: object) -> _DistributionName:
    """Validate and return a supported distribution name."""
    if not isinstance(distribution, str):
        raise TypeError(f"distribution must be a string, got {distribution!r}")
    if distribution == "normal":
        return "normal"
    if distribution == "t":
        return "t"
    if distribution == "chi2":
        return "chi2"
    raise ValueError(
        f"distribution must be 'normal', 't', or 'chi2', got {distribution!r}"
    )


def _validate_degrees_of_freedom(
    df: object,
    *,
    required: bool,
) -> float | None:
    """Validate optional or required positive degrees of freedom."""
    if df is None:
        if required:
            raise ValueError(f"df is required for this distribution, got {df!r}")
        return None
    return _validate_real_parameter(df, "df", positive=True)


def _validate_real_parameter(
    value: object,
    parameter: str,
    *,
    positive: bool = False,
) -> float:
    """Validate a finite real-valued scalar and return it as a float."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{parameter} must be a real number, got {value!r}")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError(f"{parameter} must be finite, got {value!r}") from error
    if not isfinite(converted):
        raise ValueError(f"{parameter} must be finite, got {value!r}")
    if positive and converted <= 0.0:
        raise ValueError(f"{parameter} must be positive, got {value!r}")
    return converted


def _distribution_functions(
    distribution: _DistributionName,
    df: float | None,
) -> _DistributionFunctions:
    """Return quantile, cumulative, and survival functions for a distribution."""
    if distribution == "normal":
        return norm.ppf, norm.cdf, norm.sf
    if distribution == "t":
        assert df is not None
        return (
            lambda probability: t.ppf(probability, df),
            lambda value: t.cdf(value, df),
            lambda value: t.sf(value, df),
        )
    assert df is not None
    return (
        lambda probability: chi2.ppf(probability, df),
        lambda value: chi2.cdf(value, df),
        lambda value: chi2.sf(value, df),
    )
