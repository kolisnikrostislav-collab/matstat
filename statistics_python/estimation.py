"""Point estimates and confidence intervals."""

from __future__ import annotations

from math import isfinite, sqrt
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from statistics_python.core import (
    ConfidenceInterval,
    Result,
    StepLog,
    as_1d_float_array,
    validate_confidence,
    validate_counts,
    validate_sample_size,
)


def proportion_estimate(successes: int, n: int) -> Result:
    """Calculate the sample proportion.

    Parameters
    ----------
    successes : int
        Number of successes in the sample.
    n : int
        Sample size.

    Returns
    -------
    Result
        The estimated sample proportion and its calculation log.

    Raises
    ------
    TypeError
        If ``successes`` or ``n`` is not an integer.
    ValueError
        If ``successes`` is negative, ``n`` is not positive, or ``successes``
        is greater than ``n``.

    Examples
    --------
    >>> proportion_estimate(3, 10).value
    0.3
    """
    validate_counts(successes, n)
    steps = StepLog()
    steps.add(
        "Number of successes",
        formula="x",
        substitution=str(successes),
        value=float(successes),
    )
    steps.add(
        "Sample size",
        formula="n",
        substitution=str(n),
        value=float(n),
    )
    estimate = successes / n
    steps.add(
        "Sample proportion",
        formula="p̂ = x / n",
        substitution=f"{successes} / {n}",
        value=estimate,
    )
    return Result("Sample proportion", estimate, steps)


def mean_ci(
    data: ArrayLike,
    confidence: float = 0.95,
    sigma: float | None = None,
) -> ConfidenceInterval:
    """Calculate a confidence interval for a population mean.

    A Student t critical value is used when ``sigma`` is unknown. A standard
    normal critical value is used when the population standard deviation is
    supplied.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.
    confidence : float, default=0.95
        Confidence level strictly between zero and one.
    sigma : float or None, default=None
        Known population standard deviation. If ``None``, the sample
        standard deviation is used.

    Returns
    -------
    ConfidenceInterval
        The sample mean as ``value`` and the lower and upper confidence bounds.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value or
        ``sigma`` is not a real number when supplied.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values;
        if ``confidence`` is outside (0, 1); if fewer than two observations
        are provided while ``sigma`` is unknown; or if ``sigma`` is negative
        or non-finite.

    Examples
    --------
    >>> mean_ci([1, 2, 3]).value
    2.0
    """
    values = as_1d_float_array(data)
    validate_confidence(confidence)
    if sigma is None:
        validate_sample_size(values.size, minimum=2, parameter_name="data")
    else:
        sigma = _validate_sigma(sigma)

    sample_size = values.size
    degrees_of_freedom = sample_size - 1
    steps = StepLog()
    steps.add(
        "Sample size",
        formula="n",
        substitution=str(sample_size),
        value=float(sample_size),
    )

    estimate = float(np.mean(values))
    steps.add(
        "Sample mean",
        formula="x̄ = (Σxᵢ) / n",
        substitution=f"mean({values.tolist()})",
        value=estimate,
    )

    alpha = 1.0 - confidence
    steps.add(
        "Significance level",
        formula="α = 1 − confidence",
        substitution=f"1 - {confidence}",
        value=float(alpha),
    )
    quantile_probability = 1.0 - alpha / 2.0
    steps.add(
        "Critical-value probability",
        formula="1 − α / 2",
        substitution=f"1 - {alpha} / 2",
        value=float(quantile_probability),
    )

    if sigma is None:
        sample_std = float(np.std(values, ddof=1))
        steps.add(
            "Sample standard deviation",
            formula="s = sqrt(Σ(xᵢ − x̄)² / (n − 1))",
            substitution=f"std({values.tolist()}, ddof=1)",
            value=sample_std,
        )
        standard_error = sample_std / sqrt(sample_size)
        steps.add(
            "Standard error",
            formula="SE = s / sqrt(n)",
            substitution=f"{sample_std} / sqrt({sample_size})",
            value=float(standard_error),
        )
        critical_value = float(stats.t.ppf(quantile_probability, degrees_of_freedom))
        distribution_name = "Student t"
        distribution_substitution = (
            f"t.ppf({quantile_probability}, {degrees_of_freedom})"
        )
    else:
        steps.add(
            "Known population standard deviation",
            formula="σ",
            substitution=str(sigma),
            value=float(sigma),
        )
        standard_error = sigma / sqrt(sample_size)
        steps.add(
            "Standard error",
            formula="SE = σ / sqrt(n)",
            substitution=f"{sigma} / sqrt({sample_size})",
            value=float(standard_error),
        )
        critical_value = float(stats.norm.ppf(quantile_probability))
        distribution_name = "Standard normal"
        distribution_substitution = f"norm.ppf({quantile_probability})"

    steps.add(
        f"{distribution_name} critical value",
        formula=f"critical value from {distribution_name}",
        substitution=distribution_substitution,
        value=critical_value,
    )

    margin = critical_value * standard_error
    steps.add(
        "Margin of error",
        formula="E = critical value × SE",
        substitution=f"{critical_value} * {standard_error}",
        value=float(margin),
    )
    lower = estimate - margin
    steps.add(
        "Lower confidence bound",
        formula="x̄ − E",
        substitution=f"{estimate} - {margin}",
        value=float(lower),
    )
    upper = estimate + margin
    steps.add(
        "Upper confidence bound",
        formula="x̄ + E",
        substitution=f"{estimate} + {margin}",
        value=float(upper),
    )
    steps.add(
        "Point estimate",
        formula="x̄",
        substitution=str(estimate),
        value=estimate,
    )

    return ConfidenceInterval(
        "Mean confidence interval",
        estimate,
        steps,
        float(lower),
        float(upper),
        confidence,
    )


def variance_ci(
    data: ArrayLike,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Calculate a chi-square confidence interval for a population variance.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.
    confidence : float, default=0.95
        Confidence level strictly between zero and one.

    Returns
    -------
    ConfidenceInterval
        The unbiased sample variance as ``value`` and the lower and upper
        confidence bounds.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value or
        ``confidence`` is not a real number.
    ValueError
        If ``data`` is empty, multidimensional, contains non-finite values,
        or has fewer than two observations, or if ``confidence`` is outside
        (0, 1).

    Examples
    --------
    >>> variance_ci([1, 2, 3]).value
    1.0
    """
    values = as_1d_float_array(data)
    validate_confidence(confidence)
    validate_sample_size(values.size, minimum=2, parameter_name="data")

    sample_size = values.size
    degrees_of_freedom = sample_size - 1
    estimate = float(np.var(values, ddof=1))
    alpha = 1.0 - confidence
    steps = StepLog()
    steps.add(
        "Sample size",
        formula="n",
        substitution=str(sample_size),
        value=float(sample_size),
    )
    steps.add(
        "Degrees of freedom",
        formula="ν = n − 1",
        substitution=f"{sample_size} - 1",
        value=float(degrees_of_freedom),
    )
    steps.add(
        "Sample variance",
        formula="s² = Σ(xᵢ − x̄)² / (n − 1)",
        substitution=f"var({values.tolist()}, ddof=1)",
        value=estimate,
    )
    steps.add(
        "Significance level",
        formula="α = 1 − confidence",
        substitution=f"1 - {confidence}",
        value=float(alpha),
    )

    lower_probability = alpha / 2.0
    lower_critical_value = float(
        stats.chi2.ppf(1.0 - lower_probability, degrees_of_freedom)
    )
    steps.add(
        "Upper chi-square quantile",
        formula="χ²(1 − α / 2, ν)",
        substitution=(f"chi2.ppf({1.0 - lower_probability}, {degrees_of_freedom})"),
        value=lower_critical_value,
    )
    upper_critical_value = float(stats.chi2.ppf(lower_probability, degrees_of_freedom))
    steps.add(
        "Lower chi-square quantile",
        formula="χ²(α / 2, ν)",
        substitution=(f"chi2.ppf({lower_probability}, {degrees_of_freedom})"),
        value=upper_critical_value,
    )

    numerator = degrees_of_freedom * estimate
    steps.add(
        "Scaled sample variance",
        formula="(n − 1)s²",
        substitution=f"{degrees_of_freedom} * {estimate}",
        value=float(numerator),
    )
    lower = numerator / lower_critical_value
    steps.add(
        "Lower confidence bound",
        formula="(n − 1)s² / χ²(1 − α / 2, ν)",
        substitution=f"{numerator} / {lower_critical_value}",
        value=float(lower),
    )
    upper = numerator / upper_critical_value
    steps.add(
        "Upper confidence bound",
        formula="(n − 1)s² / χ²(α / 2, ν)",
        substitution=f"{numerator} / {upper_critical_value}",
        value=float(upper),
    )
    steps.add(
        "Point estimate",
        formula="s²",
        substitution=str(estimate),
        value=estimate,
    )

    return ConfidenceInterval(
        "Variance confidence interval",
        estimate,
        steps,
        float(lower),
        float(upper),
        confidence,
    )


def proportion_ci(
    successes: int,
    n: int,
    confidence: float = 0.95,
    method: str = "wilson",
) -> ConfidenceInterval:
    """Calculate a confidence interval for a population proportion.

    Parameters
    ----------
    successes : int
        Number of successes in the sample.
    n : int
        Sample size.
    confidence : float, default=0.95
        Confidence level strictly between zero and one.
    method : {"wilson", "wald"}, default="wilson"
        Confidence interval method.

    Returns
    -------
    ConfidenceInterval
        The sample proportion as ``value`` and the lower and upper confidence
        bounds.

    Raises
    ------
    TypeError
        If ``successes`` or ``n`` is not an integer, ``confidence`` is not a
        real number, or ``method`` is not a string.
    ValueError
        If ``successes`` is negative, ``n`` is not positive, ``successes`` is
        greater than ``n``, ``confidence`` is outside (0, 1), or ``method`` is
        not ``"wilson"`` or ``"wald"``.

    Examples
    --------
    >>> proportion_ci(3, 10).value
    0.3
    >>> proportion_ci(3, 10, method="wald").value
    0.3
    """
    validate_counts(successes, n)
    validate_confidence(confidence)
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {method!r}")
    if method not in {"wilson", "wald"}:
        raise ValueError(f"method must be 'wilson' or 'wald', got {method!r}")

    estimate = successes / n
    alpha = 1.0 - confidence
    critical_value = float(stats.norm.ppf(1.0 - alpha / 2.0))
    steps = StepLog()
    steps.add(
        "Number of successes",
        formula="x",
        substitution=str(successes),
        value=float(successes),
    )
    steps.add(
        "Sample size",
        formula="n",
        substitution=str(n),
        value=float(n),
    )
    steps.add(
        "Sample proportion",
        formula="p̂ = x / n",
        substitution=f"{successes} / {n}",
        value=estimate,
    )
    steps.add(
        "Significance level",
        formula="α = 1 − confidence",
        substitution=f"1 - {confidence}",
        value=float(alpha),
    )
    steps.add(
        "Normal critical value",
        formula="z = Φ⁻¹(1 − α / 2)",
        substitution=f"norm.ppf({1.0 - alpha / 2.0})",
        value=critical_value,
    )

    if method == "wilson":
        z_squared = critical_value**2
        denominator = 1.0 + z_squared / n
        steps.add(
            "Wilson denominator",
            formula="1 + z² / n",
            substitution=f"1 + {z_squared} / {n}",
            value=float(denominator),
        )
        center = (estimate + z_squared / (2.0 * n)) / denominator
        steps.add(
            "Wilson center",
            formula="(p̂ + z² / (2n)) / (1 + z² / n)",
            substitution=(f"({estimate} + {z_squared} / (2 * {n})) / {denominator}"),
            value=float(center),
        )
        half_width = (
            critical_value
            / denominator
            * sqrt(estimate * (1.0 - estimate) / n + z_squared / (4.0 * n**2))
        )
        steps.add(
            "Wilson half-width",
            formula=("z / (1 + z² / n) * sqrt(p̂(1 − p̂) / n + z² / (4n²))"),
            substitution=(
                f"{critical_value} / {denominator} * "
                f"sqrt({estimate} * (1 - {estimate}) / {n} "
                f"+ {z_squared} / (4 * {n}²))"
            ),
            value=float(half_width),
        )
        lower = center - half_width
        steps.add(
            "Lower confidence bound",
            formula="Wilson center − Wilson half-width",
            substitution=f"{center} - {half_width}",
            value=float(lower),
        )
        upper = center + half_width
        steps.add(
            "Upper confidence bound",
            formula="Wilson center + Wilson half-width",
            substitution=f"{center} + {half_width}",
            value=float(upper),
        )
    else:
        standard_error = sqrt(estimate * (1.0 - estimate) / n)
        steps.add(
            "Wald standard error",
            formula="sqrt(p̂(1 − p̂) / n)",
            substitution=f"sqrt({estimate} * (1 - {estimate}) / {n})",
            value=float(standard_error),
        )
        margin = critical_value * standard_error
        steps.add(
            "Wald margin of error",
            formula="z * sqrt(p̂(1 − p̂) / n)",
            substitution=f"{critical_value} * {standard_error}",
            value=float(margin),
        )
        lower = estimate - margin
        steps.add(
            "Lower confidence bound",
            formula="p̂ − margin of error",
            substitution=f"{estimate} - {margin}",
            value=float(lower),
        )
        upper = estimate + margin
        steps.add(
            "Upper confidence bound",
            formula="p̂ + margin of error",
            substitution=f"{estimate} + {margin}",
            value=float(upper),
        )

    steps.add(
        "Point estimate",
        formula="p̂",
        substitution=str(estimate),
        value=estimate,
    )
    return ConfidenceInterval(
        f"Proportion confidence interval ({method})",
        estimate,
        steps,
        float(lower),
        float(upper),
        confidence,
    )


def _validate_sigma(sigma: float) -> float:
    """Validate a known population standard deviation."""
    if not isinstance(sigma, Real) or isinstance(sigma, bool):
        raise TypeError(f"sigma must be a real number, got {sigma!r}")
    try:
        finite = isfinite(float(sigma))
    except OverflowError:
        finite = False
    if not finite or sigma < 0:
        raise ValueError(f"sigma must be finite and non-negative, got {sigma!r}")
    return float(sigma)
