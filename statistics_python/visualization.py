"""Plots for confidence intervals and hypothesis-test regions."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from numbers import Real
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy.stats import chi2, norm, t

from statistics_python.core.results import ConfidenceInterval, TestResult

_DensityFunction: TypeAlias = Callable[[np.ndarray], np.ndarray]
_QuantileFunction: TypeAlias = Callable[[float], float]
_PlotDistribution: TypeAlias = tuple[_DensityFunction, _QuantileFunction]

__all__ = ["plot_confidence_interval", "plot_test_region"]


def plot_confidence_interval(
    ci: ConfidenceInterval,
    ax: Axes | None = None,
) -> Axes:
    """Plot an estimate and its confidence interval.

    Parameters
    ----------
    ci : ConfidenceInterval
        Result containing the point estimate and interval bounds.
    ax : matplotlib.axes.Axes or None, default=None
        Axes on which to draw. A new axes is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the confidence interval plot.

    Raises
    ------
    TypeError
        If ``ci`` is not a ``ConfidenceInterval`` or ``ax`` is not an Axes.

    Examples
    --------
    >>> from statistics_python.core.results import ConfidenceInterval
    >>> from statistics_python.core.steps import StepLog
    >>> from matplotlib.figure import Figure
    >>> log = StepLog()
    >>> log.add("Estimate", value=2.0)
    >>> interval = ConfidenceInterval("Mean", 2.0, log, 1.0, 3.0, 0.95)
    >>> axes = plot_confidence_interval(interval, ax=Figure().subplots())
    >>> axes.get_xlabel()
    'Value'
    """
    if not isinstance(ci, ConfidenceInterval):
        raise TypeError(f"ci must be a ConfidenceInterval, got {ci!r}")
    axes = _get_axes(ax)

    estimate = _validate_scalar_estimate(ci.value)
    lower = float(ci.lower)
    upper = float(ci.upper)
    axes.hlines(0.0, lower, upper, color="C0", linewidth=3)
    axes.plot(
        estimate,
        0.0,
        marker="o",
        color="C1",
        label=f"Estimate ({estimate:g})",
    )
    axes.fill_betweenx(
        [0.0 - 0.08, 0.0 + 0.08],
        lower,
        upper,
        color="C0",
        alpha=0.2,
        label=f"{ci.confidence:.0%} confidence interval",
    )
    axes.set_xlabel("Value")
    axes.set_ylabel("Confidence interval")
    axes.set_yticks([])
    axes.set_title(ci.name)
    axes.legend()
    return axes


def plot_test_region(
    result: TestResult,
    distribution: str,
    df: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot a test statistic against its reference density and shade rejection.

    Parameters
    ----------
    result : TestResult
        Hypothesis-test result containing the statistic, alternative, and
        critical value(s).
    distribution : str
        Reference distribution: ``"normal"``, ``"t"``, or ``"chi2"``.
    df : float or None, default=None
        Positive finite degrees of freedom, required for ``"t"`` and
        ``"chi2"``.
    ax : matplotlib.axes.Axes or None, default=None
        Axes on which to draw. A new axes is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the reference density and shaded rejection region.

    Raises
    ------
    TypeError
        If ``result`` is not a ``TestResult`` or an input has an unsupported
        type.
    ValueError
        If ``distribution`` or ``df`` is invalid, required degrees of freedom
        are missing, or the result has an incompatible number of critical
        values.

    Examples
    --------
    >>> from statistics_python.core.results import TestResult
    >>> from statistics_python.core.steps import StepLog
    >>> from matplotlib.figure import Figure
    >>> log = StepLog()
    >>> log.add("Test statistic", value=0.0)
    >>> result = TestResult(
    ...     "Mean test", 0.0, log, 0.0, 0.5, (-1.96, 1.96), 0.05,
    ...     "two-sided", False, "The null hypothesis is not rejected."
    ... )
    >>> axes = plot_test_region(result, "normal", ax=Figure().subplots())
    >>> axes.get_ylabel()
    'Probability density'
    """
    if not isinstance(result, TestResult):
        raise TypeError(f"result must be a TestResult, got {result!r}")
    distribution_name = _validate_distribution_name(distribution)
    degrees = _validate_degrees_of_freedom(
        df, required=distribution_name in {"t", "chi2"}
    )
    axes = _get_axes(ax)
    density, quantile = _get_distribution(distribution_name, degrees)
    lower, upper = _critical_bounds(result)

    plot_lower = float(quantile(0.001))
    plot_upper = float(quantile(0.999))
    if distribution_name == "chi2":
        plot_lower = 0.0
    plot_lower = min(plot_lower, lower, float(result.statistic))
    plot_upper = max(plot_upper, upper, float(result.statistic))
    if plot_lower == plot_upper:
        plot_lower -= 1.0
        plot_upper += 1.0

    x_values = np.linspace(plot_lower, plot_upper, 1000)
    density_values = density(x_values)
    axes.plot(x_values, density_values, color="C0", label=distribution_name)
    axes.axvline(
        result.statistic,
        color="C1",
        linestyle="--",
        label=f"Test statistic ({result.statistic:g})",
    )

    alternative = result.alternative
    if alternative in {"less", "two-sided"}:
        left_mask = x_values <= lower
        if np.any(left_mask):
            axes.fill_between(
                x_values[left_mask],
                density_values[left_mask],
                color="C3",
                alpha=0.3,
                label="Rejection region",
            )
    if alternative in {"greater", "two-sided"}:
        right_mask = x_values >= upper
        if np.any(right_mask):
            axes.fill_between(
                x_values[right_mask],
                density_values[right_mask],
                color="C3",
                alpha=0.3,
                label="Rejection region",
            )

    axes.set_xlabel("Test statistic")
    axes.set_ylabel("Probability density")
    axes.set_title(result.name)
    axes.legend()
    return axes


def _get_axes(ax: Axes | None) -> Axes:
    """Return a supplied Matplotlib axes or create one."""
    if ax is None:
        _, axes = plt.subplots()
        return axes
    if not isinstance(ax, Axes):
        raise TypeError(f"ax must be a matplotlib.axes.Axes or None, got {ax!r}")
    return ax


def _validate_distribution_name(distribution: object) -> str:
    """Validate a supported reference distribution name."""
    if not isinstance(distribution, str):
        raise TypeError(f"distribution must be a string, got {distribution!r}")
    if distribution not in {"normal", "t", "chi2"}:
        raise ValueError(
            f"distribution must be 'normal', 't', or 'chi2', got {distribution!r}"
        )
    return distribution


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
    if not isinstance(df, Real) or isinstance(df, bool):
        raise TypeError(f"df must be a real number, got {df!r}")
    try:
        degrees = float(df)
    except OverflowError as error:
        raise ValueError(f"df must be finite, got {df!r}") from error
    if not isfinite(degrees) or degrees <= 0.0:
        raise ValueError(f"df must be positive and finite, got {df!r}")
    return degrees


def _get_distribution(
    distribution: str,
    df: float | None,
) -> _PlotDistribution:
    """Return the density and quantile functions for a supported distribution."""
    if distribution == "normal":
        return norm.pdf, norm.ppf
    if distribution == "t":
        assert df is not None
        return (
            lambda values: t.pdf(values, df),
            lambda probability: t.ppf(probability, df),
        )
    assert df is not None
    return (
        lambda values: chi2.pdf(values, df),
        lambda probability: chi2.ppf(probability, df),
    )


def _critical_bounds(result: TestResult) -> tuple[float, float]:
    """Return the boundaries for the result's rejection region."""
    critical_values = result.critical_values
    if result.alternative == "two-sided":
        if len(critical_values) != 2:
            raise ValueError(
                "two-sided result must contain two critical values, "
                f"got {critical_values!r}"
            )
        lower, upper = critical_values
        if lower > upper:
            raise ValueError(
                f"critical values must be ordered, got {critical_values!r}"
            )
        return float(lower), float(upper)
    if len(critical_values) != 1:
        raise ValueError(
            f"one-sided result must contain one critical value, got {critical_values!r}"
        )
    critical_value = float(critical_values[0])
    return critical_value, critical_value


def _validate_scalar_estimate(value: float | tuple[float, ...]) -> float:
    """Validate and return a scalar confidence-interval estimate."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(
            f"confidence interval value must be a real scalar, got {value!r}"
        )
    estimate = float(value)
    if not isfinite(estimate):
        raise ValueError(f"confidence interval value must be finite, got {value!r}")
    return estimate
