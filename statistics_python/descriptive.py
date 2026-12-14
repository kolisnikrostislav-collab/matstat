"""Descriptive statistics for one-dimensional samples."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from statistics_python.core import Result, StepLog, as_1d_float_array
from statistics_python.core.validation import validate_sample_size


def mean(data: ArrayLike) -> Result:
    """Calculate the arithmetic mean of a sample.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.

    Returns
    -------
    Result
        The sample mean and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values.

    Examples
    --------
    >>> mean([1, 2, 3]).value
    2.0
    """
    values = as_1d_float_array(data)
    steps = StepLog()
    _log_sample_size(values, steps)
    result = _calculate_mean(values, steps)
    return Result("Sample mean", result, steps)


def median(data: ArrayLike) -> Result:
    """Calculate the median of a sample.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.

    Returns
    -------
    Result
        The sample median and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values.

    Examples
    --------
    >>> median([1, 2, 3]).value
    2.0
    """
    values = as_1d_float_array(data)
    steps = StepLog()
    _log_sample_size(values, steps)
    result = _calculate_median(values, steps)
    return Result("Sample median", result, steps)


def mode(data: ArrayLike) -> Result:
    """Return all sample values with the highest frequency.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.

    Returns
    -------
    Result
        A sorted tuple of modal values and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values.

    Examples
    --------
    >>> mode([1, 2, 2, 3, 3]).value
    (2.0, 3.0)
    """
    values = as_1d_float_array(data)
    steps = StepLog()
    _log_sample_size(values, steps)
    result = _calculate_mode(values, steps)
    return Result("Sample mode", result, steps)


def variance(data: ArrayLike, ddof: int = 1) -> Result:
    """Calculate the sample variance of a sample.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.
    ddof : int, default=1
        Delta degrees of freedom used in the variance denominator.

    Returns
    -------
    Result
        The sample variance and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value or
        ``ddof`` is not an integer.
    ValueError
        If ``data`` is empty, multidimensional, contains non-finite values,
        has fewer than two observations, or ``ddof`` is outside
        ``[0, len(data))``.

    Examples
    --------
    >>> variance([1, 2, 3]).value
    1.0
    """
    values = as_1d_float_array(data)
    _validate_variance_sample(values)
    _validate_ddof(ddof, values.size)

    steps = StepLog()
    _log_sample_size(values, steps)
    result = _calculate_variance(values, ddof, steps)
    return Result("Sample variance", result, steps)


def std(data: ArrayLike, ddof: int = 1) -> Result:
    """Calculate the sample standard deviation of a sample.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.
    ddof : int, default=1
        Delta degrees of freedom used in the variance denominator.

    Returns
    -------
    Result
        The sample standard deviation and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value or
        ``ddof`` is not an integer.
    ValueError
        If ``data`` is empty, multidimensional, contains non-finite values,
        has fewer than two observations, or ``ddof`` is outside
        ``[0, len(data))``.

    Examples
    --------
    >>> std([1, 2, 3]).value
    1.0
    """
    values = as_1d_float_array(data)
    _validate_variance_sample(values)
    _validate_ddof(ddof, values.size)

    steps = StepLog()
    _log_sample_size(values, steps)
    sample_variance = _calculate_variance(values, ddof, steps)
    result = _calculate_standard_deviation(sample_variance, steps)
    return Result("Sample standard deviation", result, steps)


def quartiles(data: ArrayLike) -> Result:
    """Calculate the first, second, and third sample quartiles.

    Quartiles use linear interpolation, which is NumPy's default method.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.

    Returns
    -------
    Result
        A tuple containing Q1, Q2, and Q3, and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values.

    Examples
    --------
    >>> quartiles([1, 2, 3]).value
    (1.5, 2.0, 2.5)
    """
    values = as_1d_float_array(data)
    steps = StepLog()
    _log_sample_size(values, steps)
    result = _calculate_quartiles(values, steps)
    return Result("Sample quartiles", result, steps)


def iqr(data: ArrayLike) -> Result:
    """Calculate the interquartile range of a sample.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.

    Returns
    -------
    Result
        The difference between Q3 and Q1 and its calculation log.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values.

    Examples
    --------
    >>> iqr([1, 2, 3]).value
    1.0
    """
    values = as_1d_float_array(data)
    steps = StepLog()
    _log_sample_size(values, steps)
    sample_quartiles = _calculate_quartiles(values, steps)
    result = _calculate_iqr(sample_quartiles, steps)
    return Result("Interquartile range", result, steps)


def describe(data: ArrayLike) -> Result:
    """Calculate descriptive statistics and combine them in one step log.

    The result value is the interquartile range, the final statistic in the
    combined log.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of real numbers.

    Returns
    -------
    Result
        A combined calculation log ending with the interquartile range.

    Raises
    ------
    TypeError
        If ``data`` is not a one-dimensional numeric array-like value.
    ValueError
        If ``data`` is empty, multidimensional, or contains non-finite values.

    Examples
    --------
    >>> describe([1, 2, 3]).value
    1.0
    """
    values = as_1d_float_array(data)
    steps = StepLog()
    _log_sample_size(values, steps)

    _calculate_mean(values, steps)
    _calculate_median(values, steps)
    _calculate_mode(values, steps)
    sample_variance = _calculate_variance(values, 1, steps)
    _calculate_standard_deviation(sample_variance, steps)
    sample_quartiles = _calculate_quartiles(values, steps)
    result = _calculate_iqr(sample_quartiles, steps)

    return Result("Descriptive statistics", result, steps)


def _log_sample_size(data: NDArray[np.float64], steps: StepLog) -> None:
    """Record the sample size in a calculation log."""
    steps.add(
        "Sample size",
        formula="n",
        substitution=str(data.size),
        value=float(data.size),
    )


def _calculate_mean(data: NDArray[np.float64], steps: StepLog) -> float:
    """Calculate and record the arithmetic mean."""
    result = float(np.mean(data))
    steps.add(
        "Sample mean",
        formula="x̄ = (Σxᵢ) / n",
        substitution=f"sum({data.tolist()}) / {data.size}",
        value=result,
    )
    return result


def _calculate_median(data: NDArray[np.float64], steps: StepLog) -> float:
    """Calculate and record the median."""
    sorted_data = np.sort(data)
    sorted_values = tuple(float(value) for value in sorted_data)
    steps.add(
        "Sorted observations",
        formula="sort(x)",
        substitution=str(data.tolist()),
        value=sorted_values,
    )
    result = float(np.median(data))
    steps.add(
        "Sample median",
        formula="Median of the ordered observations",
        substitution=str(list(sorted_values)),
        value=result,
    )
    return result


def _calculate_mode(
    data: NDArray[np.float64],
    steps: StepLog,
) -> tuple[float, ...]:
    """Calculate and record every value with maximal frequency."""
    unique_values, counts = np.unique(data, return_counts=True)
    steps.add(
        "Observation frequencies",
        formula="Count each unique observation",
        substitution=(
            f"values={unique_values.tolist()}, frequencies={counts.tolist()}"
        ),
        value=tuple(float(count) for count in counts),
    )
    maximum_frequency = int(counts.max())
    steps.add(
        "Maximum frequency",
        formula="max(frequencies)",
        substitution=str(counts.tolist()),
        value=float(maximum_frequency),
    )
    result = tuple(float(value) for value in unique_values[counts == maximum_frequency])
    steps.add(
        "Sample mode",
        formula="Values whose frequency equals the maximum frequency",
        substitution=f"frequency={maximum_frequency}",
        value=result,
    )
    return result


def _calculate_variance(
    data: NDArray[np.float64],
    ddof: int,
    steps: StepLog,
) -> float:
    """Calculate and record the sample variance."""
    sample_mean = float(np.mean(data))
    steps.add(
        "Mean for variance",
        formula="x̄ = (Σxᵢ) / n",
        substitution=f"sum({data.tolist()}) / {data.size}",
        value=sample_mean,
    )
    squared_deviation_sum = float(np.sum((data - sample_mean) ** 2))
    steps.add(
        "Sum of squared deviations",
        formula="Σ(xᵢ − x̄)²",
        substitution=f"sum(({data.tolist()} - {sample_mean})²)",
        value=squared_deviation_sum,
    )
    result = float(np.var(data, ddof=ddof))
    steps.add(
        "Sample variance",
        formula="s² = Σ(xᵢ − x̄)² / (n − ddof)",
        substitution=(f"{squared_deviation_sum} / ({data.size} - {ddof})"),
        value=result,
    )
    return result


def _calculate_standard_deviation(
    variance_value: float,
    steps: StepLog,
) -> float:
    """Calculate and record the standard deviation from a variance."""
    result = float(np.sqrt(variance_value))
    steps.add(
        "Sample standard deviation",
        formula="s = √s²",
        substitution=f"sqrt({variance_value})",
        value=result,
    )
    return result


def _calculate_quartiles(
    data: NDArray[np.float64],
    steps: StepLog,
) -> tuple[float, ...]:
    """Calculate and record linearly interpolated quartiles."""
    result = tuple(float(value) for value in np.quantile(data, [0.25, 0.5, 0.75]))
    steps.add(
        "Sample quartiles",
        formula="Qp = quantile(x, p), p ∈ {0.25, 0.50, 0.75}",
        substitution=f"quantile({data.tolist()}, [0.25, 0.50, 0.75])",
        value=result,
        note="Linear interpolation (NumPy default).",
    )
    return result


def _calculate_iqr(
    sample_quartiles: tuple[float, ...],
    steps: StepLog,
) -> float:
    """Calculate and record the interquartile range."""
    result = float(sample_quartiles[2] - sample_quartiles[0])
    steps.add(
        "Interquartile range",
        formula="IQR = Q3 − Q1",
        substitution=f"{sample_quartiles[2]} - {sample_quartiles[0]}",
        value=result,
    )
    return result


def _validate_variance_sample(data: NDArray[np.float64]) -> None:
    """Require at least two observations for sample variance calculations."""
    validate_sample_size(data.size, minimum=2, parameter_name="data")


def _validate_ddof(ddof: int, sample_size: int) -> None:
    """Validate the delta degrees of freedom."""
    if not isinstance(ddof, Integral) or isinstance(ddof, bool):
        raise TypeError(f"ddof must be an integer, got {ddof!r}")
    if ddof < 0 or ddof >= sample_size:
        raise ValueError(f"ddof must be in [0, {sample_size}), got {ddof!r}")
