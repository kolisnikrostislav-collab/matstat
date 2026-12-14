"""Tests for visualization functions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from scipy.stats import chi2, norm, t

from statistics_python.core.results import (
    ConfidenceInterval,
    Result,
)
from statistics_python.core.results import TestResult as StatisticalTestResult
from statistics_python.core.steps import StepLog
from statistics_python.visualization import (
    plot_confidence_interval,
    plot_test_region,
)


def _step_log(value):
    log = StepLog()
    log.add("Final value", value=value)
    return log


def _test_result(
    alternative="two-sided",
    critical_values=(-1.96, 1.96),
    statistic=0.5,
):
    return StatisticalTestResult(
        "Mean test",
        statistic,
        _step_log(statistic),
        statistic,
        0.4,
        critical_values,
        0.05,
        alternative,
        False,
        "The null hypothesis is not rejected.",
    )


def test_plot_confidence_interval_returns_axes_with_labels_and_shading():
    interval = ConfidenceInterval(
        "Mean",
        2.0,
        _step_log(2.0),
        1.0,
        3.0,
        0.95,
    )

    axes = plot_confidence_interval(interval)

    assert isinstance(axes, Axes)
    assert axes.get_xlabel() == "Value"
    assert axes.get_ylabel() == "Confidence interval"
    assert axes.collections
    plt.close(axes.figure)


def test_plot_confidence_interval_uses_provided_axes():
    interval = ConfidenceInterval(
        "Mean",
        2.0,
        _step_log(2.0),
        1.0,
        3.0,
        0.95,
    )
    _, supplied_axes = plt.subplots()

    axes = plot_confidence_interval(interval, supplied_axes)

    assert axes is supplied_axes
    plt.close(axes.figure)


@pytest.mark.parametrize(
    ("distribution", "df", "alternative", "critical_values"),
    [
        (
            "normal",
            None,
            "two-sided",
            (norm.ppf(0.025), norm.ppf(0.975)),
        ),
        ("t", 10, "less", (t.ppf(0.05, 10),)),
        ("chi2", 10, "greater", (chi2.ppf(0.95, 10),)),
    ],
)
def test_plot_test_region_returns_axes_with_labels_and_shading(
    distribution, df, alternative, critical_values
):
    result = _test_result(alternative, critical_values)

    axes = plot_test_region(result, distribution, df)

    assert isinstance(axes, Axes)
    assert axes.get_xlabel() == "Test statistic"
    assert axes.get_ylabel() == "Probability density"
    assert axes.collections
    plt.close(axes.figure)


def test_plot_test_region_uses_provided_axes():
    _, supplied_axes = plt.subplots()

    axes = plot_test_region(_test_result(), "normal", ax=supplied_axes)

    assert axes is supplied_axes
    plt.close(axes.figure)


def test_plot_confidence_interval_rejects_wrong_result_type():
    with pytest.raises(TypeError, match="ci"):
        plot_confidence_interval(Result("Estimate", 2.0, _step_log(2.0)))


def test_plot_test_region_rejects_wrong_result_type():
    with pytest.raises(TypeError, match="result"):
        plot_test_region(Result("Estimate", 2.0, _step_log(2.0)), "normal")


def test_plot_functions_reject_wrong_axes_type():
    interval = ConfidenceInterval("Mean", 2.0, _step_log(2.0), 1.0, 3.0, 0.95)
    with pytest.raises(TypeError, match="ax"):
        plot_confidence_interval(interval, ax=object())
    with pytest.raises(TypeError, match="ax"):
        plot_test_region(_test_result(), "normal", ax=object())


@pytest.mark.parametrize("distribution", ["uniform", None])
def test_plot_test_region_rejects_unsupported_distribution(distribution):
    expected_error = TypeError if distribution is None else ValueError
    with pytest.raises(expected_error, match="distribution"):
        plot_test_region(_test_result(), distribution)


@pytest.mark.parametrize("distribution", ["t", "chi2"])
def test_plot_test_region_requires_degrees_of_freedom(distribution):
    with pytest.raises(ValueError, match="df"):
        plot_test_region(_test_result(), distribution)


def test_plot_test_region_rejects_invalid_degrees_of_freedom():
    with pytest.raises(ValueError, match="df"):
        plot_test_region(_test_result(), "t", df=0)


def test_plot_test_region_rejects_wrong_number_of_critical_values():
    result = _test_result(alternative="two-sided", critical_values=(-1.96,))

    with pytest.raises(ValueError, match="two critical values"):
        plot_test_region(result, "normal")
