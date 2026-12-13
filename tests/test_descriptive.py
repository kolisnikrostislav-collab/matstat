"""Tests for descriptive statistics."""

import numpy as np
import pytest

from statistics_python.descriptive import (
    describe,
    iqr,
    mean,
    median,
    mode,
    quartiles,
    std,
    variance,
)

DESCRIPTIVE_FUNCTIONS = (
    mean,
    median,
    mode,
    variance,
    std,
    quartiles,
    iqr,
    describe,
)

SAMPLES = (
    [1, 2, 3, 4, 5],
    [-2.5, 0, 1.5, 7, 9, 9],
)


def assert_result_has_consistent_log(result):
    """Check that a result has steps and ends with its reported value."""
    steps = tuple(result.steps)
    assert steps
    assert steps[-1].value == result.value


@pytest.mark.parametrize("data", SAMPLES)
def test_mean_matches_numpy(data):
    result = mean(data)

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, np.mean(data), rtol=1e-10)


@pytest.mark.parametrize("data", SAMPLES)
def test_median_matches_numpy(data):
    result = median(data)

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, np.median(data), rtol=1e-10)


@pytest.mark.parametrize(
    "data",
    [
        [4, 1, 1, 4, 2, 2, 9],
        [8, 8, 2, 8, 2],
    ],
)
def test_mode_returns_all_maximally_frequent_values_sorted(data):
    result = mode(data)
    values, counts = np.unique(data, return_counts=True)
    expected = tuple(values[counts == counts.max()])

    assert_result_has_consistent_log(result)
    assert result.value == expected


@pytest.mark.parametrize("data", SAMPLES)
def test_variance_matches_numpy_sample_variance(data):
    result = variance(data)

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, np.var(data, ddof=1), rtol=1e-10)


@pytest.mark.parametrize("data", SAMPLES)
def test_standard_deviation_matches_numpy_sample_standard_deviation(data):
    result = std(data)

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, np.std(data, ddof=1), rtol=1e-10)


@pytest.mark.parametrize("data", SAMPLES)
def test_quartiles_match_numpy_linear_quantiles(data):
    result = quartiles(data)
    expected = np.quantile(data, [0.25, 0.5, 0.75], method="linear")
    logged_text = " ".join(
        text
        for step in result.steps
        for text in (step.title, step.formula, step.substitution, step.note)
        if text is not None
    ).lower()

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, expected, rtol=1e-10)
    assert "linear" in logged_text


@pytest.mark.parametrize("data", SAMPLES)
def test_iqr_matches_numpy_linear_quantiles(data):
    result = iqr(data)
    quantiles = np.quantile(data, [0.25, 0.75], method="linear")

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, np.diff(quantiles)[0], rtol=1e-10)


@pytest.mark.parametrize("data", SAMPLES)
def test_describe_combines_statistics_in_one_consistent_log(data):
    result = describe(data)
    logged_values = [step.value for step in result.steps]

    assert_result_has_consistent_log(result)
    for function in (mean, median, mode, variance, std, quartiles, iqr):
        component_value = function(data).value
        assert any(value == component_value for value in logged_values)


@pytest.mark.parametrize("function", DESCRIPTIVE_FUNCTIONS)
@pytest.mark.parametrize(
    ("data", "exception"),
    [
        ([], ValueError),
        ("1, 2, 3", TypeError),
        ([1, "2", 3], TypeError),
        ([1, np.inf], ValueError),
        ([1, -np.inf], ValueError),
        ([1, np.nan], ValueError),
    ],
)
def test_functions_reject_invalid_samples(function, data, exception):
    with pytest.raises(exception):
        function(data)


@pytest.mark.parametrize("function", [variance, std])
def test_sample_variance_and_standard_deviation_require_two_observations(function):
    with pytest.raises(ValueError):
        function([1])
