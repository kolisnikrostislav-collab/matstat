"""Tests for point estimates and confidence intervals."""

import numpy as np
import pytest
from scipy import stats

from statistics_python.estimation import (
    mean_ci,
    proportion_ci,
    proportion_estimate,
    variance_ci,
)

SAMPLE_DATA = np.array([2.5, 3.1, 4.7, 5.2, 8.6, 9.3])
CONFIDENCE_LEVELS = (0.90, 0.99)
PROPORTION_CASES = ((9, 25), (3, 10))


def assert_result_has_consistent_log(result):
    """Check that a result has ordered calculation steps and a matching final value."""
    steps = tuple(result.steps)
    assert len(steps) >= 2
    for step in steps:
        assert step.title.strip()
        assert step.formula and step.formula.strip()
        assert step.substitution and step.substitution.strip()
        assert step.value is not None
    assert steps[-1].value == result.value


def assert_interval_matches(result, value, lower, upper):
    """Check a confidence interval's estimate, bounds, and calculation log."""
    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(result.value, value, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(result.lower, lower, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(result.upper, upper, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize(("successes", "n"), PROPORTION_CASES + ((0, 5), (5, 5)))
def test_proportion_estimate_matches_numpy(successes, n):
    observations = np.concatenate((np.ones(successes), np.zeros(n - successes)))
    result = proportion_estimate(successes, n)

    assert_result_has_consistent_log(result)
    np.testing.assert_allclose(
        result.value, np.mean(observations), rtol=1e-10, atol=0.0
    )


@pytest.mark.parametrize("confidence", CONFIDENCE_LEVELS)
def test_mean_ci_with_unknown_sigma_matches_student_t(confidence):
    sample_mean = np.mean(SAMPLE_DATA)
    sample_std = np.std(SAMPLE_DATA, ddof=1)
    degrees_of_freedom = SAMPLE_DATA.size - 1
    critical_value = stats.t.ppf((1 + confidence) / 2, degrees_of_freedom)
    margin = critical_value * sample_std / np.sqrt(SAMPLE_DATA.size)
    result = mean_ci(SAMPLE_DATA, confidence=confidence)

    assert_interval_matches(
        result, sample_mean, sample_mean - margin, sample_mean + margin
    )
    assert result.confidence == confidence


@pytest.mark.parametrize("confidence", CONFIDENCE_LEVELS)
def test_mean_ci_with_known_sigma_matches_standard_normal(confidence):
    sigma = 2.4
    sample_mean = np.mean(SAMPLE_DATA)
    critical_value = stats.norm.ppf((1 + confidence) / 2)
    margin = critical_value * sigma / np.sqrt(SAMPLE_DATA.size)
    result = mean_ci(SAMPLE_DATA, confidence=confidence, sigma=sigma)

    assert_interval_matches(
        result, sample_mean, sample_mean - margin, sample_mean + margin
    )
    assert result.confidence == confidence


@pytest.mark.parametrize("confidence", CONFIDENCE_LEVELS)
def test_variance_ci_matches_chi_square_distribution(confidence):
    degrees_of_freedom = SAMPLE_DATA.size - 1
    sample_variance = np.var(SAMPLE_DATA, ddof=1)
    alpha = 1 - confidence
    lower = (
        degrees_of_freedom
        * sample_variance
        / stats.chi2.ppf(1 - alpha / 2, degrees_of_freedom)
    )
    upper = (
        degrees_of_freedom
        * sample_variance
        / stats.chi2.ppf(alpha / 2, degrees_of_freedom)
    )
    result = variance_ci(SAMPLE_DATA, confidence=confidence)

    assert_interval_matches(result, sample_variance, lower, upper)
    assert result.confidence == confidence


@pytest.mark.parametrize(("successes", "n"), PROPORTION_CASES)
@pytest.mark.parametrize("confidence", CONFIDENCE_LEVELS)
def test_proportion_ci_wilson_matches_scipy(successes, n, confidence):
    expected = stats.binomtest(successes, n).proportion_ci(
        confidence_level=confidence, method="wilson"
    )
    result = proportion_ci(successes, n, confidence=confidence, method="wilson")

    assert_interval_matches(result, successes / n, expected.low, expected.high)
    assert result.confidence == confidence


@pytest.mark.parametrize(("successes", "n"), PROPORTION_CASES)
@pytest.mark.parametrize("confidence", CONFIDENCE_LEVELS)
def test_proportion_ci_wald_matches_normal_approximation(successes, n, confidence):
    estimate = np.divide(successes, n)
    critical_value = stats.norm.ppf((1 + confidence) / 2)
    margin = critical_value * np.sqrt(estimate * (1 - estimate) / n)
    result = proportion_ci(successes, n, confidence=confidence, method="wald")

    assert_interval_matches(result, estimate, estimate - margin, estimate + margin)
    assert result.confidence == confidence


@pytest.mark.parametrize(
    "function",
    [mean_ci, variance_ci],
)
@pytest.mark.parametrize(
    ("data", "exception"),
    [
        ([], ValueError),
        ("1, 2, 3", TypeError),
        ([1, "2", 3], TypeError),
        ([1, np.inf], ValueError),
        ([1, np.nan], ValueError),
    ],
)
def test_interval_functions_reject_invalid_samples(function, data, exception):
    with pytest.raises(exception):
        function(data)


def test_variance_ci_requires_at_least_two_observations():
    with pytest.raises(ValueError):
        variance_ci([1])


@pytest.mark.parametrize(
    ("successes", "n", "exception"),
    [
        ("9", 25, TypeError),
        (9, 25.0, TypeError),
        (-1, 25, ValueError),
        (26, 25, ValueError),
        (1, 0, ValueError),
        (1, -1, ValueError),
    ],
)
@pytest.mark.parametrize("function", [proportion_estimate, proportion_ci])
def test_proportion_functions_reject_invalid_counts(function, successes, n, exception):
    with pytest.raises(exception):
        function(successes, n)


@pytest.mark.parametrize(
    "function",
    [mean_ci, variance_ci, proportion_ci],
)
@pytest.mark.parametrize(
    ("confidence", "exception"),
    [
        (0.0, ValueError),
        (1.0, ValueError),
        (-0.1, ValueError),
        (1.1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        ("0.95", TypeError),
    ],
)
def test_interval_functions_validate_confidence(function, confidence, exception):
    with pytest.raises(exception):
        if function is proportion_ci:
            function(9, 25, confidence=confidence)
        else:
            function(SAMPLE_DATA, confidence=confidence)


@pytest.mark.parametrize(
    ("sigma", "exception"),
    [
        ("2.4", TypeError),
        (-1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_mean_ci_validates_known_sigma(sigma, exception):
    with pytest.raises(exception):
        mean_ci(SAMPLE_DATA, sigma=sigma)


@pytest.mark.parametrize(
    ("method", "exception"),
    [
        ("invalid", ValueError),
        (None, TypeError),
    ],
)
def test_proportion_ci_validates_method(method, exception):
    with pytest.raises(exception):
        proportion_ci(9, 25, method=method)
