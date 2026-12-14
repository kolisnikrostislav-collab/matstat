"""Tests for critical values and tail probabilities."""

import numpy as np
import pytest
from scipy.stats import chi2, norm, t

from statistics_python.core.results import Result
from statistics_python.distributions import critical_value, tail_probability


@pytest.mark.parametrize(
    ("distribution", "df", "scipy_distribution"),
    [
        ("normal", None, norm),
        ("t", 8, t),
        ("chi2", 8, chi2),
    ],
)
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_critical_value_matches_scipy(
    distribution, df, scipy_distribution, alternative
):
    alpha = 0.05
    result = critical_value(distribution, alpha, alternative, df)

    if alternative == "two-sided":
        expected = (
            scipy_distribution.ppf(alpha / 2, df)
            if df
            else scipy_distribution.ppf(alpha / 2),
            scipy_distribution.ppf(1 - alpha / 2, df)
            if df
            else scipy_distribution.ppf(1 - alpha / 2),
        )
        np.testing.assert_allclose(result.value, expected, rtol=1e-10)
    else:
        probability = alpha if alternative == "less" else 1 - alpha
        expected = (
            scipy_distribution.ppf(probability, df)
            if df
            else scipy_distribution.ppf(probability)
        )
        assert result.value == pytest.approx(expected, rel=1e-10)

    assert isinstance(result, Result)
    assert tuple(result.steps)[-1].value == result.value


@pytest.mark.parametrize(
    ("distribution", "df", "scipy_distribution", "x"),
    [
        ("normal", None, norm, 1.25),
        ("t", 8, t, 1.25),
        ("chi2", 8, chi2, 5.5),
    ],
)
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_tail_probability_matches_scipy(
    distribution, df, scipy_distribution, x, alternative
):
    result = tail_probability(distribution, x, alternative, df)
    cumulative = scipy_distribution.cdf(x, df) if df else scipy_distribution.cdf(x)
    survival = scipy_distribution.sf(x, df) if df else scipy_distribution.sf(x)
    if alternative == "less":
        expected = cumulative
    elif alternative == "greater":
        expected = survival
    else:
        expected = min(1.0, 2 * min(cumulative, survival))

    assert result.value == pytest.approx(expected, rel=1e-10)
    assert tuple(result.steps)[-1].value == result.value


@pytest.mark.parametrize("function", [critical_value, tail_probability])
def test_distribution_functions_reject_unknown_distribution(function):
    with pytest.raises(ValueError, match="distribution"):
        function("uniform", 0.05)


@pytest.mark.parametrize("distribution", ["t", "chi2"])
@pytest.mark.parametrize("function", [critical_value, tail_probability])
def test_distribution_functions_require_degrees_of_freedom(function, distribution):
    with pytest.raises(ValueError, match="df"):
        function(distribution, 0.05)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")])
def test_critical_value_rejects_alpha_outside_open_interval(alpha):
    with pytest.raises(ValueError, match="alpha"):
        critical_value("normal", alpha)


@pytest.mark.parametrize("df", [0, -1, float("inf"), float("nan")])
def test_distribution_functions_reject_invalid_degrees_of_freedom(df):
    with pytest.raises(ValueError, match="df"):
        critical_value("t", 0.05, df=df)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_tail_probability_rejects_nonfinite_observation(value):
    with pytest.raises(ValueError, match="x"):
        tail_probability("normal", value)


def test_distribution_functions_reject_invalid_input_types():
    with pytest.raises(TypeError, match="distribution"):
        critical_value(None, 0.05)
    with pytest.raises(TypeError, match="alpha"):
        critical_value("normal", "0.05")
    with pytest.raises(TypeError, match="x"):
        tail_probability("normal", "1.0")


def test_distribution_functions_reject_invalid_alternative():
    with pytest.raises(ValueError, match="alternative"):
        critical_value("normal", 0.05, alternative="both")


def test_distribution_functions_reject_non_numeric_degrees_of_freedom():
    with pytest.raises(TypeError, match="df"):
        tail_probability("t", 1.0, df="8")
