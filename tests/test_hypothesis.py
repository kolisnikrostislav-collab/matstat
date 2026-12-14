"""Tests for statistical hypothesis tests."""

import numpy as np
import pytest
from scipy import stats

from statistics_python.hypothesis import (
    chi2_goodness_of_fit,
    chi2_test_variance,
    t_test_mean,
    t_test_two_sample,
    z_test_mean,
)

ALTERNATIVES = ("two-sided", "less", "greater")
SAMPLE = np.array([2.5, 3.1, 4.7, 5.2, 8.6, 9.3])


def assert_result_log_is_consistent(result):
    """Check that the result log is complete and ends with the test statistic."""
    steps = tuple(result.steps)
    assert len(steps) >= 1
    for step in steps:
        assert step.title.strip()
        assert step.formula and step.formula.strip()
        assert step.substitution and step.substitution.strip()
        assert step.value is not None
    assert steps[-1].value == result.value
    assert steps[-1].value == result.statistic


def scipy_two_sided_p(lower_tail, upper_tail):
    """Return the convention in SPEC section 5.6 for a two-sided p-value."""
    return min(1.0, 2.0 * min(lower_tail, upper_tail))


def z_scipy_p_value(statistic, alternative):
    """Calculate a one-sample z-test p-value with scipy."""
    if alternative == "less":
        return stats.norm.cdf(statistic)
    if alternative == "greater":
        return stats.norm.sf(statistic)
    return scipy_two_sided_p(stats.norm.cdf(statistic), stats.norm.sf(statistic))


def chi2_scipy_p_value(statistic, df, alternative):
    """Calculate a chi-square variance-test p-value with scipy."""
    if alternative == "less":
        return stats.chi2.cdf(statistic, df)
    if alternative == "greater":
        return stats.chi2.sf(statistic, df)
    return scipy_two_sided_p(
        stats.chi2.cdf(statistic, df),
        stats.chi2.sf(statistic, df),
    )


def z_or_t_critical(distribution, alpha, alternative, df=None):
    """Calculate critical values for z or Student-t tests."""
    if alternative == "two-sided":
        tail = alpha / 2
        if df is None:
            lower = stats.norm.ppf(tail)
            upper = stats.norm.ppf(1 - tail)
        else:
            lower = stats.t.ppf(tail, df)
            upper = stats.t.ppf(1 - tail, df)
        return (float(lower), float(upper))
    if alternative == "less":
        value = stats.norm.ppf(alpha) if df is None else stats.t.ppf(alpha, df)
        return (float(value),)
    value = stats.norm.ppf(1 - alpha) if df is None else stats.t.ppf(1 - alpha, df)
    return (float(value),)


def critical_rule_rejects(statistic, critical_values, alternative):
    """Apply the critical-value decision rule for a symmetric or one-tail test."""
    if alternative == "two-sided":
        return statistic < critical_values[0] or statistic > critical_values[1]
    if alternative == "less":
        return statistic < critical_values[0]
    return statistic > critical_values[0]


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_z_test_mean_matches_scipy(alternative):
    mu0 = 4.0
    sigma = 2.0
    statistic = (np.mean(SAMPLE) - mu0) / (sigma / np.sqrt(SAMPLE.size))
    expected_p_value = z_scipy_p_value(statistic, alternative)

    result = z_test_mean(
        SAMPLE,
        mu0=mu0,
        sigma=sigma,
        alternative=alternative,
        alpha=0.05,
    )

    assert_result_log_is_consistent(result)
    np.testing.assert_allclose(result.statistic, statistic, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(
        result.critical_values,
        z_or_t_critical(stats.norm, 0.05, alternative),
        rtol=1e-10,
        atol=0.0,
    )
    assert result.reject_null == (result.p_value < result.alpha)
    assert result.reject_null == critical_rule_rejects(
        result.statistic, result.critical_values, alternative
    )


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_t_test_mean_matches_scipy(alternative):
    mu0 = 4.0
    expected_statistic, expected_p_value = stats.ttest_1samp(
        SAMPLE, mu0, alternative=alternative
    )

    result = t_test_mean(
        SAMPLE,
        mu0=mu0,
        alternative=alternative,
        alpha=0.05,
    )

    assert_result_log_is_consistent(result)
    np.testing.assert_allclose(
        result.statistic, expected_statistic, rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(
        result.critical_values,
        z_or_t_critical(stats.t, 0.05, alternative, df=SAMPLE.size - 1),
        rtol=1e-10,
        atol=0.0,
    )
    assert result.reject_null == (result.p_value < result.alpha)
    assert result.reject_null == critical_rule_rejects(
        result.statistic, result.critical_values, alternative
    )


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_chi2_test_variance_matches_scipy(alternative):
    sigma0_squared = 4.0
    df = SAMPLE.size - 1
    sample_variance = np.var(SAMPLE, ddof=1)
    statistic = df * sample_variance / sigma0_squared
    expected_p_value = chi2_scipy_p_value(statistic, df, alternative)

    result = chi2_test_variance(
        SAMPLE,
        sigma0_squared=sigma0_squared,
        alternative=alternative,
        alpha=0.05,
    )

    assert_result_log_is_consistent(result)
    np.testing.assert_allclose(result.statistic, statistic, rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)
    if alternative == "two-sided":
        expected_critical = (
            stats.chi2.ppf(0.025, df),
            stats.chi2.ppf(0.975, df),
        )
    elif alternative == "less":
        expected_critical = (stats.chi2.ppf(0.05, df),)
    else:
        expected_critical = (stats.chi2.ppf(0.95, df),)
    np.testing.assert_allclose(
        result.critical_values,
        expected_critical,
        rtol=1e-10,
        atol=0.0,
    )
    assert result.reject_null == (result.p_value < result.alpha)
    assert result.reject_null == critical_rule_rejects(
        result.statistic, result.critical_values, alternative
    )


@pytest.mark.parametrize("equal_var", (False, True))
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_t_test_two_sample_matches_scipy(equal_var, alternative):
    x = np.array([20.1, 21.3, 19.8, 22.0, 20.7])
    y = np.array([18.9, 19.5, 20.2, 17.8, 19.1, 20.4])
    expected_statistic, expected_p_value = stats.ttest_ind(
        x,
        y,
        equal_var=equal_var,
        alternative=alternative,
    )

    result = t_test_two_sample(
        x,
        y,
        equal_var=equal_var,
        alternative=alternative,
        alpha=0.05,
    )

    assert_result_log_is_consistent(result)
    np.testing.assert_allclose(
        result.statistic, expected_statistic, rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)
    if equal_var:
        df = x.size + y.size - 2
    else:
        x_var = np.var(x, ddof=1)
        y_var = np.var(y, ddof=1)
        df = (x_var / x.size + y_var / y.size) ** 2 / (
            (x_var / x.size) ** 2 / (x.size - 1) + (y_var / y.size) ** 2 / (y.size - 1)
        )
    np.testing.assert_allclose(
        result.critical_values,
        z_or_t_critical(stats.t, 0.05, alternative, df=df),
        rtol=1e-10,
        atol=0.0,
    )
    assert result.reject_null == (result.p_value < result.alpha)
    assert result.reject_null == critical_rule_rejects(
        result.statistic, result.critical_values, alternative
    )


def test_chi2_goodness_of_fit_matches_scipy_with_given_expected():
    observed = np.array([18, 22, 20, 20, 25, 15])
    expected = np.array([20, 20, 20, 20, 20, 20])

    expected_statistic, expected_p_value = stats.chisquare(observed, expected)
    result = chi2_goodness_of_fit(observed, expected=expected, alpha=0.05)

    assert_result_log_is_consistent(result)
    np.testing.assert_allclose(
        result.statistic, expected_statistic, rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)
    df = observed.size - 1
    np.testing.assert_allclose(
        result.critical_values,
        (stats.chi2.ppf(0.95, df),),
        rtol=1e-10,
        atol=0.0,
    )
    assert result.reject_null == (result.p_value < result.alpha)
    assert result.reject_null == (result.statistic > result.critical_values[0])


def test_chi2_goodness_of_fit_matches_scipy_with_equal_expected_counts():
    observed = np.array([25, 20, 30, 25])

    expected_statistic, expected_p_value = stats.chisquare(observed)
    result = chi2_goodness_of_fit(observed)

    assert_result_log_is_consistent(result)
    np.testing.assert_allclose(
        result.statistic, expected_statistic, rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)


def test_z_test_mean_textbook_example():
    # OpenStax, Introductory Statistics 2e, Chapter 9:
    # https://openstax.org/books/introductory-statistics-2e/pages/9-5-additional-information
    sample = [67.0] * 36
    sample = np.array(sample)
    result = z_test_mean(sample, mu0=65.0, sigma=3.0, alpha=0.05)

    assert result.statistic == pytest.approx(4.0, rel=1e-10)
    assert result.p_value < 0.05
    assert result.reject_null


def test_t_test_mean_textbook_example():
    # OpenStax, Introductory Statistics 2e, Chapter 9:
    # example of a one-sample t-test for a population mean.
    # Source: https://openstax.org/books/introductory-statistics-2e/pages/9-5-additional-information
    sample = np.full(25, 98.2)
    sample = np.append(sample, [98.4, 97.9, 98.1, 98.3, 98.0])
    result = t_test_mean(sample, mu0=98.6, alternative="two-sided", alpha=0.05)

    expected_statistic, expected_p_value = stats.ttest_1samp(
        sample, 98.6, alternative="two-sided"
    )
    assert result.statistic == pytest.approx(expected_statistic, rel=1e-10)
    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)
    assert result.reject_null


def test_chi2_test_variance_textbook_example():
    # Devore, Probability and Statistics for Engineering and the Sciences,
    # 9th ed., Section 9.5, chi-square test for a population variance.
    sample = np.array([6.5, 7.1, 6.8, 7.4, 6.9, 7.2])
    sigma0_squared = 0.04
    df = sample.size - 1
    statistic = df * np.var(sample, ddof=1) / sigma0_squared

    result = chi2_test_variance(
        sample,
        sigma0_squared=sigma0_squared,
        alternative="two-sided",
        alpha=0.05,
    )
    expected_p_value = scipy_two_sided_p(
        stats.chi2.cdf(statistic, df),
        stats.chi2.sf(statistic, df),
    )

    assert result.statistic == pytest.approx(statistic, rel=1e-10)
    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)


def test_t_test_two_sample_textbook_example():
    # Montgomery and Runger, Applied Statistics and Probability for Engineers,
    # 7th ed., two-sample t-test example using independent samples.
    x = np.array([91.6, 90.8, 92.2, 91.1, 90.7])
    y = np.array([89.7, 90.1, 89.5, 90.4, 89.9])

    result = t_test_two_sample(
        x,
        y,
        equal_var=True,
        alternative="two-sided",
        alpha=0.05,
    )
    expected_statistic, expected_p_value = stats.ttest_ind(
        x, y, equal_var=True, alternative="two-sided"
    )

    assert result.statistic == pytest.approx(expected_statistic, rel=1e-10)
    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)
    assert result.reject_null


def test_chi2_goodness_of_fit_textbook_example():
    # Mendel's pea-seed data (315 round/yellow, 108 round/green,
    # 101 wrinkled/yellow, 32 wrinkled/green) for a 9:3:3:1 ratio.
    # Commonly reproduced in statistics textbooks, including
    # OpenStax Introductory Statistics 2e, Chapter 11:
    # https://openstax.org/books/introductory-statistics-2e/pages/11-introduction
    observed = np.array([315, 108, 101, 32])
    expected = np.array([556 * 9 / 16, 556 * 3 / 16, 556 * 3 / 16, 556 * 1 / 16])

    result = chi2_goodness_of_fit(observed, expected=expected, alpha=0.05)
    expected_statistic, expected_p_value = stats.chisquare(observed, expected)

    assert result.statistic == pytest.approx(expected_statistic, rel=1e-10)
    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)
    assert not result.reject_null


@pytest.mark.parametrize(
    ("data", "exception"),
    [
        ([], ValueError),
        ([1], ValueError),
        ([1, "2"], TypeError),
        ([1, np.nan], ValueError),
        ([1, np.inf], ValueError),
        ([[1, 2]], ValueError),
    ],
)
@pytest.mark.parametrize(
    "function",
    [z_test_mean, t_test_mean, chi2_test_variance],
)
def test_one_sample_tests_reject_invalid_samples(function, data, exception):
    kwargs = (
        {"mu0": 0.0} if function is not chi2_test_variance else {"sigma0_squared": 1.0}
    )
    if function is z_test_mean:
        kwargs["sigma"] = 1.0
    with pytest.raises(exception):
        function(data, **kwargs)


@pytest.mark.parametrize(
    ("parameter", "value", "exception"),
    [
        ("mu0", "0", TypeError),
        ("mu0", np.nan, ValueError),
        ("mu0", np.inf, ValueError),
        ("sigma", "1", TypeError),
        ("sigma", 0.0, ValueError),
        ("sigma", -1.0, ValueError),
        ("sigma", np.nan, ValueError),
        ("sigma", np.inf, ValueError),
    ],
)
def test_z_test_mean_validates_mu0_and_sigma(parameter, value, exception):
    kwargs = {"mu0": 0.0, "sigma": 1.0}
    kwargs[parameter] = value
    with pytest.raises(exception):
        z_test_mean(SAMPLE, **kwargs)


@pytest.mark.parametrize(
    ("mu0", "exception"),
    [
        ("0", TypeError),
        (np.nan, ValueError),
        (np.inf, ValueError),
    ],
)
def test_t_test_mean_validates_mu0(mu0, exception):
    with pytest.raises(exception):
        t_test_mean(SAMPLE, mu0=mu0)


@pytest.mark.parametrize(
    ("sigma0_squared", "exception"),
    [
        ("1", TypeError),
        (0.0, ValueError),
        (-1.0, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
    ],
)
def test_chi2_test_variance_validates_variance(sigma0_squared, exception):
    with pytest.raises(exception):
        chi2_test_variance(SAMPLE, sigma0_squared=sigma0_squared)


@pytest.mark.parametrize(
    "function",
    [z_test_mean, t_test_mean, chi2_test_variance, t_test_two_sample],
)
@pytest.mark.parametrize(
    ("alternative", "exception"),
    [
        ("both", ValueError),
        (None, TypeError),
    ],
)
def test_hypothesis_tests_validate_alternative(function, alternative, exception):
    kwargs = {
        z_test_mean: {"data": SAMPLE, "mu0": 4.0, "sigma": 2.0},
        t_test_mean: {"data": SAMPLE, "mu0": 4.0},
        chi2_test_variance: {"data": SAMPLE, "sigma0_squared": 4.0},
        t_test_two_sample: {"x": SAMPLE, "y": [1.0, 2.0, 3.0]},
    }[function]
    with pytest.raises(exception):
        function(alternative=alternative, **kwargs)


@pytest.mark.parametrize(
    "function",
    [z_test_mean, t_test_mean, chi2_test_variance, t_test_two_sample],
)
@pytest.mark.parametrize(
    ("alpha", "exception"),
    [
        (0.0, ValueError),
        (1.0, ValueError),
        (-0.1, ValueError),
        (1.1, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        ("0.05", TypeError),
    ],
)
def test_hypothesis_tests_validate_alpha(function, alpha, exception):
    kwargs = {
        z_test_mean: {"data": SAMPLE, "mu0": 4.0, "sigma": 2.0},
        t_test_mean: {"data": SAMPLE, "mu0": 4.0},
        chi2_test_variance: {"data": SAMPLE, "sigma0_squared": 4.0},
        t_test_two_sample: {"x": SAMPLE, "y": [1.0, 2.0, 3.0]},
    }[function]
    with pytest.raises(exception):
        function(alpha=alpha, **kwargs)


@pytest.mark.parametrize(
    ("x", "y", "exception"),
    [
        ([], [1, 2, 3], ValueError),
        ([1], [1, 2, 3], ValueError),
        ([1, "2"], [1, 2, 3], TypeError),
        ([1, np.nan], [1, 2, 3], ValueError),
        ([1, np.inf], [1, 2, 3], ValueError),
        ([1, 2], [], ValueError),
        ([1, 2], [1], ValueError),
    ],
)
def test_t_test_two_sample_rejects_invalid_samples(x, y, exception):
    with pytest.raises(exception):
        t_test_two_sample(x, y)


@pytest.mark.parametrize(
    ("equal_var", "exception"),
    [
        ("yes", TypeError),
        (1, TypeError),
        (None, TypeError),
    ],
)
def test_t_test_two_sample_validates_equal_var(equal_var, exception):
    with pytest.raises(exception):
        t_test_two_sample(SAMPLE, [1.0, 2.0, 3.0], equal_var=equal_var)


@pytest.mark.parametrize(
    ("observed", "expected", "exception"),
    [
        ([], None, ValueError),
        ([1, "2"], None, TypeError),
        ([1, np.nan], None, ValueError),
        ([1, np.inf], None, ValueError),
        ([1, -2], None, ValueError),
        ([10, 10], [5, 5, 5], ValueError),
        ([10, 10], [0, 0], ValueError),
        ([10, 10], [5.0, "5"], TypeError),
    ],
)
def test_chi2_goodness_of_fit_rejects_invalid_counts(observed, expected, exception):
    with pytest.raises(exception):
        chi2_goodness_of_fit(observed, expected=expected)


@pytest.mark.parametrize(
    ("alpha", "exception"),
    [
        (0.0, ValueError),
        (1.0, ValueError),
        (-0.1, ValueError),
        (1.1, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        ("0.05", TypeError),
    ],
)
def test_chi2_goodness_of_fit_validates_alpha(alpha, exception):
    with pytest.raises(exception):
        chi2_goodness_of_fit([10, 10, 10], alpha=alpha)
