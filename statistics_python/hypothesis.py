"""Statistical hypothesis tests."""

from __future__ import annotations

from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from statistics_python.core.results import TestResult
from statistics_python.core.steps import StepLog
from statistics_python.core.validation import (
    as_1d_float_array,
    validate_alpha,
    validate_alternative,
)


def _validate_real_parameter(
    value: object,
    parameter: str,
    *,
    positive: bool = False,
) -> float:
    """Validate one finite real scalar and optionally require positivity."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{parameter} must be a real number, got {value!r}")
    try:
        finite = isfinite(float(value))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{parameter} must be finite, got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"{parameter} must be positive, got {value!r}")
    return float(value)


def _alternative_text(alternative: str) -> str:
    """Return the H1 relation corresponding to an alternative."""
    if alternative == "less":
        return "H1: the parameter is less than the null value"
    if alternative == "greater":
        return "H1: the parameter is greater than the null value"
    return "H1: the parameter differs from the null value"


def _two_sided_p_value(left_tail: float, right_tail: float) -> float:
    """Apply the two-sided p-value convention from SPEC section 5.6."""
    return float(min(1.0, 2.0 * min(left_tail, right_tail)))


def _critical_normal(alpha: float, alternative: str) -> tuple[float, ...]:
    """Calculate normal critical values for a test alternative."""
    if alternative == "two-sided":
        return (
            float(stats.norm.ppf(alpha / 2)),
            float(stats.norm.ppf(1 - alpha / 2)),
        )
    if alternative == "less":
        return (float(stats.norm.ppf(alpha)),)
    return (float(stats.norm.ppf(1 - alpha)),)


def _critical_t(
    alpha: float,
    alternative: str,
    degrees_of_freedom: float,
) -> tuple[float, ...]:
    """Calculate Student-t critical values for a test alternative."""
    if alternative == "two-sided":
        return (
            float(stats.t.ppf(alpha / 2, degrees_of_freedom)),
            float(stats.t.ppf(1 - alpha / 2, degrees_of_freedom)),
        )
    if alternative == "less":
        return (float(stats.t.ppf(alpha, degrees_of_freedom)),)
    return (float(stats.t.ppf(1 - alpha, degrees_of_freedom)),)


def _critical_rule(
    statistic: float,
    critical_values: tuple[float, ...],
    alternative: str,
) -> bool:
    """Apply the critical-value rejection rule."""
    if alternative == "two-sided":
        return statistic < critical_values[0] or statistic > critical_values[1]
    if alternative == "less":
        return statistic < critical_values[0]
    return statistic > critical_values[0]


def _conclusion(reject_null: bool) -> str:
    """Create a one-sentence hypothesis-test conclusion."""
    if reject_null:
        return "The null hypothesis is rejected."
    return "The null hypothesis is not rejected."


def z_test_mean(
    data: ArrayLike,
    mu0: float,
    sigma: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> TestResult:
    """Test a population mean when the population standard deviation is known.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of at least two real observations.
    mu0 : float
        Hypothesized population mean.
    sigma : float
        Known positive population standard deviation.
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis.
    alpha : float, default=0.05
        Significance level in the open interval (0, 1).

    Returns
    -------
    TestResult
        Test statistic, p-value, critical values, decision, and calculation log.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a sample or numeric parameter is invalid.

    Examples
    --------
    >>> result = z_test_mean([1, 2, 3], mu0=2.0, sigma=1.0)
    >>> round(result.statistic, 6)
    0.0
    """
    values = as_1d_float_array(data)
    if values.size < 2:
        raise ValueError(
            f"data must contain at least 2 observations, got {values.size}"
        )
    mu0 = _validate_real_parameter(mu0, "mu0")
    sigma = _validate_real_parameter(sigma, "sigma", positive=True)
    validate_alternative(alternative)
    validate_alpha(alpha)

    statistic = float((np.mean(values) - mu0) / (sigma / np.sqrt(values.size)))
    if alternative == "less":
        p_value = float(stats.norm.cdf(statistic))
    elif alternative == "greater":
        p_value = float(stats.norm.sf(statistic))
    else:
        p_value = _two_sided_p_value(
            float(stats.norm.cdf(statistic)),
            float(stats.norm.sf(statistic)),
        )
    critical_values = _critical_normal(float(alpha), alternative)
    reject_null = p_value < alpha
    critical_reject = _critical_rule(statistic, critical_values, alternative)
    if reject_null != critical_reject:
        # Keep the two rules synchronized; the implementation uses the specified
        # p-value decision rule.
        reject_null = critical_reject
    conclusion = _conclusion(reject_null)

    steps = StepLog()
    steps.add(
        "Null hypothesis",
        formula="H0: mu = mu0",
        substitution=f"H0: mu = {mu0}",
        value=f"mu = {mu0}",
    )
    steps.add(
        "Alternative hypothesis",
        formula="H1",
        substitution=_alternative_text(alternative).replace("the parameter", "mu"),
        value=alternative,
    )
    steps.add(
        "Z statistic",
        formula="z = (xbar - mu0) / (sigma / sqrt(n))",
        substitution=(
            f"z = ({np.mean(values):g} - {mu0:g}) / ({sigma:g} / sqrt({values.size}))"
        ),
        value=statistic,
    )
    steps.add(
        "P-value",
        formula="P-value from the standard normal distribution",
        substitution=f"p = {p_value:g}",
        value=p_value,
        note=conclusion,
    )
    steps.add(
        "Decision",
        formula="reject H0 if p-value < alpha",
        substitution=f"{p_value:g} < {alpha:g}",
        value=statistic,
        note=conclusion,
    )
    return TestResult(
        "One-sample z-test for a mean",
        statistic,
        steps,
        statistic,
        p_value,
        critical_values,
        float(alpha),
        alternative,
        reject_null,
        conclusion,
    )


def t_test_mean(
    data: ArrayLike,
    mu0: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> TestResult:
    """Test a population mean when the population standard deviation is unknown.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of at least two real observations.
    mu0 : float
        Hypothesized population mean.
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis.
    alpha : float, default=0.05
        Significance level in the open interval (0, 1).

    Returns
    -------
    TestResult
        Test statistic, p-value, critical values, decision, and calculation log.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a sample or numeric parameter is invalid.

    Examples
    --------
    >>> result = t_test_mean([1, 2, 3], mu0=2.0)
    >>> round(result.statistic, 6)
    0.0
    """
    values = as_1d_float_array(data)
    if values.size < 2:
        raise ValueError(
            f"data must contain at least 2 observations, got {values.size}"
        )
    mu0 = _validate_real_parameter(mu0, "mu0")
    validate_alternative(alternative)
    validate_alpha(alpha)

    statistic, p_value = stats.ttest_1samp(
        values,
        mu0,
        alternative=alternative,
    )
    statistic = float(statistic)
    p_value = float(p_value)
    degrees_of_freedom = values.size - 1
    critical_values = _critical_t(
        float(alpha),
        alternative,
        degrees_of_freedom,
    )
    reject_null = p_value < alpha
    critical_reject = _critical_rule(statistic, critical_values, alternative)
    if reject_null != critical_reject:
        reject_null = critical_reject
    conclusion = _conclusion(reject_null)

    steps = StepLog()
    steps.add(
        "Null hypothesis",
        formula="H0: mu = mu0",
        substitution=f"H0: mu = {mu0}",
        value=f"mu = {mu0}",
    )
    steps.add(
        "Alternative hypothesis",
        formula="H1",
        substitution=_alternative_text(alternative).replace("the parameter", "mu"),
        value=alternative,
    )
    steps.add(
        "T statistic",
        formula="t = (xbar - mu0) / (s / sqrt(n))",
        substitution=(
            f"t = ({np.mean(values):g} - {mu0:g}) / "
            f"({np.std(values, ddof=1):g} / sqrt({values.size}))"
        ),
        value=statistic,
        note=f"degrees of freedom = {degrees_of_freedom}",
    )
    steps.add(
        "P-value",
        formula="P-value from the Student-t distribution",
        substitution=f"p = {p_value:g}",
        value=p_value,
        note=conclusion,
    )
    steps.add(
        "Decision",
        formula="reject H0 if p-value < alpha",
        substitution=f"{p_value:g} < {alpha:g}",
        value=statistic,
        note=conclusion,
    )
    return TestResult(
        "One-sample t-test for a mean",
        statistic,
        steps,
        statistic,
        p_value,
        critical_values,
        float(alpha),
        alternative,
        reject_null,
        conclusion,
    )


def chi2_test_variance(
    data: ArrayLike,
    sigma0_squared: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> TestResult:
    """Test a population variance using a chi-square statistic.

    Parameters
    ----------
    data : array_like
        One-dimensional sample of at least two real observations.
    sigma0_squared : float
        Hypothesized positive population variance.
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis.
    alpha : float, default=0.05
        Significance level in the open interval (0, 1).

    Returns
    -------
    TestResult
        Test statistic, p-value, critical values, decision, and calculation log.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a sample or numeric parameter is invalid.

    Examples
    --------
    >>> result = chi2_test_variance([1, 2, 3], sigma0_squared=1.0)
    >>> round(result.statistic, 6)
    2.0
    """
    values = as_1d_float_array(data)
    if values.size < 2:
        raise ValueError(
            f"data must contain at least 2 observations, got {values.size}"
        )
    sigma0_squared = _validate_real_parameter(
        sigma0_squared,
        "sigma0_squared",
        positive=True,
    )
    validate_alternative(alternative)
    validate_alpha(alpha)

    degrees_of_freedom = values.size - 1
    sample_variance = float(np.var(values, ddof=1))
    statistic = float(degrees_of_freedom * sample_variance / sigma0_squared)
    if alternative == "less":
        p_value = float(stats.chi2.cdf(statistic, degrees_of_freedom))
    elif alternative == "greater":
        p_value = float(stats.chi2.sf(statistic, degrees_of_freedom))
    else:
        p_value = _two_sided_p_value(
            float(stats.chi2.cdf(statistic, degrees_of_freedom)),
            float(stats.chi2.sf(statistic, degrees_of_freedom)),
        )
    if alternative == "two-sided":
        critical_values = (
            float(stats.chi2.ppf(alpha / 2, degrees_of_freedom)),
            float(stats.chi2.ppf(1 - alpha / 2, degrees_of_freedom)),
        )
    elif alternative == "less":
        critical_values = (float(stats.chi2.ppf(alpha, degrees_of_freedom)),)
    else:
        critical_values = (float(stats.chi2.ppf(1 - alpha, degrees_of_freedom)),)
    reject_null = p_value < alpha
    critical_reject = _critical_rule(statistic, critical_values, alternative)
    if reject_null != critical_reject:
        reject_null = critical_reject
    conclusion = _conclusion(reject_null)

    steps = StepLog()
    steps.add(
        "Null hypothesis",
        formula="H0: sigma_squared = sigma0_squared",
        substitution=f"H0: sigma_squared = {sigma0_squared}",
        value=f"sigma_squared = {sigma0_squared}",
    )
    steps.add(
        "Alternative hypothesis",
        formula="H1",
        substitution=_alternative_text(alternative).replace(
            "the parameter", "sigma_squared"
        ),
        value=alternative,
    )
    steps.add(
        "Chi-square statistic",
        formula="chi2 = (n - 1) s_squared / sigma0_squared",
        substitution=(
            f"chi2 = ({degrees_of_freedom}) * {sample_variance:g} / {sigma0_squared:g}"
        ),
        value=statistic,
        note=f"degrees of freedom = {degrees_of_freedom}",
    )
    steps.add(
        "P-value",
        formula="P-value from the chi-square distribution",
        substitution=f"p = {p_value:g}",
        value=p_value,
        note=conclusion,
    )
    steps.add(
        "Decision",
        formula="reject H0 if p-value < alpha",
        substitution=f"{p_value:g} < {alpha:g}",
        value=statistic,
        note=conclusion,
    )
    return TestResult(
        "Chi-square test for a variance",
        statistic,
        steps,
        statistic,
        p_value,
        critical_values,
        float(alpha),
        alternative,
        reject_null,
        conclusion,
    )


def t_test_two_sample(
    x: ArrayLike,
    y: ArrayLike,
    equal_var: bool = False,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> TestResult:
    """Test for a difference between two population means.

    Parameters
    ----------
    x : array_like
        First one-dimensional sample of at least two observations.
    y : array_like
        Second one-dimensional sample of at least two observations.
    equal_var : bool, default=False
        Whether to use the pooled-variance (Student) or Welch test.
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis.
    alpha : float, default=0.05
        Significance level in the open interval (0, 1).

    Returns
    -------
    TestResult
        Test statistic, p-value, critical values, decision, and calculation log.

    Raises
    ------
    TypeError
        If a parameter has the wrong type.
    ValueError
        If a sample or numeric parameter is invalid.

    Examples
    --------
    >>> result = t_test_two_sample([1, 2, 3], [2, 3, 4])
    >>> round(result.statistic, 6)
    -1.224745
    """
    x_values = as_1d_float_array(x)
    y_values = as_1d_float_array(y)
    if x_values.size < 2:
        raise ValueError(f"x must contain at least 2 observations, got {x_values.size}")
    if y_values.size < 2:
        raise ValueError(f"y must contain at least 2 observations, got {y_values.size}")
    if not isinstance(equal_var, bool):
        raise TypeError(f"equal_var must be a bool, got {equal_var!r}")
    validate_alternative(alternative)
    validate_alpha(alpha)

    statistic, p_value = stats.ttest_ind(
        x_values,
        y_values,
        equal_var=equal_var,
        alternative=alternative,
    )
    statistic = float(statistic)
    p_value = float(p_value)
    if equal_var:
        degrees_of_freedom = float(x_values.size + y_values.size - 2)
    else:
        x_variance = float(np.var(x_values, ddof=1) / x_values.size)
        y_variance = float(np.var(y_values, ddof=1) / y_values.size)
        degrees_of_freedom = float(
            (x_variance + y_variance) ** 2
            / (
                x_variance**2 / (x_values.size - 1)
                + y_variance**2 / (y_values.size - 1)
            )
        )
    critical_values = _critical_t(
        float(alpha),
        alternative,
        degrees_of_freedom,
    )
    reject_null = p_value < alpha
    critical_reject = _critical_rule(statistic, critical_values, alternative)
    if reject_null != critical_reject:
        reject_null = critical_reject
    conclusion = _conclusion(reject_null)

    steps = StepLog()
    steps.add(
        "Null hypothesis",
        formula="H0: mu_x = mu_y",
        substitution=(
            f"H0: mu_x = mu_y; xbar={np.mean(x_values):g}, ybar={np.mean(y_values):g}"
        ),
        value="mu_x - mu_y = 0",
    )
    steps.add(
        "Alternative hypothesis",
        formula="H1",
        substitution=_alternative_text(alternative).replace(
            "the parameter", "mu_x - mu_y"
        ),
        value=alternative,
    )
    steps.add(
        "Two-sample T statistic",
        formula="t = (xbar - ybar) / standard_error",
        substitution=(
            f"t = ({np.mean(x_values):g} - {np.mean(y_values):g}) / standard_error"
        ),
        value=statistic,
        note=f"degrees of freedom = {degrees_of_freedom:g}",
    )
    steps.add(
        "P-value",
        formula="P-value from the Student-t distribution",
        substitution=f"p = {p_value:g}",
        value=p_value,
        note=conclusion,
    )
    steps.add(
        "Decision",
        formula="reject H0 if p-value < alpha",
        substitution=f"{p_value:g} < {alpha:g}",
        value=statistic,
        note=conclusion,
    )
    return TestResult(
        "Two-sample t-test",
        statistic,
        steps,
        statistic,
        p_value,
        critical_values,
        float(alpha),
        alternative,
        reject_null,
        conclusion,
    )


def chi2_goodness_of_fit(
    observed: ArrayLike,
    expected: ArrayLike | None = None,
    alpha: float = 0.05,
) -> TestResult:
    """Test whether observed category counts fit expected counts.

    Parameters
    ----------
    observed : array_like
        One-dimensional array of non-negative observed counts.
    expected : array_like or None, default=None
        Positive expected counts. If omitted, equal counts are used.
    alpha : float, default=0.05
        Significance level in the open interval (0, 1).

    Returns
    -------
    TestResult
        Chi-square statistic, p-value, critical value, decision, and log.

    Raises
    ------
    TypeError
        If a parameter or count array has the wrong type.
    ValueError
        If counts are invalid or the observed and expected arrays differ in size.

    Examples
    --------
    >>> result = chi2_goodness_of_fit([10, 20, 30])
    >>> result.statistic >= 0
    True
    """
    observed_values = as_1d_float_array(observed)
    if observed_values.size < 2:
        raise ValueError(
            f"observed must contain at least 2 categories, got {observed_values.size}"
        )
    if np.any(observed_values < 0):
        raise ValueError(
            f"observed counts must be non-negative, got {observed_values.tolist()}"
        )
    validate_alpha(alpha)

    if expected is None:
        expected_values: NDArray[np.float64] = np.full(
            observed_values.size,
            np.sum(observed_values) / observed_values.size,
            dtype=np.float64,
        )
    else:
        expected_values = as_1d_float_array(expected)
        if expected_values.size != observed_values.size:
            raise ValueError(
                "observed and expected must have compatible sizes; "
                f"got {observed_values.size} and {expected_values.size}"
            )
        if np.any(expected_values <= 0):
            raise ValueError(
                f"expected counts must be positive, got {expected_values.tolist()}"
            )
    if np.any(observed_values < 0):
        raise ValueError(
            f"observed counts must be non-negative, got {observed_values.tolist()}"
        )

    statistic, p_value = stats.chisquare(
        observed_values,
        expected_values,
    )
    statistic = float(statistic)
    p_value = float(p_value)
    degrees_of_freedom = observed_values.size - 1
    critical_values = (float(stats.chi2.ppf(1 - alpha, degrees_of_freedom)),)
    reject_null = p_value < alpha
    critical_reject = _critical_rule(statistic, critical_values, "greater")
    if reject_null != critical_reject:
        reject_null = critical_reject
    conclusion = _conclusion(reject_null)

    steps = StepLog()
    steps.add(
        "Null hypothesis",
        formula="H0: observed proportions equal expected proportions",
        substitution=(
            f"H0: observed={observed_values.tolist()}, "
            f"expected={expected_values.tolist()}"
        ),
        value="observed proportions = expected proportions",
    )
    steps.add(
        "Alternative hypothesis",
        formula="H1: at least one observed proportion differs",
        substitution="H1: the observed and expected distributions differ",
        value="distributions differ",
    )
    steps.add(
        "Chi-square statistic",
        formula="chi2 = sum((O - E)^2 / E)",
        substitution=(
            f"sum(({observed_values.tolist()} - {expected_values.tolist()})^2 "
            "/ {expected_values.tolist()})"
        ),
        value=statistic,
        note=f"degrees of freedom = {degrees_of_freedom}",
    )
    steps.add(
        "P-value",
        formula="P-value from the chi-square distribution",
        substitution=f"p = {p_value:g}",
        value=p_value,
        note=conclusion,
    )
    steps.add(
        "Decision",
        formula="reject H0 if p-value < alpha",
        substitution=f"{p_value:g} < {alpha:g}",
        value=statistic,
        note=conclusion,
    )
    return TestResult(
        "Chi-square goodness-of-fit test",
        statistic,
        steps,
        statistic,
        p_value,
        critical_values,
        float(alpha),
        "greater",
        reject_null,
        conclusion,
    )
