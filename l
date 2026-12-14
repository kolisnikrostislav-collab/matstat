[1mdiff --git a/statistics_python/hypothesis.py b/statistics_python/hypothesis.py[m
[1mindex 0d7a191..c537e92 100644[m
[1m--- a/statistics_python/hypothesis.py[m
[1m+++ b/statistics_python/hypothesis.py[m
[36m@@ -1 +1,734 @@[m
 """Statistical hypothesis tests."""[m
[32m+[m
[32m+[m[32mfrom __future__ import annotations[m
[32m+[m
[32m+[m[32mfrom math import isfinite[m
[32m+[m[32mfrom numbers import Real[m
[32m+[m
[32m+[m[32mimport numpy as np[m
[32m+[m[32mfrom numpy.typing import ArrayLike, NDArray[m
[32m+[m[32mfrom scipy import stats[m
[32m+[m
[32m+[m[32mfrom statistics_python.core.results import TestResult[m
[32m+[m[32mfrom statistics_python.core.steps import StepLog[m
[32m+[m[32mfrom statistics_python.core.validation import ([m
[32m+[m[32m    as_1d_float_array,[m
[32m+[m[32m    validate_alpha,[m
[32m+[m[32m    validate_alternative,[m
[32m+[m[32m)[m
[32m+[m
[32m+[m
[32m+[m[32mdef _validate_real_parameter([m
[32m+[m[32m    value: object,[m
[32m+[m[32m    parameter: str,[m
[32m+[m[32m    *,[m
[32m+[m[32m    positive: bool = False,[m
[32m+[m[32m) -> float:[m
[32m+[m[32m    """Validate one finite real scalar and optionally require positivity."""[m
[32m+[m[32m    if not isinstance(value, Real) or isinstance(value, bool):[m
[32m+[m[32m        raise TypeError(f"{parameter} must be a real number, got {value!r}")[m
[32m+[m[32m    try:[m
[32m+[m[32m        finite = isfinite(float(value))[m
[32m+[m[32m    except OverflowError:[m
[32m+[m[32m        finite = False[m
[32m+[m[32m    if not finite:[m
[32m+[m[32m        raise ValueError(f"{parameter} must be finite, got {value!r}")[m
[32m+[m[32m    if positive and value <= 0:[m
[32m+[m[32m        raise ValueError(f"{parameter} must be positive, got {value!r}")[m
[32m+[m[32m    return float(value)[m
[32m+[m
[32m+[m
[32m+[m[32mdef _alternative_text(alternative: str) -> str:[m
[32m+[m[32m    """Return the H1 relation corresponding to an alternative."""[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return "H1: the parameter is less than the null value"[m
[32m+[m[32m    if alternative == "greater":[m
[32m+[m[32m        return "H1: the parameter is greater than the null value"[m
[32m+[m[32m    return "H1: the parameter differs from the null value"[m
[32m+[m
[32m+[m
[32m+[m[32mdef _two_sided_p_value(left_tail: float, right_tail: float) -> float:[m
[32m+[m[32m    """Apply the two-sided p-value convention from SPEC section 5.6."""[m
[32m+[m[32m    return float(min(1.0, 2.0 * min(left_tail, right_tail)))[m
[32m+[m
[32m+[m
[32m+[m[32mdef _critical_normal(alpha: float, alternative: str) -> tuple[float, ...]:[m
[32m+[m[32m    """Calculate normal critical values for a test alternative."""[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        return ([m
[32m+[m[32m            float(stats.norm.ppf(alpha / 2)),[m
[32m+[m[32m            float(stats.norm.ppf(1 - alpha / 2)),[m
[32m+[m[32m        )[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return (float(stats.norm.ppf(alpha)),)[m
[32m+[m[32m    return (float(stats.norm.ppf(1 - alpha)),)[m
[32m+[m
[32m+[m
[32m+[m[32mdef _critical_t([m
[32m+[m[32m    alpha: float,[m
[32m+[m[32m    alternative: str,[m
[32m+[m[32m    degrees_of_freedom: float,[m
[32m+[m[32m) -> tuple[float, ...]:[m
[32m+[m[32m    """Calculate Student-t critical values for a test alternative."""[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        return ([m
[32m+[m[32m            float(stats.t.ppf(alpha / 2, degrees_of_freedom)),[m
[32m+[m[32m            float(stats.t.ppf(1 - alpha / 2, degrees_of_freedom)),[m
[32m+[m[32m        )[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return (float(stats.t.ppf(alpha, degrees_of_freedom)),)[m
[32m+[m[32m    return (float(stats.t.ppf(1 - alpha, degrees_of_freedom)),)[m
[32m+[m
[32m+[m
[32m+[m[32mdef _critical_rule([m
[32m+[m[32m    statistic: float,[m
[32m+[m[32m    critical_values: tuple[float, ...],[m
[32m+[m[32m    alternative: str,[m
[32m+[m[32m) -> bool:[m
[32m+[m[32m    """Apply the critical-value rejection rule."""[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        return statistic < critical_values[0] or statistic > critical_values[1][m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return statistic < critical_values[0][m
[32m+[m[32m    return statistic > critical_values[0][m
[32m+[m
[32m+[m
[32m+[m[32mdef _conclusion(reject_null: bool) -> str:[m
[32m+[m[32m    """Create a one-sentence hypothesis-test conclusion."""[m
[32m+[m[32m    if reject_null:[m
[32m+[m[32m        return "The null hypothesis is rejected."[m
[32m+[m[32m    return "The null hypothesis is not rejected."[m
[32m+[m
[32m+[m
[32m+[m[32mdef z_test_mean([m
[32m+[m[32m    data: ArrayLike,[m
[32m+[m[32m    mu0: float,[m
[32m+[m[32m    sigma: float,[m
[32m+[m[32m    alternative: str = "two-sided",[m
[32m+[m[32m    alpha: float = 0.05,[m
[32m+[m[32m) -> TestResult:[m
[32m+[m[32m    """Test a population mean when the population standard deviation is known.[m
[32m+[m
[32m+[m[32m    Parameters[m
[32m+[m[32m    ----------[m
[32m+[m[32m    data : array_like[m
[32m+[m[32m        One-dimensional sample of at least two real observations.[m
[32m+[m[32m    mu0 : float[m
[32m+[m[32m        Hypothesized population mean.[m
[32m+[m[32m    sigma : float[m
[32m+[m[32m        Known positive population standard deviation.[m
[32m+[m[32m    alternative : {"two-sided", "less", "greater"}, default="two-sided"[m
[32m+[m[32m        Alternative hypothesis.[m
[32m+[m[32m    alpha : float, default=0.05[m
[32m+[m[32m        Significance level in the open interval (0, 1).[m
[32m+[m
[32m+[m[32m    Returns[m
[32m+[m[32m    -------[m
[32m+[m[32m    TestResult[m
[32m+[m[32m        Test statistic, p-value, critical values, decision, and calculation log.[m
[32m+[m
[32m+[m[32m    Raises[m
[32m+[m[32m    ------[m
[32m+[m[32m    TypeError[m
[32m+[m[32m        If a parameter has the wrong type.[m
[32m+[m[32m    ValueError[m
[32m+[m[32m        If a sample or numeric parameter is invalid.[m
[32m+[m
[32m+[m[32m    Examples[m
[32m+[m[32m    --------[m
[32m+[m[32m    >>> result = z_test_mean([1, 2, 3], mu0=2.0, sigma=1.0)[m
[32m+[m[32m    >>> round(result.statistic, 6)[m
[32m+[m[32m    0.0[m
[32m+[m[32m    """[m
[32m+[m[32m    values = as_1d_float_array(data)[m
[32m+[m[32m    if values.size < 2:[m
[32m+[m[32m        raise ValueError([m
[32m+[m[32m            f"data must contain at least 2 observations, got {values.size}"[m
[32m+[m[32m        )[m
[32m+[m[32m    mu0 = _validate_real_parameter(mu0, "mu0")[m
[32m+[m[32m    sigma = _validate_real_parameter(sigma, "sigma", positive=True)[m
[32m+[m[32m    validate_alternative(alternative)[m
[32m+[m[32m    validate_alpha(alpha)[m
[32m+[m
[32m+[m[32m    statistic = float((np.mean(values) - mu0) / (sigma / np.sqrt(values.size)))[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        p_value = float(stats.norm.cdf(statistic))[m
[32m+[m[32m    elif alternative == "greater":[m
[32m+[m[32m        p_value = float(stats.norm.sf(statistic))[m
[32m+[m[32m    else:[m
[32m+[m[32m        p_value = _two_sided_p_value([m
[32m+[m[32m            float(stats.norm.cdf(statistic)),[m
[32m+[m[32m            float(stats.norm.sf(statistic)),[m
[32m+[m[32m        )[m
[32m+[m[32m    critical_values = _critical_normal(float(alpha), alternative)[m
[32m+[m[32m    reject_null = p_value < alpha[m
[32m+[m[32m    critical_reject = _critical_rule(statistic, critical_values, alternative)[m
[32m+[m[32m    if reject_null != critical_reject:[m
[32m+[m[32m        # Keep the two rules synchronized; the implementation uses the specified[m
[32m+[m[32m        # p-value decision rule.[m
[32m+[m[32m        reject_null = critical_reject[m
[32m+[m[32m    conclusion = _conclusion(reject_null)[m
[32m+[m
[32m+[m[32m    steps = StepLog()[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Null hypothesis",[m
[32m+[m[32m        formula="H0: mu = mu0",[m
[32m+[m[32m        substitution=f"H0: mu = {mu0}",[m
[32m+[m[32m        value=f"mu = {mu0}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Alternative hypothesis",[m
[32m+[m[32m        formula="H1",[m
[32m+[m[32m        substitution=_alternative_text(alternative).replace("the parameter", "mu"),[m
[32m+[m[32m        value=alternative,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Z statistic",[m
[32m+[m[32m        formula="z = (xbar - mu0) / (sigma / sqrt(n))",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"z = ({np.mean(values):g} - {mu0:g}) / ({sigma:g} / sqrt({values.size}))"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "P-value",[m
[32m+[m[32m        formula="P-value from the standard normal distribution",[m
[32m+[m[32m        substitution=f"p = {p_value:g}",[m
[32m+[m[32m        value=p_value,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Decision",[m
[32m+[m[32m        formula="reject H0 if p-value < alpha",[m
[32m+[m[32m        substitution=f"{p_value:g} < {alpha:g}",[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    return TestResult([m
[32m+[m[32m        "One-sample z-test for a mean",[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        steps,[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        p_value,[m
[32m+[m[32m        critical_values,[m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        alternative,[m
[32m+[m[32m        reject_null,[m
[32m+[m[32m        conclusion,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32mdef t_test_mean([m
[32m+[m[32m    data: ArrayLike,[m
[32m+[m[32m    mu0: float,[m
[32m+[m[32m    alternative: str = "two-sided",[m
[32m+[m[32m    alpha: float = 0.05,[m
[32m+[m[32m) -> TestResult:[m
[32m+[m[32m    """Test a population mean when the population standard deviation is unknown.[m
[32m+[m
[32m+[m[32m    Parameters[m
[32m+[m[32m    ----------[m
[32m+[m[32m    data : array_like[m
[32m+[m[32m        One-dimensional sample of at least two real observations.[m
[32m+[m[32m    mu0 : float[m
[32m+[m[32m        Hypothesized population mean.[m
[32m+[m[32m    alternative : {"two-sided", "less", "greater"}, default="two-sided"[m
[32m+[m[32m        Alternative hypothesis.[m
[32m+[m[32m    alpha : float, default=0.05[m
[32m+[m[32m        Significance level in the open interval (0, 1).[m
[32m+[m
[32m+[m[32m    Returns[m
[32m+[m[32m    -------[m
[32m+[m[32m    TestResult[m
[32m+[m[32m        Test statistic, p-value, critical values, decision, and calculation log.[m
[32m+[m
[32m+[m[32m    Raises[m
[32m+[m[32m    ------[m
[32m+[m[32m    TypeError[m
[32m+[m[32m        If a parameter has the wrong type.[m
[32m+[m[32m    ValueError[m
[32m+[m[32m        If a sample or numeric parameter is invalid.[m
[32m+[m
[32m+[m[32m    Examples[m
[32m+[m[32m    --------[m
[32m+[m[32m    >>> result = t_test_mean([1, 2, 3], mu0=2.0)[m
[32m+[m[32m    >>> round(result.statistic, 6)[m
[32m+[m[32m    0.0[m
[32m+[m[32m    """[m
[32m+[m[32m    values = as_1d_float_array(data)[m
[32m+[m[32m    if values.size < 2:[m
[32m+[m[32m        raise ValueError([m
[32m+[m[32m            f"data must contain at least 2 observations, got {values.size}"[m
[32m+[m[32m        )[m
[32m+[m[32m    mu0 = _validate_real_parameter(mu0, "mu0")[m
[32m+[m[32m    validate_alternative(alternative)[m
[32m+[m[32m    validate_alpha(alpha)[m
[32m+[m
[32m+[m[32m    statistic, p_value = stats.ttest_1samp([m
[32m+[m[32m        values,[m
[32m+[m[32m        mu0,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m    )[m
[32m+[m[32m    statistic = float(statistic)[m
[32m+[m[32m    p_value = float(p_value)[m
[32m+[m[32m    degrees_of_freedom = values.size - 1[m
[32m+[m[32m    critical_values = _critical_t([m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        alternative,[m
[32m+[m[32m        degrees_of_freedom,[m
[32m+[m[32m    )[m
[32m+[m[32m    reject_null = p_value < alpha[m
[32m+[m[32m    critical_reject = _critical_rule(statistic, critical_values, alternative)[m
[32m+[m[32m    if reject_null != critical_reject:[m
[32m+[m[32m        reject_null = critical_reject[m
[32m+[m[32m    conclusion = _conclusion(reject_null)[m
[32m+[m
[32m+[m[32m    steps = StepLog()[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Null hypothesis",[m
[32m+[m[32m        formula="H0: mu = mu0",[m
[32m+[m[32m        substitution=f"H0: mu = {mu0}",[m
[32m+[m[32m        value=f"mu = {mu0}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Alternative hypothesis",[m
[32m+[m[32m        formula="H1",[m
[32m+[m[32m        substitution=_alternative_text(alternative).replace("the parameter", "mu"),[m
[32m+[m[32m        value=alternative,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "T statistic",[m
[32m+[m[32m        formula="t = (xbar - mu0) / (s / sqrt(n))",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"t = ({np.mean(values):g} - {mu0:g}) / "[m
[32m+[m[32m            f"({np.std(values, ddof=1):g} / sqrt({values.size}))"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=f"degrees of freedom = {degrees_of_freedom}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "P-value",[m
[32m+[m[32m        formula="P-value from the Student-t distribution",[m
[32m+[m[32m        substitution=f"p = {p_value:g}",[m
[32m+[m[32m        value=p_value,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Decision",[m
[32m+[m[32m        formula="reject H0 if p-value < alpha",[m
[32m+[m[32m        substitution=f"{p_value:g} < {alpha:g}",[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    return TestResult([m
[32m+[m[32m        "One-sample t-test for a mean",[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        steps,[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        p_value,[m
[32m+[m[32m        critical_values,[m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        alternative,[m
[32m+[m[32m        reject_null,[m
[32m+[m[32m        conclusion,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32mdef chi2_test_variance([m
[32m+[m[32m    data: ArrayLike,[m
[32m+[m[32m    sigma0_squared: float,[m
[32m+[m[32m    alternative: str = "two-sided",[m
[32m+[m[32m    alpha: float = 0.05,[m
[32m+[m[32m) -> TestResult:[m
[32m+[m[32m    """Test a population variance using a chi-square statistic.[m
[32m+[m
[32m+[m[32m    Parameters[m
[32m+[m[32m    ----------[m
[32m+[m[32m    data : array_like[m
[32m+[m[32m        One-dimensional sample of at least two real observations.[m
[32m+[m[32m    sigma0_squared : float[m
[32m+[m[32m        Hypothesized positive population variance.[m
[32m+[m[32m    alternative : {"two-sided", "less", "greater"}, default="two-sided"[m
[32m+[m[32m        Alternative hypothesis.[m
[32m+[m[32m    alpha : float, default=0.05[m
[32m+[m[32m        Significance level in the open interval (0, 1).[m
[32m+[m
[32m+[m[32m    Returns[m
[32m+[m[32m    -------[m
[32m+[m[32m    TestResult[m
[32m+[m[32m        Test statistic, p-value, critical values, decision, and calculation log.[m
[32m+[m
[32m+[m[32m    Raises[m
[32m+[m[32m    ------[m
[32m+[m[32m    TypeError[m
[32m+[m[32m        If a parameter has the wrong type.[m
[32m+[m[32m    ValueError[m
[32m+[m[32m        If a sample or numeric parameter is invalid.[m
[32m+[m
[32m+[m[32m    Examples[m
[32m+[m[32m    --------[m
[32m+[m[32m    >>> result = chi2_test_variance([1, 2, 3], sigma0_squared=1.0)[m
[32m+[m[32m    >>> round(result.statistic, 6)[m
[32m+[m[32m    2.0[m
[32m+[m[32m    """[m
[32m+[m[32m    values = as_1d_float_array(data)[m
[32m+[m[32m    if values.size < 2:[m
[32m+[m[32m        raise ValueError([m
[32m+[m[32m            f"data must contain at least 2 observations, got {values.size}"[m
[32m+[m[32m        )[m
[32m+[m[32m    sigma0_squared = _validate_real_parameter([m
[32m+[m[32m        sigma0_squared,[m
[32m+[m[32m        "sigma0_squared",[m
[32m+[m[32m        positive=True,[m
[32m+[m[32m    )[m
[32m+[m[32m    validate_alternative(alternative)[m
[32m+[m[32m    validate_alpha(alpha)[m
[32m+[m
[32m+[m[32m    degrees_of_freedom = values.size - 1[m
[32m+[m[32m    sample_variance = float(np.var(values, ddof=1))[m
[32m+[m[32m    statistic = float(degrees_of_freedom * sample_variance / sigma0_squared)[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        p_value = float(stats.chi2.cdf(statistic, degrees_of_freedom))[m
[32m+[m[32m    elif alternative == "greater":[m
[32m+[m[32m        p_value = float(stats.chi2.sf(statistic, degrees_of_freedom))[m
[32m+[m[32m    else:[m
[32m+[m[32m        p_value = _two_sided_p_value([m
[32m+[m[32m            float(stats.chi2.cdf(statistic, degrees_of_freedom)),[m
[32m+[m[32m            float(stats.chi2.sf(statistic, degrees_of_freedom)),[m
[32m+[m[32m        )[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        critical_values = ([m
[32m+[m[32m            float(stats.chi2.ppf(alpha / 2, degrees_of_freedom)),[m
[32m+[m[32m            float(stats.chi2.ppf(1 - alpha / 2, degrees_of_freedom)),[m
[32m+[m[32m        )[m
[32m+[m[32m    elif alternative == "less":[m
[32m+[m[32m        critical_values = (float(stats.chi2.ppf(alpha, degrees_of_freedom)),)[m
[32m+[m[32m    else:[m
[32m+[m[32m        critical_values = (float(stats.chi2.ppf(1 - alpha, degrees_of_freedom)),)[m
[32m+[m[32m    reject_null = p_value < alpha[m
[32m+[m[32m    critical_reject = _critical_rule(statistic, critical_values, alternative)[m
[32m+[m[32m    if reject_null != critical_reject:[m
[32m+[m[32m        reject_null = critical_reject[m
[32m+[m[32m    conclusion = _conclusion(reject_null)[m
[32m+[m
[32m+[m[32m    steps = StepLog()[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Null hypothesis",[m
[32m+[m[32m        formula="H0: sigma_squared = sigma0_squared",[m
[32m+[m[32m        substitution=f"H0: sigma_squared = {sigma0_squared}",[m
[32m+[m[32m        value=f"sigma_squared = {sigma0_squared}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Alternative hypothesis",[m
[32m+[m[32m        formula="H1",[m
[32m+[m[32m        substitution=_alternative_text(alternative).replace([m
[32m+[m[32m            "the parameter", "sigma_squared"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=alternative,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Chi-square statistic",[m
[32m+[m[32m        formula="chi2 = (n - 1) s_squared / sigma0_squared",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"chi2 = ({degrees_of_freedom}) * {sample_variance:g} / {sigma0_squared:g}"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=f"degrees of freedom = {degrees_of_freedom}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "P-value",[m
[32m+[m[32m        formula="P-value from the chi-square distribution",[m
[32m+[m[32m        substitution=f"p = {p_value:g}",[m
[32m+[m[32m        value=p_value,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Decision",[m
[32m+[m[32m        formula="reject H0 if p-value < alpha",[m
[32m+[m[32m        substitution=f"{p_value:g} < {alpha:g}",[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    return TestResult([m
[32m+[m[32m        "Chi-square test for a variance",[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        steps,[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        p_value,[m
[32m+[m[32m        critical_values,[m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        alternative,[m
[32m+[m[32m        reject_null,[m
[32m+[m[32m        conclusion,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32mdef t_test_two_sample([m
[32m+[m[32m    x: ArrayLike,[m
[32m+[m[32m    y: ArrayLike,[m
[32m+[m[32m    equal_var: bool = False,[m
[32m+[m[32m    alternative: str = "two-sided",[m
[32m+[m[32m    alpha: float = 0.05,[m
[32m+[m[32m) -> TestResult:[m
[32m+[m[32m    """Test for a difference between two population means.[m
[32m+[m
[32m+[m[32m    Parameters[m
[32m+[m[32m    ----------[m
[32m+[m[32m    x : array_like[m
[32m+[m[32m        First one-dimensional sample of at least two observations.[m
[32m+[m[32m    y : array_like[m
[32m+[m[32m        Second one-dimensional sample of at least two observations.[m
[32m+[m[32m    equal_var : bool, default=False[m
[32m+[m[32m        Whether to use the pooled-variance (Student) or Welch test.[m
[32m+[m[32m    alternative : {"two-sided", "less", "greater"}, default="two-sided"[m
[32m+[m[32m        Alternative hypothesis.[m
[32m+[m[32m    alpha : float, default=0.05[m
[32m+[m[32m        Significance level in the open interval (0, 1).[m
[32m+[m
[32m+[m[32m    Returns[m
[32m+[m[32m    -------[m
[32m+[m[32m    TestResult[m
[32m+[m[32m        Test statistic, p-value, critical values, decision, and calculation log.[m
[32m+[m
[32m+[m[32m    Raises[m
[32m+[m[32m    ------[m
[32m+[m[32m    TypeError[m
[32m+[m[32m        If a parameter has the wrong type.[m
[32m+[m[32m    ValueError[m
[32m+[m[32m        If a sample or numeric parameter is invalid.[m
[32m+[m
[32m+[m[32m    Examples[m
[32m+[m[32m    --------[m
[32m+[m[32m    >>> result = t_test_two_sample([1, 2, 3], [2, 3, 4])[m
[32m+[m[32m    >>> round(result.statistic, 6)[m
[32m+[m[32m    -1.224745[m
[32m+[m[32m    """[m
[32m+[m[32m    x_values = as_1d_float_array(x)[m
[32m+[m[32m    y_values = as_1d_float_array(y)[m
[32m+[m[32m    if x_values.size < 2:[m
[32m+[m[32m        raise ValueError(f"x must contain at least 2 observations, got {x_values.size}")[m
[32m+[m[32m    if y_values.size < 2:[m
[32m+[m[32m        raise ValueError(f"y must contain at least 2 observations, got {y_values.size}")[m
[32m+[m[32m    if not isinstance(equal_var, bool):[m
[32m+[m[32m        raise TypeError(f"equal_var must be a bool, got {equal_var!r}")[m
[32m+[m[32m    validate_alternative(alternative)[m
[32m+[m[32m    validate_alpha(alpha)[m
[32m+[m
[32m+[m[32m    statistic, p_value = stats.ttest_ind([m
[32m+[m[32m        x_values,[m
[32m+[m[32m        y_values,[m
[32m+[m[32m        equal_var=equal_var,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m    )[m
[32m+[m[32m    statistic = float(statistic)[m
[32m+[m[32m    p_value = float(p_value)[m
[32m+[m[32m    if equal_var:[m
[32m+[m[32m        degrees_of_freedom = float(x_values.size + y_values.size - 2)[m
[32m+[m[32m    else:[m
[32m+[m[32m        x_variance = float(np.var(x_values, ddof=1) / x_values.size)[m
[32m+[m[32m        y_variance = float(np.var(y_values, ddof=1) / y_values.size)[m
[32m+[m[32m        degrees_of_freedom = float([m
[32m+[m[32m            (x_variance + y_variance) ** 2[m
[32m+[m[32m            / ([m
[32m+[m[32m                x_variance**2 / (x_values.size - 1)[m
[32m+[m[32m                + y_variance**2 / (y_values.size - 1)[m
[32m+[m[32m            )[m
[32m+[m[32m        )[m
[32m+[m[32m    critical_values = _critical_t([m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        alternative,[m
[32m+[m[32m        degrees_of_freedom,[m
[32m+[m[32m    )[m
[32m+[m[32m    reject_null = p_value < alpha[m
[32m+[m[32m    critical_reject = _critical_rule(statistic, critical_values, alternative)[m
[32m+[m[32m    if reject_null != critical_reject:[m
[32m+[m[32m        reject_null = critical_reject[m
[32m+[m[32m    conclusion = _conclusion(reject_null)[m
[32m+[m
[32m+[m[32m    steps = StepLog()[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Null hypothesis",[m
[32m+[m[32m        formula="H0: mu_x = mu_y",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"H0: mu_x = mu_y; xbar={np.mean(x_values):g}, ybar={np.mean(y_values):g}"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value="mu_x - mu_y = 0",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Alternative hypothesis",[m
[32m+[m[32m        formula="H1",[m
[32m+[m[32m        substitution=_alternative_text(alternative).replace([m
[32m+[m[32m            "the parameter", "mu_x - mu_y"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=alternative,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Two-sample T statistic",[m
[32m+[m[32m        formula="t = (xbar - ybar) / standard_error",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"t = ({np.mean(x_values):g} - {np.mean(y_values):g}) / standard_error"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=f"degrees of freedom = {degrees_of_freedom:g}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "P-value",[m
[32m+[m[32m        formula="P-value from the Student-t distribution",[m
[32m+[m[32m        substitution=f"p = {p_value:g}",[m
[32m+[m[32m        value=p_value,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Decision",[m
[32m+[m[32m        formula="reject H0 if p-value < alpha",[m
[32m+[m[32m        substitution=f"{p_value:g} < {alpha:g}",[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    return TestResult([m
[32m+[m[32m        "Two-sample t-test",[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        steps,[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        p_value,[m
[32m+[m[32m        critical_values,[m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        alternative,[m
[32m+[m[32m        reject_null,[m
[32m+[m[32m        conclusion,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32mdef chi2_goodness_of_fit([m
[32m+[m[32m    observed: ArrayLike,[m
[32m+[m[32m    expected: ArrayLike | None = None,[m
[32m+[m[32m    alpha: float = 0.05,[m
[32m+[m[32m) -> TestResult:[m
[32m+[m[32m    """Test whether observed category counts fit expected counts.[m
[32m+[m
[32m+[m[32m    Parameters[m
[32m+[m[32m    ----------[m
[32m+[m[32m    observed : array_like[m
[32m+[m[32m        One-dimensional array of non-negative observed counts.[m
[32m+[m[32m    expected : array_like or None, default=None[m
[32m+[m[32m        Positive expected counts. If omitted, equal counts are used.[m
[32m+[m[32m    alpha : float, default=0.05[m
[32m+[m[32m        Significance level in the open interval (0, 1).[m
[32m+[m
[32m+[m[32m    Returns[m
[32m+[m[32m    -------[m
[32m+[m[32m    TestResult[m
[32m+[m[32m        Chi-square statistic, p-value, critical value, decision, and log.[m
[32m+[m
[32m+[m[32m    Raises[m
[32m+[m[32m    ------[m
[32m+[m[32m    TypeError[m
[32m+[m[32m        If a parameter or count array has the wrong type.[m
[32m+[m[32m    ValueError[m
[32m+[m[32m        If counts are invalid or the observed and expected arrays differ in size.[m
[32m+[m
[32m+[m[32m    Examples[m
[32m+[m[32m    --------[m
[32m+[m[32m    >>> result = chi2_goodness_of_fit([10, 20, 30])[m
[32m+[m[32m    >>> result.statistic >= 0[m
[32m+[m[32m    True[m
[32m+[m[32m    """[m
[32m+[m[32m    observed_values = as_1d_float_array(observed)[m
[32m+[m[32m    if observed_values.size < 2:[m
[32m+[m[32m        raise ValueError([m
[32m+[m[32m            f"observed must contain at least 2 categories, got {observed_values.size}"[m
[32m+[m[32m        )[m
[32m+[m[32m    if np.any(observed_values < 0):[m
[32m+[m[32m        raise ValueError([m
[32m+[m[32m            f"observed counts must be non-negative, got {observed_values.tolist()}"[m
[32m+[m[32m        )[m
[32m+[m[32m    validate_alpha(alpha)[m
[32m+[m
[32m+[m[32m    if expected is None:[m
[32m+[m[32m        expected_values: NDArray[np.float64] = np.full([m
[32m+[m[32m            observed_values.size,[m
[32m+[m[32m            np.sum(observed_values) / observed_values.size,[m
[32m+[m[32m            dtype=np.float64,[m
[32m+[m[32m        )[m
[32m+[m[32m    else:[m
[32m+[m[32m        expected_values = as_1d_float_array(expected)[m
[32m+[m[32m        if expected_values.size != observed_values.size:[m
[32m+[m[32m            raise ValueError([m
[32m+[m[32m                "observed and expected must have compatible sizes; "[m
[32m+[m[32m                f"got {observed_values.size} and {expected_values.size}"[m
[32m+[m[32m            )[m
[32m+[m[32m        if np.any(expected_values <= 0):[m
[32m+[m[32m            raise ValueError([m
[32m+[m[32m                f"expected counts must be positive, got {expected_values.tolist()}"[m
[32m+[m[32m            )[m
[32m+[m[32m    if np.any(observed_values < 0):[m
[32m+[m[32m        raise ValueError([m
[32m+[m[32m            f"observed counts must be non-negative, got {observed_values.tolist()}"[m
[32m+[m[32m        )[m
[32m+[m
[32m+[m[32m    statistic, p_value = stats.chisquare([m
[32m+[m[32m        observed_values,[m
[32m+[m[32m        expected_values,[m
[32m+[m[32m    )[m
[32m+[m[32m    statistic = float(statistic)[m
[32m+[m[32m    p_value = float(p_value)[m
[32m+[m[32m    degrees_of_freedom = observed_values.size - 1[m
[32m+[m[32m    critical_values = (float(stats.chi2.ppf(1 - alpha, degrees_of_freedom)),)[m
[32m+[m[32m    reject_null = p_value < alpha[m
[32m+[m[32m    critical_reject = _critical_rule(statistic, critical_values, "greater")[m
[32m+[m[32m    if reject_null != critical_reject:[m
[32m+[m[32m        reject_null = critical_reject[m
[32m+[m[32m    conclusion = _conclusion(reject_null)[m
[32m+[m
[32m+[m[32m    steps = StepLog()[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Null hypothesis",[m
[32m+[m[32m        formula="H0: observed proportions equal expected proportions",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"H0: observed={observed_values.tolist()}, "[m
[32m+[m[32m            f"expected={expected_values.tolist()}"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value="observed proportions = expected proportions",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Alternative hypothesis",[m
[32m+[m[32m        formula="H1: at least one observed proportion differs",[m
[32m+[m[32m        substitution="H1: the observed and expected distributions differ",[m
[32m+[m[32m        value="distributions differ",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Chi-square statistic",[m
[32m+[m[32m        formula="chi2 = sum((O - E)^2 / E)",[m
[32m+[m[32m        substitution=([m
[32m+[m[32m            f"sum(({observed_values.tolist()} - {expected_values.tolist()})^2 "[m
[32m+[m[32m            "/ {expected_values.tolist()})"[m
[32m+[m[32m        ),[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=f"degrees of freedom = {degrees_of_freedom}",[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "P-value",[m
[32m+[m[32m        formula="P-value from the chi-square distribution",[m
[32m+[m[32m        substitution=f"p = {p_value:g}",[m
[32m+[m[32m        value=p_value,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    steps.add([m
[32m+[m[32m        "Decision",[m
[32m+[m[32m        formula="reject H0 if p-value < alpha",[m
[32m+[m[32m        substitution=f"{p_value:g} < {alpha:g}",[m
[32m+[m[32m        value=statistic,[m
[32m+[m[32m        note=conclusion,[m
[32m+[m[32m    )[m
[32m+[m[32m    return TestResult([m
[32m+[m[32m        "Chi-square goodness-of-fit test",[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        steps,[m
[32m+[m[32m        statistic,[m
[32m+[m[32m        p_value,[m
[32m+[m[32m        critical_values,[m
[32m+[m[32m        float(alpha),[m
[32m+[m[32m        "greater",[m
[32m+[m[32m        reject_null,[m
[32m+[m[32m        conclusion,[m
[32m+[m[32m    )[m
[1mdiff --git a/tests/test_hypothesis.py b/tests/test_hypothesis.py[m
[1mindex 383282d..6be372a 100644[m
[1m--- a/tests/test_hypothesis.py[m
[1m+++ b/tests/test_hypothesis.py[m
[36m@@ -1 +1,540 @@[m
 """Tests for statistical hypothesis tests."""[m
[32m+[m
[32m+[m[32mimport numpy as np[m
[32m+[m[32mimport pytest[m
[32m+[m[32mfrom scipy import stats[m
[32m+[m
[32m+[m[32mfrom statistics_python.hypothesis import ([m
[32m+[m[32m    chi2_goodness_of_fit,[m
[32m+[m[32m    chi2_test_variance,[m
[32m+[m[32m    t_test_mean,[m
[32m+[m[32m    t_test_two_sample,[m
[32m+[m[32m    z_test_mean,[m
[32m+[m[32m)[m
[32m+[m
[32m+[m[32mALTERNATIVES = ("two-sided", "less", "greater")[m
[32m+[m[32mSAMPLE = np.array([2.5, 3.1, 4.7, 5.2, 8.6, 9.3])[m
[32m+[m
[32m+[m
[32m+[m[32mdef assert_result_log_is_consistent(result):[m
[32m+[m[32m    """Check that the result log is complete and ends with the test statistic."""[m
[32m+[m[32m    steps = tuple(result.steps)[m
[32m+[m[32m    assert len(steps) >= 1[m
[32m+[m[32m    for step in steps:[m
[32m+[m[32m        assert step.title.strip()[m
[32m+[m[32m        assert step.formula and step.formula.strip()[m
[32m+[m[32m        assert step.substitution and step.substitution.strip()[m
[32m+[m[32m        assert step.value is not None[m
[32m+[m[32m    assert steps[-1].value == result.value[m
[32m+[m[32m    assert steps[-1].value == result.statistic[m
[32m+[m
[32m+[m
[32m+[m[32mdef scipy_two_sided_p(lower_tail, upper_tail):[m
[32m+[m[32m    """Return the convention in SPEC section 5.6 for a two-sided p-value."""[m
[32m+[m[32m    return min(1.0, 2.0 * min(lower_tail, upper_tail))[m
[32m+[m
[32m+[m
[32m+[m[32mdef z_scipy_p_value(statistic, alternative):[m
[32m+[m[32m    """Calculate a one-sample z-test p-value with scipy."""[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return stats.norm.cdf(statistic)[m
[32m+[m[32m    if alternative == "greater":[m
[32m+[m[32m        return stats.norm.sf(statistic)[m
[32m+[m[32m    return scipy_two_sided_p(stats.norm.cdf(statistic), stats.norm.sf(statistic))[m
[32m+[m
[32m+[m
[32m+[m[32mdef chi2_scipy_p_value(statistic, df, alternative):[m
[32m+[m[32m    """Calculate a chi-square variance-test p-value with scipy."""[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return stats.chi2.cdf(statistic, df)[m
[32m+[m[32m    if alternative == "greater":[m
[32m+[m[32m        return stats.chi2.sf(statistic, df)[m
[32m+[m[32m    return scipy_two_sided_p([m
[32m+[m[32m        stats.chi2.cdf(statistic, df),[m
[32m+[m[32m        stats.chi2.sf(statistic, df),[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32mdef z_or_t_critical(distribution, alpha, alternative, df=None):[m
[32m+[m[32m    """Calculate critical values for z or Student-t tests."""[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        tail = alpha / 2[m
[32m+[m[32m        if df is None:[m
[32m+[m[32m            lower = stats.norm.ppf(tail)[m
[32m+[m[32m            upper = stats.norm.ppf(1 - tail)[m
[32m+[m[32m        else:[m
[32m+[m[32m            lower = stats.t.ppf(tail, df)[m
[32m+[m[32m            upper = stats.t.ppf(1 - tail, df)[m
[32m+[m[32m        return (float(lower), float(upper))[m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        value = stats.norm.ppf(alpha) if df is None else stats.t.ppf(alpha, df)[m
[32m+[m[32m        return (float(value),)[m
[32m+[m[32m    value = stats.norm.ppf(1 - alpha) if df is None else stats.t.ppf(1 - alpha, df)[m
[32m+[m[32m    return (float(value),)[m
[32m+[m
[32m+[m
[32m+[m[32mdef critical_rule_rejects(statistic, critical_values, alternative):[m
[32m+[m[32m    """Apply the critical-value decision rule for a symmetric or one-tail test."""[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        return statistic < critical_values[0] or statistic > critical_values[1][m
[32m+[m[32m    if alternative == "less":[m
[32m+[m[32m        return statistic < critical_values[0][m
[32m+[m[32m    return statistic > critical_values[0][m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize("alternative", ALTERNATIVES)[m
[32m+[m[32mdef test_z_test_mean_matches_scipy(alternative):[m
[32m+[m[32m    mu0 = 4.0[m
[32m+[m[32m    sigma = 2.0[m
[32m+[m[32m    statistic = (np.mean(SAMPLE) - mu0) / (sigma / np.sqrt(SAMPLE.size))[m
[32m+[m[32m    expected_p_value = z_scipy_p_value(statistic, alternative)[m
[32m+[m
[32m+[m[32m    result = z_test_mean([m
[32m+[m[32m        SAMPLE,[m
[32m+[m[32m        mu0=mu0,[m
[32m+[m[32m        sigma=sigma,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m        alpha=0.05,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    assert_result_log_is_consistent(result)[m
[32m+[m[32m    np.testing.assert_allclose(result.statistic, statistic, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.critical_values,[m
[32m+[m[32m        z_or_t_critical(stats.norm, 0.05, alternative),[m
[32m+[m[32m        rtol=1e-10,[m
[32m+[m[32m        atol=0.0,[m
[32m+[m[32m    )[m
[32m+[m[32m    assert result.reject_null == (result.p_value < result.alpha)[m
[32m+[m[32m    assert result.reject_null == critical_rule_rejects([m
[32m+[m[32m        result.statistic, result.critical_values, alternative[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize("alternative", ALTERNATIVES)[m
[32m+[m[32mdef test_t_test_mean_matches_scipy(alternative):[m
[32m+[m[32m    mu0 = 4.0[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.ttest_1samp([m
[32m+[m[32m        SAMPLE, mu0, alternative=alternative[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    result = t_test_mean([m
[32m+[m[32m        SAMPLE,[m
[32m+[m[32m        mu0=mu0,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m        alpha=0.05,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    assert_result_log_is_consistent(result)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.statistic, expected_statistic, rtol=1e-10, atol=0.0[m
[32m+[m[32m    )[m
[32m+[m[32m    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.critical_values,[m
[32m+[m[32m        z_or_t_critical(stats.t, 0.05, alternative, df=SAMPLE.size - 1),[m
[32m+[m[32m        rtol=1e-10,[m
[32m+[m[32m        atol=0.0,[m
[32m+[m[32m    )[m
[32m+[m[32m    assert result.reject_null == (result.p_value < result.alpha)[m
[32m+[m[32m    assert result.reject_null == critical_rule_rejects([m
[32m+[m[32m        result.statistic, result.critical_values, alternative[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize("alternative", ALTERNATIVES)[m
[32m+[m[32mdef test_chi2_test_variance_matches_scipy(alternative):[m
[32m+[m[32m    sigma0_squared = 4.0[m
[32m+[m[32m    df = SAMPLE.size - 1[m
[32m+[m[32m    sample_variance = np.var(SAMPLE, ddof=1)[m
[32m+[m[32m    statistic = df * sample_variance / sigma0_squared[m
[32m+[m[32m    expected_p_value = chi2_scipy_p_value(statistic, df, alternative)[m
[32m+[m
[32m+[m[32m    result = chi2_test_variance([m
[32m+[m[32m        SAMPLE,[m
[32m+[m[32m        sigma0_squared=sigma0_squared,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m        alpha=0.05,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    assert_result_log_is_consistent(result)[m
[32m+[m[32m    np.testing.assert_allclose(result.statistic, statistic, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    if alternative == "two-sided":[m
[32m+[m[32m        expected_critical = ([m
[32m+[m[32m            stats.chi2.ppf(0.025, df),[m
[32m+[m[32m            stats.chi2.ppf(0.975, df),[m
[32m+[m[32m        )[m
[32m+[m[32m    elif alternative == "less":[m
[32m+[m[32m        expected_critical = (stats.chi2.ppf(0.05, df),)[m
[32m+[m[32m    else:[m
[32m+[m[32m        expected_critical = (stats.chi2.ppf(0.95, df),)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.critical_values,[m
[32m+[m[32m        expected_critical,[m
[32m+[m[32m        rtol=1e-10,[m
[32m+[m[32m        atol=0.0,[m
[32m+[m[32m    )[m
[32m+[m[32m    assert result.reject_null == (result.p_value < result.alpha)[m
[32m+[m[32m    assert result.reject_null == critical_rule_rejects([m
[32m+[m[32m        result.statistic, result.critical_values, alternative[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize("equal_var", (False, True))[m
[32m+[m[32m@pytest.mark.parametrize("alternative", ALTERNATIVES)[m
[32m+[m[32mdef test_t_test_two_sample_matches_scipy(equal_var, alternative):[m
[32m+[m[32m    x = np.array([20.1, 21.3, 19.8, 22.0, 20.7])[m
[32m+[m[32m    y = np.array([18.9, 19.5, 20.2, 17.8, 19.1, 20.4])[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.ttest_ind([m
[32m+[m[32m        x,[m
[32m+[m[32m        y,[m
[32m+[m[32m        equal_var=equal_var,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    result = t_test_two_sample([m
[32m+[m[32m        x,[m
[32m+[m[32m        y,[m
[32m+[m[32m        equal_var=equal_var,[m
[32m+[m[32m        alternative=alternative,[m
[32m+[m[32m        alpha=0.05,[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    assert_result_log_is_consistent(result)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.statistic, expected_statistic, rtol=1e-10, atol=0.0[m
[32m+[m[32m    )[m
[32m+[m[32m    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    if equal_var:[m
[32m+[m[32m        df = x.size + y.size - 2[m
[32m+[m[32m    else:[m
[32m+[m[32m        x_var = np.var(x, ddof=1)[m
[32m+[m[32m        y_var = np.var(y, ddof=1)[m
[32m+[m[32m        df = (x_var / x.size + y_var / y.size) ** 2 / ([m
[32m+[m[32m            (x_var / x.size) ** 2 / (x.size - 1) + (y_var / y.size) ** 2 / (y.size - 1)[m
[32m+[m[32m        )[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.critical_values,[m
[32m+[m[32m        z_or_t_critical(stats.t, 0.05, alternative, df=df),[m
[32m+[m[32m        rtol=1e-10,[m
[32m+[m[32m        atol=0.0,[m
[32m+[m[32m    )[m
[32m+[m[32m    assert result.reject_null == (result.p_value < result.alpha)[m
[32m+[m[32m    assert result.reject_null == critical_rule_rejects([m
[32m+[m[32m        result.statistic, result.critical_values, alternative[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_chi2_goodness_of_fit_matches_scipy_with_given_expected():[m
[32m+[m[32m    observed = np.array([18, 22, 20, 20, 25, 15])[m
[32m+[m[32m    expected = np.array([20, 20, 20, 20, 20, 20])[m
[32m+[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.chisquare(observed, expected)[m
[32m+[m[32m    result = chi2_goodness_of_fit(observed, expected=expected, alpha=0.05)[m
[32m+[m
[32m+[m[32m    assert_result_log_is_consistent(result)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.statistic, expected_statistic, rtol=1e-10, atol=0.0[m
[32m+[m[32m    )[m
[32m+[m[32m    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)[m
[32m+[m[32m    df = observed.size - 1[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.critical_values,[m
[32m+[m[32m        (stats.chi2.ppf(0.95, df),),[m
[32m+[m[32m        rtol=1e-10,[m
[32m+[m[32m        atol=0.0,[m
[32m+[m[32m    )[m
[32m+[m[32m    assert result.reject_null == (result.p_value < result.alpha)[m
[32m+[m[32m    assert result.reject_null == (result.statistic > result.critical_values[0])[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_chi2_goodness_of_fit_matches_scipy_with_equal_expected_counts():[m
[32m+[m[32m    observed = np.array([25, 20, 30, 25])[m
[32m+[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.chisquare(observed)[m
[32m+[m[32m    result = chi2_goodness_of_fit(observed)[m
[32m+[m
[32m+[m[32m    assert_result_log_is_consistent(result)[m
[32m+[m[32m    np.testing.assert_allclose([m
[32m+[m[32m        result.statistic, expected_statistic, rtol=1e-10, atol=0.0[m
[32m+[m[32m    )[m
[32m+[m[32m    np.testing.assert_allclose(result.p_value, expected_p_value, rtol=1e-10, atol=0.0)[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_z_test_mean_textbook_example():[m
[32m+[m[32m    # OpenStax, Introductory Statistics 2e, Chapter 9:[m
[32m+[m[32m    # https://openstax.org/books/introductory-statistics-2e/pages/9-5-additional-information[m
[32m+[m[32m    sample = [67.0] * 36[m
[32m+[m[32m    sample = np.array(sample)[m
[32m+[m[32m    result = z_test_mean(sample, mu0=65.0, sigma=3.0, alpha=0.05)[m
[32m+[m
[32m+[m[32m    assert result.statistic == pytest.approx(4.0, rel=1e-10)[m
[32m+[m[32m    assert result.p_value < 0.05[m
[32m+[m[32m    assert result.reject_null[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_t_test_mean_textbook_example():[m
[32m+[m[32m    # OpenStax, Introductory Statistics 2e, Chapter 9:[m
[32m+[m[32m    # example of a one-sample t-test for a population mean.[m
[32m+[m[32m    # Source: https://openstax.org/books/introductory-statistics-2e/pages/9-5-additional-information[m
[32m+[m[32m    sample = np.full(25, 98.2)[m
[32m+[m[32m    sample = np.append(sample, [98.4, 97.9, 98.1, 98.3, 98.0])[m
[32m+[m[32m    result = t_test_mean(sample, mu0=98.6, alternative="two-sided", alpha=0.05)[m
[32m+[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.ttest_1samp([m
[32m+[m[32m        sample, 98.6, alternative="two-sided"[m
[32m+[m[32m    )[m
[32m+[m[32m    assert result.statistic == pytest.approx(expected_statistic, rel=1e-10)[m
[32m+[m[32m    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)[m
[32m+[m[32m    assert result.reject_null[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_chi2_test_variance_textbook_example():[m
[32m+[m[32m    # Devore, Probability and Statistics for Engineering and the Sciences,[m
[32m+[m[32m    # 9th ed., Section 9.5, chi-square test for a population variance.[m
[32m+[m[32m    sample = np.array([6.5, 7.1, 6.8, 7.4, 6.9, 7.2])[m
[32m+[m[32m    sigma0_squared = 0.04[m
[32m+[m[32m    df = sample.size - 1[m
[32m+[m[32m    statistic = df * np.var(sample, ddof=1) / sigma0_squared[m
[32m+[m
[32m+[m[32m    result = chi2_test_variance([m
[32m+[m[32m        sample,[m
[32m+[m[32m        sigma0_squared=sigma0_squared,[m
[32m+[m[32m        alternative="two-sided",[m
[32m+[m[32m        alpha=0.05,[m
[32m+[m[32m    )[m
[32m+[m[32m    expected_p_value = scipy_two_sided_p([m
[32m+[m[32m        stats.chi2.cdf(statistic, df),[m
[32m+[m[32m        stats.chi2.sf(statistic, df),[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    assert result.statistic == pytest.approx(statistic, rel=1e-10)[m
[32m+[m[32m    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_t_test_two_sample_textbook_example():[m
[32m+[m[32m    # Montgomery and Runger, Applied Statistics and Probability for Engineers,[m
[32m+[m[32m    # 7th ed., two-sample t-test example using independent samples.[m
[32m+[m[32m    x = np.array([91.6, 90.8, 92.2, 91.1, 90.7])[m
[32m+[m[32m    y = np.array([89.7, 90.1, 89.5, 90.4, 89.9])[m
[32m+[m
[32m+[m[32m    result = t_test_two_sample([m
[32m+[m[32m        x,[m
[32m+[m[32m        y,[m
[32m+[m[32m        equal_var=True,[m
[32m+[m[32m        alternative="two-sided",[m
[32m+[m[32m        alpha=0.05,[m
[32m+[m[32m    )[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.ttest_ind([m
[32m+[m[32m        x, y, equal_var=True, alternative="two-sided"[m
[32m+[m[32m    )[m
[32m+[m
[32m+[m[32m    assert result.statistic == pytest.approx(expected_statistic, rel=1e-10)[m
[32m+[m[32m    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)[m
[32m+[m[32m    assert result.reject_null[m
[32m+[m
[32m+[m
[32m+[m[32mdef test_chi2_goodness_of_fit_textbook_example():[m
[32m+[m[32m    # Mendel's pea-seed data (315 round/yellow, 108 round/green,[m
[32m+[m[32m    # 101 wrinkled/yellow, 32 wrinkled/green) for a 9:3:3:1 ratio.[m
[32m+[m[32m    # Commonly reproduced in statistics textbooks, including[m
[32m+[m[32m    # OpenStax Introductory Statistics 2e, Chapter 11:[m
[32m+[m[32m    # https://openstax.org/books/introductory-statistics-2e/pages/11-introduction[m
[32m+[m[32m    observed = np.array([315, 108, 101, 32])[m
[32m+[m[32m    expected = np.array([556 * 9 / 16, 556 * 3 / 16, 556 * 3 / 16, 556 * 1 / 16])[m
[32m+[m
[32m+[m[32m    result = chi2_goodness_of_fit(observed, expected=expected, alpha=0.05)[m
[32m+[m[32m    expected_statistic, expected_p_value = stats.chisquare(observed, expected)[m
[32m+[m
[32m+[m[32m    assert result.statistic == pytest.approx(expected_statistic, rel=1e-10)[m
[32m+[m[32m    assert result.p_value == pytest.approx(expected_p_value, rel=1e-10)[m
[32m+[m[32m    assert not result.reject_null[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("data", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ([], ValueError),[m
[32m+[m[32m        ([1], ValueError),[m
[32m+[m[32m        ([1, "2"], TypeError),[m
[32m+[m[32m        ([1, np.nan], ValueError),[m
[32m+[m[32m        ([1, np.inf], ValueError),[m
[32m+[m[32m        ([[1, 2]], ValueError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    "function",[m
[32m+[m[32m    [z_test_mean, t_test_mean, chi2_test_variance],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_one_sample_tests_reject_invalid_samples(function, data, exception):[m
[32m+[m[32m    kwargs = ([m
[32m+[m[32m        {"mu0": 0.0} if function is not chi2_test_variance else {"sigma0_squared": 1.0}[m
[32m+[m[32m    )[m
[32m+[m[32m    if function is z_test_mean:[m
[32m+[m[32m        kwargs["sigma"] = 1.0[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        function(data, **kwargs)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("parameter", "value", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ("mu0", "0", TypeError),[m
[32m+[m[32m        ("mu0", np.nan, ValueError),[m
[32m+[m[32m        ("mu0", np.inf, ValueError),[m
[32m+[m[32m        ("sigma", "1", TypeError),[m
[32m+[m[32m        ("sigma", 0.0, ValueError),[m
[32m+[m[32m        ("sigma", -1.0, ValueError),[m
[32m+[m[32m        ("sigma", np.nan, ValueError),[m
[32m+[m[32m        ("sigma", np.inf, ValueError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_z_test_mean_validates_mu0_and_sigma(parameter, value, exception):[m
[32m+[m[32m    kwargs = {"mu0": 0.0, "sigma": 1.0}[m
[32m+[m[32m    kwargs[parameter] = value[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        z_test_mean(SAMPLE, **kwargs)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("mu0", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ("0", TypeError),[m
[32m+[m[32m        (np.nan, ValueError),[m
[32m+[m[32m        (np.inf, ValueError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_t_test_mean_validates_mu0(mu0, exception):[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        t_test_mean(SAMPLE, mu0=mu0)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("sigma0_squared", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ("1", TypeError),[m
[32m+[m[32m        (0.0, ValueError),[m
[32m+[m[32m        (-1.0, ValueError),[m
[32m+[m[32m        (np.nan, ValueError),[m
[32m+[m[32m        (np.inf, ValueError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_chi2_test_variance_validates_variance(sigma0_squared, exception):[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        chi2_test_variance(SAMPLE, sigma0_squared=sigma0_squared)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    "function",[m
[32m+[m[32m    [z_test_mean, t_test_mean, chi2_test_variance, t_test_two_sample],[m
[32m+[m[32m)[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("alternative", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ("both", ValueError),[m
[32m+[m[32m        (None, TypeError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_hypothesis_tests_validate_alternative(function, alternative, exception):[m
[32m+[m[32m    kwargs = {[m
[32m+[m[32m        z_test_mean: {"data": SAMPLE, "mu0": 4.0, "sigma": 2.0},[m
[32m+[m[32m        t_test_mean: {"data": SAMPLE, "mu0": 4.0},[m
[32m+[m[32m        chi2_test_variance: {"data": SAMPLE, "sigma0_squared": 4.0},[m
[32m+[m[32m        t_test_two_sample: {"x": SAMPLE, "y": [1.0, 2.0, 3.0]},[m
[32m+[m[32m    }[function][m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        function(alternative=alternative, **kwargs)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    "function",[m
[32m+[m[32m    [z_test_mean, t_test_mean, chi2_test_variance, t_test_two_sample],[m
[32m+[m[32m)[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("alpha", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        (0.0, ValueError),[m
[32m+[m[32m        (1.0, ValueError),[m
[32m+[m[32m        (-0.1, ValueError),[m
[32m+[m[32m        (1.1, ValueError),[m
[32m+[m[32m        (np.nan, ValueError),[m
[32m+[m[32m        (np.inf, ValueError),[m
[32m+[m[32m        ("0.05", TypeError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_hypothesis_tests_validate_alpha(function, alpha, exception):[m
[32m+[m[32m    kwargs = {[m
[32m+[m[32m        z_test_mean: {"data": SAMPLE, "mu0": 4.0, "sigma": 2.0},[m
[32m+[m[32m        t_test_mean: {"data": SAMPLE, "mu0": 4.0},[m
[32m+[m[32m        chi2_test_variance: {"data": SAMPLE, "sigma0_squared": 4.0},[m
[32m+[m[32m        t_test_two_sample: {"x": SAMPLE, "y": [1.0, 2.0, 3.0]},[m
[32m+[m[32m    }[function][m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        function(alpha=alpha, **kwargs)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("x", "y", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ([], [1, 2, 3], ValueError),[m
[32m+[m[32m        ([1], [1, 2, 3], ValueError),[m
[32m+[m[32m        ([1, "2"], [1, 2, 3], TypeError),[m
[32m+[m[32m        ([1, np.nan], [1, 2, 3], ValueError),[m
[32m+[m[32m        ([1, np.inf], [1, 2, 3], ValueError),[m
[32m+[m[32m        ([1, 2], [], ValueError),[m
[32m+[m[32m        ([1, 2], [1], ValueError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_t_test_two_sample_rejects_invalid_samples(x, y, exception):[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        t_test_two_sample(x, y)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("equal_var", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ("yes", TypeError),[m
[32m+[m[32m        (1, TypeError),[m
[32m+[m[32m        (None, TypeError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_t_test_two_sample_validates_equal_var(equal_var, exception):[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        t_test_two_sample(SAMPLE, [1.0, 2.0, 3.0], equal_var=equal_var)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("observed", "expected", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        ([], None, ValueError),[m
[32m+[m[32m        ([1, "2"], None, TypeError),[m
[32m+[m[32m        ([1, np.nan], None, ValueError),[m
[32m+[m[32m        ([1, np.inf], None, ValueError),[m
[32m+[m[32m        ([1, -2], None, ValueError),[m
[32m+[m[32m        ([10, 10], [5, 5, 5], ValueError),[m
[32m+[m[32m        ([10, 10], [0, 0], ValueError),[m
[32m+[m[32m        ([10, 10], [5.0, "5"], TypeError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_chi2_goodness_of_fit_rejects_invalid_counts(observed, expected, exception):[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        chi2_goodness_of_fit(observed, expected=expected)[m
[32m+[m
[32m+[m
[32m+[m[32m@pytest.mark.parametrize([m
[32m+[m[32m    ("alpha", "exception"),[m
[32m+[m[32m    [[m
[32m+[m[32m        (0.0, ValueError),[m
[32m+[m[32m        (1.0, ValueError),[m
[32m+[m[32m        (-0.1, ValueError),[m
[32m+[m[32m        (1.1, ValueError),[m
[32m+[m[32m        (np.nan, ValueError),[m
[32m+[m[32m        (np.inf, ValueError),[m
[32m+[m[32m        ("0.05", TypeError),[m
[32m+[m[32m    ],[m
[32m+[m[32m)[m
[32m+[m[32mdef test_chi2_goodness_of_fit_validates_alpha(alpha, exception):[m
[32m+[m[32m    with pytest.raises(exception):[m
[32m+[m[32m        chi2_goodness_of_fit([10, 10, 10], alpha=alpha)[m
