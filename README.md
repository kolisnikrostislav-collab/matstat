# Special Programming Languages
## Mathematical Statistics Python Package
### Team: Rostyslav and Yaroslav

---

## Overview

`statistics-python` is a Python package for mathematical statistics problems.
Every public computation returns an immutable result object containing the
numerical answer and an ordered, step-by-step calculation log.

The package supports:

- Descriptive statistics and point estimates
- Confidence intervals for means, variances, and proportions
- Hypothesis tests for means and variances
- Two-sample tests and chi-square goodness-of-fit tests
- Input validation and reproducible SciPy-based calculations

## Requirements

- Python 3.10 or newer
- NumPy
- SciPy
- Matplotlib

## Installation

Install the package from the project root:

```bash
pip install .
```

For development, including pytest and Ruff:

```bash
pip install -e ".[dev]"
```

## Usage

### Descriptive statistics

```python
from statistics_python.descriptive import mean, describe

sample = [5.1, 4.9, 5.4, 5.6, 5.0, 5.3, 5.2, 4.8]

mean_result = mean(sample)
print(mean_result.value)

description = describe(sample)
description.show()
```

### Confidence intervals

```python
from statistics_python.estimation import mean_ci, variance_ci

sample = [5.1, 4.9, 5.4, 5.6, 5.0, 5.3, 5.2, 4.8]

mean_interval = mean_ci(sample, confidence=0.95)
print(mean_interval.lower, mean_interval.upper)

variance_interval = variance_ci(sample, confidence=0.95)
variance_interval.show()
```

### Hypothesis tests

```python
from statistics_python.hypothesis import (
    t_test_mean,
    z_test_mean,
)

sample = [5.1, 4.9, 5.4, 5.6, 5.0, 5.3, 5.2, 4.8]

z_result = z_test_mean(
    sample,
    mu0=5.0,
    sigma=0.4,
    alternative="two-sided",
    alpha=0.05,
)
t_result = t_test_mean(
    sample,
    mu0=5.0,
    alternative="two-sided",
    alpha=0.05,
)

print(z_result.statistic, z_result.p_value, z_result.reject_null)
print(t_result.conclusion)
t_result.show()
```

Two-sample and goodness-of-fit tests are also available:

```python
from statistics_python.hypothesis import (
    chi2_goodness_of_fit,
    t_test_two_sample,
)

first = [20.1, 21.3, 19.8, 22.0, 20.7]
second = [18.9, 19.5, 20.2, 17.8, 19.1, 20.4]

two_sample = t_test_two_sample(
    first,
    second,
    equal_var=False,
    alternative="two-sided",
    alpha=0.05,
)

goodness_of_fit = chi2_goodness_of_fit(
    observed=[18, 22, 20, 20, 25, 15],
    expected=[20, 20, 20, 20, 20, 20],
)

print(two_sample.reject_null)
print(goodness_of_fit.statistic, goodness_of_fit.p_value)
```

## Result objects

Descriptive and estimation functions return `Result` or
`ConfidenceInterval` objects. Hypothesis tests return `TestResult` objects
with these fields:

- `statistic`
- `p_value`
- `critical_values`
- `alpha`
- `alternative`
- `reject_null`
- `conclusion`
- `steps`

Use `result.show()` to print the calculation, or
`result.to_markdown()` to obtain its Markdown representation.

```python
from statistics_python.hypothesis import t_test_mean

result = t_test_mean([1, 2, 3], mu0=2.0)
print(result.reject_null)
print(result.to_markdown())
```

## Development

Run the test suite:

```bash
pytest
```

Run doctests:

```bash
pytest --doctest-modules statistics_python
```

Run style checks:

```bash
ruff check .
ruff format --check .
```

The detailed public API and numerical conventions are documented in
[SPEC.md](SPEC.md).
