# statistics-python: Specification

**Status:** FINAL v1.2, approved by both team members.
**Revision:** v1.2 uses the public UCI dataset 519 in the notebook (section 11, item 6). v1.1 records tuple-valued step results and the public validator names.
**Course:** Special Programming Languages
**Topic:** Library for solving mathematical statistics problems with step-by-step display of intermediate calculations
**Team:** Member A: Rostyslav. Member B: Yaroslav.

---

## 1. Purpose

statistics-python is a Python library for solving typical problems of mathematical statistics. Every public function returns a result object that contains the numerical answer together with an ordered log of intermediate steps: formula, substitution of values, and intermediate results. The log makes each calculation transparent and checkable by hand.

## 2. Scope

### 2.1 In scope

- Descriptive statistics of a one-dimensional sample.
- Point estimates and confidence intervals for the mean, variance, and proportion.
- Hypothesis tests for the mean, the variance, and goodness of fit.
- Step tracing and printing of all calculations.
- Validation of all inputs.
- Basic plots of confidence intervals and test decision regions.

### 2.2 Out of scope

- Regression, ANOVA, multivariate analysis, Bayesian methods, time series.
- Random data generation and simulation.
- Graphical user interface.
- Missing-value handling.

## 3. Target users and example

The target user is a student or analyst who needs a worked solution, not only a final number.

```python
from statistics_python.hypothesis import t_test_mean

sample = [5.1, 4.9, 5.4, 5.6, 5.0, 5.3, 5.2, 4.8]
result = t_test_mean(sample, mu0=5.0, alternative="two-sided", alpha=0.05)

print(result.statistic)  # final test statistic
print(result.reject_null)  # decision
result.show()  # full step-by-step calculation
```

## 4. Requirements

### 4.1 Functional requirements

| ID | Requirement | Priority |
|----|-------------|----------|
| FR-01 | Descriptive statistics: mean, median, mode, sample variance, sample standard deviation, quartiles, interquartile range. | Must |
| FR-02 | Point estimates: sample mean, sample variance, sample proportion. | Must |
| FR-03 | Confidence intervals for the mean (t-based when sigma is unknown, z-based when sigma is known), for the variance (chi-square based), and for a proportion (Wilson and Wald methods). | Must for mean and variance; Should for proportion |
| FR-04 | Hypothesis tests: one-sample z-test for the mean (sigma known), one-sample t-test for the mean, chi-square test for the variance. | Must |
| FR-05 | Hypothesis tests: two-sample t-test (Welch and pooled variants), chi-square goodness-of-fit test. | Should |
| FR-06 | Every hypothesis test accepts `alternative` in {"two-sided", "less", "greater"} and `alpha` in (0, 1), default 0.05. It returns the statistic, the p-value, the critical value(s), the decision, and a one-sentence conclusion. | Must |
| FR-07 | Every result object contains an ordered log of steps. Each step has a title, a formula, a substitution, a value, and an optional note. | Must |
| FR-08 | `show()` prints the steps in readable form. `to_markdown()` returns the same content as Markdown. | Must (show), Should (to_markdown) |
| FR-09 | Critical values and tail probabilities for the normal, Student t, and chi-square distributions. | Should |
| FR-10 | Plots: a confidence interval, and a test statistic against its reference distribution with the rejection region shaded. | Could |

### 4.2 Non-functional requirements

| ID | Requirement |
|----|-------------|
| NFR-01 | Input validation: every public function checks its inputs. Wrong types raise `TypeError`. Invalid values (empty sample, non-finite numbers, n < 2 for variance, alpha outside (0, 1), negative sigma, successes greater than n) raise `ValueError`. |
| NFR-02 | Numerical correctness: every statistic, interval bound, and p-value matches the corresponding `scipy.stats` result within relative tolerance 1e-10 in the tests. |
| NFR-03 | Documentation: every public class, method, and function has a complete NumPy-style docstring with Parameters, Returns, Raises, and at least one Examples section. Private helpers have a one-line docstring. All examples run as doctests. |
| NFR-04 | Style: PEP 8, checked with `ruff`. Type hints on all public signatures. |
| NFR-05 | Python 3.10 or newer. Runtime dependencies: numpy, scipy, matplotlib. |
| NFR-06 | Tests: pytest. Line coverage of the package at least 85%. |
| NFR-07 | Language: all code, identifiers, docstrings, comments, and printed output are in English. |
| NFR-08 | Determinism: the library uses no randomness and no global state. |

## 5. Architecture

### 5.1 Package layout

```
statistics-python/
├── LICENSE
├── README.md
├── SPEC.md
├── CLAUDE.md
├── pyproject.toml
├── statistics_python/
│   ├── __init__.py          # public API re-exports, __version__
│   ├── core/
│   │   ├── __init__.py
│   │   ├── steps.py         # Step, StepLog
│   │   ├── results.py       # Result, ConfidenceInterval, TestResult
│   │   └── validation.py    # input checks, @validated decorator
│   ├── descriptive.py       # FR-01
│   ├── estimation.py        # FR-02, FR-03
│   ├── hypothesis.py        # FR-04, FR-05, FR-06
│   ├── distributions.py     # FR-09
│   └── visualization.py     # FR-10
├── tests/
│   ├── test_steps.py
│   ├── test_validation.py
│   ├── test_descriptive.py
│   ├── test_estimation.py
│   ├── test_hypothesis.py
│   ├── test_distributions.py
│   └── test_visualization.py
├── examples/
│   └── control_example.ipynb
└── docs/
```

The package is named `statistics_python` rather than `statistics` so that it does not shadow the standard library module `statistics`.

### 5.2 Module responsibilities

| Module | Responsibility | Owner |
|--------|----------------|-------|
| `core/steps.py` | Step record and StepLog container with text and Markdown rendering. | Member B |
| `core/results.py` | Result hierarchy: base Result, ConfidenceInterval, TestResult. | Member B |
| `core/validation.py` | Reusable checks for arrays, alpha, confidence, alternative, counts. | Member B |
| `descriptive.py` | Descriptive statistics with step logs. | Member A |
| `estimation.py` | Point estimates and confidence intervals. | Member A |
| `hypothesis.py` | Statistical tests and decision logic. | Member A |
| `distributions.py` | Critical values and tail probabilities via scipy.stats. | Member B |
| `visualization.py` | Matplotlib plots of intervals and rejection regions. | Member B |

### 5.3 Design principles

- **OOP for results.** Results are immutable objects that carry the value and the step log. The `Result` hierarchy is the only place where presentation is defined.
- **Functional style for computation.** Computational functions are pure: the same inputs always give the same output, and nothing is printed or stored globally.
- **Validation first.** Public functions call the checks in `core/validation.py` before any computation. The `@validated` decorator attaches a declared set of checks to a public function, so the checks are visible in the signature.
- **Steps are part of the computation.** A function does not compute a value and then reconstruct the steps afterwards. Each step is recorded at the point where the quantity is computed.

### 5.4 Core contracts

```python
@dataclass(frozen=True)
class Step:
    title: str  # e.g. "Sample mean"
    formula: str | None  # e.g. "x̄ = (1/n) Σ xᵢ"
    substitution: str | None  # e.g. "(1/8) · (5.1 + 4.9 + ... + 4.8)"
    value: float | str | tuple[float, ...] | None  # intermediate result
    note: str | None = None


class StepLog:
    def add(
        self, title: str, *, formula=None, substitution=None, value=None, note=None
    ) -> None: ...
    def __iter__(self) -> Iterator[Step]: ...
    def __len__(self) -> int: ...
    def to_text(self) -> str: ...
    def to_markdown(self) -> str: ...


@dataclass(frozen=True)
class Result:
    name: str
    value: float | tuple[float, ...]
    steps: StepLog

    def show(self) -> None: ...


@dataclass(frozen=True)
class ConfidenceInterval(Result):
    lower: float
    upper: float
    confidence: float


@dataclass(frozen=True)
class TestResult(Result):
    statistic: float
    p_value: float | None
    critical_values: tuple[float, ...]
    alpha: float
    alternative: str
    reject_null: bool
    conclusion: str
```

For `TestResult`, `value` equals `statistic`. For `ConfidenceInterval`, `value` is the point estimate.

The public validation helpers in `statistics_python.core.validation` are
`as_1d_float_array`, `validate_alpha`, `validate_confidence`,
`validate_alternative`, `validate_sample_size`, `validate_counts`, and
`validated`. The `validate_*` prefix is the naming convention for validator
functions.

### 5.5 Public API

The signatures below are the contract. Any change requires an update to this section and approval by both members.

**`descriptive`** (Member A)

- `mean(data) -> Result`
- `median(data) -> Result`
- `mode(data) -> Result`
- `variance(data, ddof=1) -> Result`
- `std(data, ddof=1) -> Result`
- `quartiles(data) -> Result`
- `iqr(data) -> Result`
- `describe(data) -> Result` (combines the above into one log)

**`estimation`** (Member A)

- `proportion_estimate(successes, n) -> Result`
- `mean_ci(data, confidence=0.95, sigma=None) -> ConfidenceInterval`
- `variance_ci(data, confidence=0.95) -> ConfidenceInterval`
- `proportion_ci(successes, n, confidence=0.95, method="wilson") -> ConfidenceInterval`, where `method` is "wilson" or "wald"

**`hypothesis`** (Member A)

- `z_test_mean(data, mu0, sigma, alternative="two-sided", alpha=0.05) -> TestResult`
- `t_test_mean(data, mu0, alternative="two-sided", alpha=0.05) -> TestResult`
- `chi2_test_variance(data, sigma0_squared, alternative="two-sided", alpha=0.05) -> TestResult`
- `t_test_two_sample(x, y, equal_var=False, alternative="two-sided", alpha=0.05) -> TestResult`
- `chi2_goodness_of_fit(observed, expected=None, alpha=0.05) -> TestResult`, where `expected` defaults to equal expected counts

**`distributions`** (Member B)

- `critical_value(distribution, alpha, alternative="two-sided", df=None) -> Result`, where `distribution` is "normal", "t", or "chi2"
- `tail_probability(distribution, x, alternative="two-sided", df=None) -> Result`

**`visualization`** (Member B)

- `plot_confidence_interval(ci, ax=None) -> matplotlib.axes.Axes`
- `plot_test_region(result, distribution, df=None, ax=None) -> matplotlib.axes.Axes`

### 5.6 Behavior conventions

- Variance and standard deviation use `ddof=1` (sample estimates) by default.
- `mode` returns a sorted tuple of all values with the maximal frequency, so multimodal samples are allowed.
- Quartiles use linear interpolation (the NumPy default). The method is stated in the step log.
- Two-sided p-values are computed as twice the smaller tail probability, capped at 1.
- The decision rule is: reject H0 if p-value < alpha. Tests check that the p-value rule and the critical-value rule give the same decision.
- Every step log states the formula used, so a reader can reproduce the calculation without the library.

## 6. Validation and error handling

- Wrong types raise `TypeError`. Invalid values raise `ValueError`.
- Error messages name the parameter and show the received value, for example: `ValueError: alpha must be in (0, 1), got 1.5`.
- The library does not print warnings or call `print()`. All output goes through `Result.show()` or `to_markdown()`.

## 7. Testing and verification

- **Cross-check with scipy.** Each statistic, interval bound, and p-value is compared with the corresponding `scipy.stats` result (NFR-02).
- **Textbook examples.** Each hypothesis test has at least one example whose answer is taken from a textbook or from the course lecture notes. The source is cited in the test.
- **Step consistency.** Every result has at least one step, and the value of the last step equals the result's value.
- **Invalid input.** Each public function has parametrized tests for every validation rule.
- **Doctests.** `pytest --doctest-modules` runs all examples in docstrings.
- **Notebook.** `examples/control_example.ipynb` runs from top to bottom without errors on the chosen real dataset.

## 8. Development process

The project follows Spec-driven development.

1. Update this spec for the feature.
2. Write a prompt for the coding agent that references the spec section and the requirement IDs.
3. The agent generates code and tests. Each iteration is logged in the report.
4. Run tests, ruff, and doctests. Fix problems by sending the errors back to the agent as a new prompt. Log the prompt.
5. Open a pull request. The other member reviews it before merge.

Build order:

1. `core/` (steps, results, validation): Member B.
2. `descriptive.py` and `estimation.py`: Member A. Member A writes tests and refines the spec while `core/` is in progress.
3. `hypothesis.py`: Member A.
4. `distributions.py` and `visualization.py`: Member B.
5. README, documentation, notebook, LICENSE: both members.

Any change to this spec is agreed by both members.

## 9. Work distribution

Member A is Rostyslav. Member B is Yaroslav.

| Area | Member A (computation core) | Member B (infrastructure and presentation) |
|------|-----------------------------|--------------------------------------------|
| Code | descriptive, estimation, hypothesis | core, distributions, visualization |
| Tests | tests for the modules above | tests for core, validation, and plots |
| Docs | docstrings for the modules above | docstring checks, README structure |
| Shared | spec, architecture, notebook, report | spec, architecture, notebook, report |

Both members review each other's pull requests. Both members keep their own prompt logs.

## 10. Dependencies and tooling

- Python 3.10 or newer.
- Runtime: numpy, scipy, matplotlib.
- Development: pytest, ruff, jupyter, build.
- Packaging: `pyproject.toml`, version 0.1.0.
- License: MIT (see section 11).

## 11. Decisions

1. Default significance level is `alpha=0.05`. It is a default argument of each test function, not a module-level setting.
2. `variance` and `std` use `ddof=1` by default.
3. Quartiles use linear interpolation (NumPy standard method).
4. The default proportion interval is the Wilson method.
5. The library accepts pandas Series as input in addition to lists and NumPy arrays.
6. The notebook uses the public dataset "Heart Failure Clinical Records" (UCI Machine Learning Repository, ID 519, DOI 10.24432/C5Z89R, licensed under CC BY 4.0), containing 299 patient records, 12 clinical features, a binary target (DEATH_EVENT), and no missing values. The source, the original study, and the collection description are given in the notebook and the README. Simulated or randomly generated data is not used.
7. License: MIT.

## 12. Acceptance criteria

- All Must requirements are implemented.
- `pytest` passes with coverage of at least 85%.
- `ruff check` and `ruff format --check` pass.
- Doctests pass.
- The notebook runs from top to bottom without errors.
- `pip install .` installs the package and `import statistics_python` works.
- README starts with the course header and its content is in English.
