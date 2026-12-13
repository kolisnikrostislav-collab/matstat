"""Immutable result types for calculations, intervals, and hypothesis tests."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real

from statistics_python.core.steps import StepLog
from statistics_python.core.validation import (
    validate_alpha,
    validate_alternative,
    validate_confidence,
)


@dataclass(frozen=True)
class Result:
    """Represent the value and calculation log of a statistical result.

    Parameters
    ----------
    name : str
        Name of the calculation.
    value : float or tuple of float
        Final calculation value.
    steps : StepLog
        Non-empty ordered log whose final step value matches ``value``.

    Returns
    -------
    Result
        An immutable result object.

    Raises
    ------
    TypeError
        If a field has an unsupported type.
    ValueError
        If the name is empty, the value is invalid, or the step log is empty
        or inconsistent with the result value.

    Examples
    --------
    >>> log = StepLog()
    >>> log.add("Sample mean", formula="Σxᵢ / n", value=3.0)
    >>> result = Result("Sample mean", 3.0, log)
    >>> result.value
    3.0
    """

    name: str
    value: float | tuple[float, ...]
    steps: StepLog

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a string, got {self.name!r}")
        if not self.name.strip():
            raise ValueError(f"name must not be empty, got {self.name!r}")

        _validate_result_value(self.value, "value")
        if not isinstance(self.steps, StepLog):
            raise TypeError(f"steps must be a StepLog, got {self.steps!r}")
        if not self.steps:
            raise ValueError(f"steps must not be empty, got {self.steps!r}")
        final_step_value = tuple(self.steps)[-1].value
        if final_step_value != self.value:
            raise ValueError(
                "last step value must equal result value; "
                f"got {final_step_value!r} and {self.value!r}"
            )
        object.__setattr__(self, "steps", self.steps._frozen_copy())

    def show(self) -> None:
        """Print the result and its calculation steps.

        Parameters
        ----------
        None

        Returns
        -------
        None
            The formatted result is written to standard output.

        Raises
        ------
        None

        Examples
        --------
        >>> log = StepLog()
        >>> log.add("Sample mean", formula="Σxᵢ / n", value=3.0)
        >>> Result("Sample mean", 3.0, log).show()
        Sample mean: 3.0
        <BLANKLINE>
        Sample mean
        Formula: Σxᵢ / n
        Value: 3.0
        """
        print(f"{self.name}: {self.value}\n\n{self.steps.to_text()}")

    def to_markdown(self) -> str:
        """Return the result and its calculation steps as Markdown.

        Parameters
        ----------
        None

        Returns
        -------
        str
            Markdown containing the result summary and all logged steps.

        Raises
        ------
        None

        Examples
        --------
        >>> log = StepLog()
        >>> log.add("Sample mean", formula="Σxᵢ / n", value=3.0)
        >>> Result("Sample mean", 3.0, log).to_markdown()
        '# Sample mean\\n\\n**Value:** 3.0\\n\\n### Sample mean\\n\\n- **Formula:** Σxᵢ / n\\n- **Value:** 3.0'
        """
        return f"# {self.name}\n\n**Value:** {self.value}\n\n{self.steps.to_markdown()}"


@dataclass(frozen=True)
class ConfidenceInterval(Result):
    """Represent a point estimate and its confidence interval.

    Parameters
    ----------
    name : str
        Name of the estimated quantity.
    value : float or tuple of float
        Point estimate; it must match the final logged step.
    steps : StepLog
        Non-empty ordered calculation log.
    lower : float
        Lower confidence bound.
    upper : float
        Upper confidence bound.
    confidence : float
        Confidence level in the open interval (0, 1).

    Returns
    -------
    ConfidenceInterval
        An immutable confidence interval result.

    Raises
    ------
    TypeError
        If a field has an unsupported type.
    ValueError
        If the bounds or confidence level are invalid.

    Examples
    --------
    >>> log = StepLog()
    >>> log.add("Estimate", formula="x̄", value=2.0)
    >>> interval = ConfidenceInterval("Mean", 2.0, log, 1.0, 3.0, 0.95)
    >>> (interval.lower, interval.upper)
    (1.0, 3.0)
    """

    lower: float
    upper: float
    confidence: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_result_value(self.lower, "lower")
        _validate_result_value(self.upper, "upper")
        if not isinstance(self.lower, Real) or isinstance(self.lower, bool):
            raise TypeError(f"lower must be a real number, got {self.lower!r}")
        if not isinstance(self.upper, Real) or isinstance(self.upper, bool):
            raise TypeError(f"upper must be a real number, got {self.upper!r}")
        if self.lower > self.upper:
            raise ValueError(
                f"lower must be less than or equal to upper; got "
                f"lower={self.lower!r}, upper={self.upper!r}"
            )
        validate_confidence(self.confidence)


@dataclass(frozen=True)
class TestResult(Result):
    """Represent the outcome and details of a statistical hypothesis test.

    Parameters
    ----------
    name : str
        Name of the hypothesis test.
    value : float or tuple of float
        Final test statistic; it must equal ``statistic``.
    steps : StepLog
        Non-empty ordered calculation log.
    statistic : float
        Observed test statistic.
    p_value : float or None
        P-value, if the test provides one.
    critical_values : tuple of float
        Critical value or values for the test.
    alpha : float
        Significance level in the open interval (0, 1).
    alternative : str
        Alternative hypothesis: ``"two-sided"``, ``"less"``, or ``"greater"``.
    reject_null : bool
        Whether the null hypothesis is rejected.
    conclusion : str
        One-sentence interpretation of the decision.

    Returns
    -------
    TestResult
        An immutable hypothesis test result.

    Raises
    ------
    TypeError
        If a field has an unsupported type.
    ValueError
        If a statistic, p-value, significance level, alternative, or conclusion
        is invalid.

    Examples
    --------
    >>> log = StepLog()
    >>> log.add("Test statistic", formula="t", value=0.0)
    >>> result = TestResult(
    ...     "One-sample t-test", 0.0, log, 0.0, 1.0, (2.0,), 0.05,
    ...     "two-sided", False, "The null hypothesis is not rejected."
    ... )
    >>> result.reject_null
    False
    """

    statistic: float
    p_value: float | None
    critical_values: tuple[float, ...]
    alpha: float
    alternative: str
    reject_null: bool
    conclusion: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_real_number(self.statistic, "statistic")
        if self.value != self.statistic:
            raise ValueError(
                "value must equal statistic; "
                f"got value={self.value!r}, statistic={self.statistic!r}"
            )
        if self.p_value is not None:
            _validate_real_number(self.p_value, "p_value")
            if not 0.0 <= self.p_value <= 1.0:
                raise ValueError(f"p_value must be in [0, 1], got {self.p_value!r}")
        if not isinstance(self.critical_values, tuple):
            raise TypeError(
                f"critical_values must be a tuple, got {self.critical_values!r}"
            )
        for value in self.critical_values:
            _validate_real_number(value, "critical_values")
        validate_alpha(self.alpha)
        validate_alternative(self.alternative)
        if not isinstance(self.reject_null, bool):
            raise TypeError(f"reject_null must be a bool, got {self.reject_null!r}")
        if not isinstance(self.conclusion, str):
            raise TypeError(f"conclusion must be a string, got {self.conclusion!r}")
        if not self.conclusion.strip():
            raise ValueError(f"conclusion must not be empty, got {self.conclusion!r}")


def _validate_result_value(value: object, parameter: str) -> None:
    """Validate a numeric scalar or tuple result value."""
    if isinstance(value, tuple):
        if not value:
            raise ValueError(f"{parameter} must not be empty, got {value!r}")
        for item in value:
            _validate_real_number(item, parameter)
        return
    _validate_real_number(value, parameter)


def _validate_real_number(value: object, parameter: str) -> None:
    """Validate one finite real number."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{parameter} must be a real number, got {value!r}")
    try:
        finite = isfinite(float(value))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{parameter} must be finite, got {value!r}")
