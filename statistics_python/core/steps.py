"""Step records and ordered calculation logs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class Step:
    """Represent one immutable step in a statistical calculation.

    Parameters
    ----------
    title : str
        Short description of the calculation.
    formula : str or None, default=None
        Formula used for the calculation.
    substitution : str or None, default=None
        Formula with the input values substituted.
    value : float, str, tuple of float, or None, default=None
        Intermediate or final value.
    note : str or None, default=None
        Optional clarification for the step.

    Returns
    -------
    Step
        A validated, immutable calculation step.

    Raises
    ------
    TypeError
        If a field has an unsupported type.
    ValueError
        If the title is empty or a numeric value is not finite.

    Examples
    --------
    >>> step = Step("Sample mean", "x̄ = Σxᵢ / n", "(2 + 4) / 2", 3.0)
    >>> step.value
    3.0
    """

    title: str
    formula: str | None = None
    substitution: str | None = None
    value: float | str | tuple[float, ...] | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError(f"title must be a string, got {self.title!r}")
        if not self.title.strip():
            raise ValueError(f"title must not be empty, got {self.title!r}")

        for parameter, value in (
            ("formula", self.formula),
            ("substitution", self.substitution),
            ("note", self.note),
        ):
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{parameter} must be a string or None, got {value!r}")

        _validate_step_value(self.value)


class StepLog:
    """Store and render an ordered sequence of calculation steps.

    Parameters
    ----------
    None

    Returns
    -------
    StepLog
        An initially empty, ordered log.

    Raises
    ------
    None

    Examples
    --------
    >>> log = StepLog()
    >>> log.add("Sample size", formula="n", value=3.0)
    >>> len(log)
    1
    """

    def __init__(self) -> None:
        """Create an empty step log.

        Parameters
        ----------
        None

        Returns
        -------
        None
            The constructor initializes an empty log.

        Raises
        ------
        None

        Examples
        --------
        >>> len(StepLog())
        0
        """
        self._steps: list[Step] = []
        self._frozen = False

    def add(
        self,
        title: str,
        *,
        formula: str | None = None,
        substitution: str | None = None,
        value: float | str | tuple[float, ...] | None = None,
        note: str | None = None,
    ) -> None:
        """Append a validated step to the log.

        Parameters
        ----------
        title : str
            Short description of the calculation.
        formula : str or None, default=None
            Formula used for the calculation.
        substitution : str or None, default=None
            Formula with the input values substituted.
        value : float, str, tuple of float, or None, default=None
            Intermediate or final value.
        note : str or None, default=None
            Optional clarification for the step.

        Returns
        -------
        None
            This method modifies the log in place.

        Raises
        ------
        TypeError
            If the log is frozen or a field has an unsupported type.
        ValueError
            If the title is empty or a numeric value is not finite.

        Examples
        --------
        >>> log = StepLog()
        >>> log.add("Sample size", formula="n", value=3.0)
        >>> len(log)
        1
        """
        if self._frozen:
            raise TypeError("cannot add a step to a result's immutable log")
        self._steps.append(
            Step(
                title=title,
                formula=formula,
                substitution=substitution,
                value=value,
                note=note,
            )
        )

    def __iter__(self) -> Iterator[Step]:
        """Iterate over the steps in insertion order.

        Parameters
        ----------
        None

        Returns
        -------
        Iterator[Step]
            An iterator over the logged steps.

        Raises
        ------
        None

        Examples
        --------
        >>> log = StepLog()
        >>> log.add("First", value=1.0)
        >>> [step.title for step in log]
        ['First']
        """
        return iter(tuple(self._steps))

    def __len__(self) -> int:
        """Return the number of steps in the log.

        Parameters
        ----------
        None

        Returns
        -------
        int
            Number of logged steps.

        Raises
        ------
        None

        Examples
        --------
        >>> len(StepLog())
        0
        """
        return len(self._steps)

    def to_text(self) -> str:
        """Render the log as readable plain text.

        Parameters
        ----------
        None

        Returns
        -------
        str
            The steps in insertion order, with absent optional fields omitted.

        Raises
        ------
        None

        Examples
        --------
        >>> log = StepLog()
        >>> log.add("Sample size", formula="n", value=3.0)
        >>> log.to_text()
        'Sample size\\nFormula: n\\nValue: 3.0'
        """
        return "\n\n".join(_format_step(step, markdown=False) for step in self)

    def to_markdown(self) -> str:
        """Render the log as Markdown.

        Parameters
        ----------
        None

        Returns
        -------
        str
            Markdown containing the same step information as :meth:`to_text`.

        Raises
        ------
        None

        Examples
        --------
        >>> log = StepLog()
        >>> log.add("Sample size", formula="n", value=3.0)
        >>> log.to_markdown()
        '### Sample size\\n\\n- **Formula:** n\\n- **Value:** 3.0'
        """
        return "\n\n".join(_format_step(step, markdown=True) for step in self)

    def _frozen_copy(self) -> StepLog:
        """Return a separate, immutable snapshot of this log."""
        snapshot = StepLog()
        snapshot._steps.extend(self._steps)
        snapshot._frozen = True
        return snapshot


def _validate_step_value(value: object) -> None:
    """Validate a step value against the supported scalar and tuple forms."""
    if value is None or isinstance(value, str):
        return
    if isinstance(value, Real) and not isinstance(value, bool):
        if not _is_finite_real(value):
            raise ValueError(f"value must be finite, got {value!r}")
        return
    if isinstance(value, tuple):
        if not value:
            raise ValueError(f"value tuple must not be empty, got {value!r}")
        for item in value:
            if not isinstance(item, Real) or isinstance(item, bool):
                raise TypeError(f"value tuple must contain real numbers, got {value!r}")
            if not _is_finite_real(item):
                raise ValueError(f"value tuple must be finite, got {value!r}")
        return
    raise TypeError(
        "value must be a real number, string, tuple of real numbers, or None, "
        f"got {value!r}"
    )


def _is_finite_real(value: Real) -> bool:
    """Check whether a real number can be represented as a finite float."""
    try:
        return isfinite(float(value))
    except OverflowError:
        return False


def _format_step(step: Step, *, markdown: bool) -> str:
    """Format one step as plain text or Markdown."""
    if markdown:
        lines = [f"### {step.title}", ""]
        fields = (
            ("Formula", step.formula),
            ("Substitution", step.substitution),
            ("Value", step.value),
            ("Note", step.note),
        )
        lines.extend(
            f"- **{label}:** {value}" for label, value in fields if value is not None
        )
        return "\n".join(lines).rstrip()

    lines = [step.title]
    fields = (
        ("Formula", step.formula),
        ("Substitution", step.substitution),
        ("Value", step.value),
        ("Note", step.note),
    )
    lines.extend(f"{label}: {value}" for label, value in fields if value is not None)
    return "\n".join(lines)
