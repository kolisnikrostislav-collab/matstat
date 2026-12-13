"""Tests for calculation steps and step logs."""

import pytest

from statistics_python.core.steps import Step, StepLog


def test_step_is_immutable():
    step = Step("Mean", "x̄", "1 + 3", 2.0)

    with pytest.raises(AttributeError):
        step.value = 3.0


def test_step_rejects_empty_title():
    with pytest.raises(ValueError, match="title"):
        Step(" ", None, None, None)


def test_step_log_preserves_order_and_values():
    log = StepLog()
    log.add("First", formula="n", value=2.0)
    log.add("Second", formula="x̄", substitution="(1 + 3) / 2", value=2.0)

    assert [step.title for step in log] == ["First", "Second"]
    assert len(log) == 2


def test_step_log_text_and_markdown_render_the_same_fields():
    log = StepLog()
    log.add(
        "Sample mean",
        formula="x̄ = Σxᵢ / n",
        substitution="(2 + 4) / 2",
        value=3.0,
        note="Two observations",
    )

    text = log.to_text()
    markdown = log.to_markdown()
    for field in ("Sample mean", "x̄ = Σxᵢ / n", "(2 + 4) / 2", "3.0"):
        assert field in text
        assert field in markdown
