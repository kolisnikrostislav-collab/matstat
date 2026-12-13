"""Tests for calculation result objects."""

import pytest

from statistics_python.core.results import (
    ConfidenceInterval,
    Result,
)
from statistics_python.core.results import TestResult as StatisticalTestResult
from statistics_python.core.steps import StepLog


def make_log(value):
    log = StepLog()
    log.add("Final value", formula="x", value=value)
    return log


def test_result_requires_nonempty_steps():
    with pytest.raises(ValueError, match="steps"):
        Result("Estimate", 2.0, StepLog())


def test_result_rejects_non_step_log():
    with pytest.raises(TypeError, match="steps"):
        Result("Estimate", 2.0, None)


def test_result_requires_last_step_to_match_value():
    with pytest.raises(ValueError, match="last step value"):
        Result("Estimate", 2.0, make_log(1.0))


def test_result_step_value_can_be_tuple():
    result = Result("Modes", (1.0, 2.0), make_log((1.0, 2.0)))

    assert result.value == tuple(result.steps)[-1].value


def test_result_is_frozen_and_uses_a_snapshot_of_steps():
    log = make_log(2.0)
    result = Result("Estimate", 2.0, log)

    with pytest.raises(AttributeError):
        result.value = 3.0
    with pytest.raises(TypeError, match="immutable"):
        result.steps.add("Extra", value=4.0)
    log.add("Later", value=5.0)
    assert len(result.steps) == 1


def test_result_show_prints_summary_and_log(capsys):
    Result("Estimate", 2.0, make_log(2.0)).show()

    assert capsys.readouterr().out == (
        "Estimate: 2.0\n\nFinal value\nFormula: x\nValue: 2.0\n"
    )


def test_result_markdown_contains_summary_and_steps():
    markdown = Result("Estimate", 2.0, make_log(2.0)).to_markdown()

    assert "# Estimate" in markdown
    assert "**Value:** 2.0" in markdown
    assert "### Final value" in markdown


def test_confidence_interval_accepts_valid_bounds():
    interval = ConfidenceInterval("Mean", 2.0, make_log(2.0), 1.0, 3.0, 0.95)

    assert (interval.lower, interval.upper) == (1.0, 3.0)
    assert interval.confidence == 0.95


def test_confidence_interval_rejects_reversed_bounds():
    with pytest.raises(ValueError, match="lower"):
        ConfidenceInterval("Mean", 2.0, make_log(2.0), 3.0, 1.0, 0.95)


def test_confidence_interval_rejects_invalid_confidence():
    with pytest.raises(ValueError, match="confidence"):
        ConfidenceInterval("Mean", 2.0, make_log(2.0), 1.0, 3.0, 1.0)


def test_confidence_interval_rejects_non_numeric_bounds():
    with pytest.raises(TypeError, match="lower"):
        ConfidenceInterval("Mean", 2.0, make_log(2.0), "1", 3.0, 0.95)


def test_test_result_accepts_valid_fields():
    result = StatisticalTestResult(
        "Test",
        0.0,
        make_log(0.0),
        0.0,
        0.5,
        (1.0,),
        0.05,
        "two-sided",
        False,
        "The null hypothesis is not rejected.",
    )

    assert result.statistic == result.value
    assert result.p_value == 0.5


def test_test_result_accepts_missing_p_value():
    result = StatisticalTestResult(
        "Test",
        0.0,
        make_log(0.0),
        0.0,
        None,
        (),
        0.05,
        "less",
        True,
        "The null hypothesis is rejected.",
    )

    assert result.p_value is None
    assert result.critical_values == ()


def test_test_result_rejects_invalid_critical_values():
    with pytest.raises(TypeError, match="critical_values"):
        StatisticalTestResult(
            "Test",
            0.0,
            make_log(0.0),
            0.0,
            0.5,
            [1.0],
            0.05,
            "two-sided",
            False,
            "The null hypothesis is not rejected.",
        )


def test_test_result_rejects_non_boolean_decision():
    with pytest.raises(TypeError, match="reject_null"):
        StatisticalTestResult(
            "Test",
            0.0,
            make_log(0.0),
            0.0,
            0.5,
            (),
            0.05,
            "two-sided",
            0,
            "The null hypothesis is not rejected.",
        )


def test_test_result_rejects_empty_conclusion():
    with pytest.raises(ValueError, match="conclusion"):
        StatisticalTestResult(
            "Test",
            0.0,
            make_log(0.0),
            0.0,
            0.5,
            (),
            0.05,
            "two-sided",
            False,
            " ",
        )


def test_test_result_rejects_statistic_that_differs_from_value():
    with pytest.raises(ValueError, match="statistic"):
        StatisticalTestResult(
            "Test",
            1.0,
            make_log(1.0),
            0.0,
            0.5,
            (1.0,),
            0.05,
            "two-sided",
            False,
            "The null hypothesis is not rejected.",
        )


def test_test_result_rejects_out_of_range_p_value():
    with pytest.raises(ValueError, match="p_value"):
        StatisticalTestResult(
            "Test",
            0.0,
            make_log(0.0),
            0.0,
            1.5,
            (1.0,),
            0.05,
            "two-sided",
            False,
            "The null hypothesis is not rejected.",
        )
