"""Tests for public input validation."""

import numpy as np
import pytest

from statistics_python.core.validation import (
    as_1d_float_array,
    validate_alpha,
    validate_alternative,
    validate_confidence,
    validate_counts,
    validate_sample_size,
    validated,
)


def test_as_1d_float_array_converts_numeric_sequence():
    actual = as_1d_float_array([1, 2.5])

    assert actual.dtype == np.float64
    assert actual.tolist() == [1.0, 2.5]


@pytest.mark.parametrize("data", [[], np.array([])])
def test_as_1d_float_array_rejects_empty_input(data):
    with pytest.raises(ValueError, match="data"):
        as_1d_float_array(data)


@pytest.mark.parametrize(
    "data",
    [
        [1.0, np.nan],
        [1.0, np.inf],
        [-np.inf],
    ],
)
def test_as_1d_float_array_rejects_nonfinite_values(data):
    with pytest.raises(ValueError, match="data"):
        as_1d_float_array(data)


@pytest.mark.parametrize("data", [[[1, 2]], np.ones((2, 2))])
def test_as_1d_float_array_rejects_multidimensional_input(data):
    with pytest.raises(ValueError, match="data"):
        as_1d_float_array(data)


@pytest.mark.parametrize("data", ["1,2", [1, "2"], [True, False], [1 + 2j]])
def test_as_1d_float_array_rejects_nonreal_input(data):
    with pytest.raises(TypeError, match="data"):
        as_1d_float_array(data)


@pytest.mark.parametrize("data", [1.0, {"first": 1.0}])
def test_as_1d_float_array_rejects_scalar_and_mapping(data):
    with pytest.raises(TypeError, match="data"):
        as_1d_float_array(data)


def test_as_1d_float_array_rejects_datetime_input():
    with pytest.raises(TypeError, match="data"):
        as_1d_float_array(np.array(["2026-01-01"], dtype="datetime64[D]"))


def test_as_1d_float_array_names_the_actual_parameter():
    with pytest.raises(ValueError, match="sample"):
        as_1d_float_array([np.nan], parameter_name="sample")


@pytest.mark.parametrize("alpha", [0.0, 1.0, float("nan"), float("inf")])
def test_validate_alpha_rejects_invalid_values(alpha):
    with pytest.raises(ValueError, match="alpha"):
        validate_alpha(alpha)


def test_validate_alpha_rejects_wrong_type():
    with pytest.raises(TypeError, match="alpha"):
        validate_alpha("0.05")


def test_validate_confidence_accepts_valid_value():
    validate_confidence(0.95)


def test_validate_alternative_rejects_invalid_value():
    with pytest.raises(ValueError, match="alternative"):
        validate_alternative("both")


def test_validate_alternative_rejects_wrong_type():
    with pytest.raises(TypeError, match="alternative"):
        validate_alternative(None)


def test_validate_sample_size_checks_minimum_and_type():
    validate_sample_size(2, minimum=2)
    with pytest.raises(ValueError, match="sample_size"):
        validate_sample_size(1, minimum=2, parameter_name="sample_size")
    with pytest.raises(TypeError, match="n"):
        validate_sample_size(2.0)


def test_validate_sample_size_rejects_invalid_minimum_and_name():
    with pytest.raises(ValueError, match="minimum"):
        validate_sample_size(2, minimum=0)
    with pytest.raises(ValueError, match="parameter_name"):
        validate_sample_size(2, parameter_name=" ")


def test_validate_counts_checks_relationship_and_types():
    validate_counts(2, 5)
    with pytest.raises(ValueError, match="successes"):
        validate_counts(6, 5)
    with pytest.raises(TypeError, match="n"):
        validate_counts(2, 5.0)


@pytest.mark.parametrize(
    ("successes", "n", "parameter"),
    [(-1, 5, "successes"), (0, 0, "n")],
)
def test_validate_counts_rejects_negative_or_empty_counts(successes, n, parameter):
    with pytest.raises(ValueError, match=parameter):
        validate_counts(successes, n)


def test_validated_normalizes_arguments_before_call():
    @validated(data=as_1d_float_array)
    def sample_size(data):
        return data.size

    assert sample_size([1, 2, 3]) == 3


def test_validated_uses_the_decorated_parameter_name():
    @validated(sample=as_1d_float_array)
    def sample_size(sample):
        return sample.size

    with pytest.raises(ValueError, match="sample"):
        sample_size([np.nan])


def test_validated_rejects_unknown_parameter_name():
    with pytest.raises(ValueError, match="missing"):

        @validated(missing=validate_alpha)
        def sample_size(data):
            return data


def test_validated_rejects_non_callable_validator():
    with pytest.raises(TypeError, match="validator"):
        validated(data=1)
