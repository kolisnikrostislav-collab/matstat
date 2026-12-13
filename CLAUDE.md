# CLAUDE.md: instructions for the coding agent

This file is read by the coding agent at the start of every session. Follow it.

## Project

statistics-python is a Python library for mathematical statistics. Every computation returns a result object with a step-by-step log of intermediate calculations.

The authoritative specification is `SPEC.md`. Read it before writing or changing any code. If a task conflicts with `SPEC.md`, stop and report the conflict. Do not change the spec or the public API on your own.

## Rules

1. Implement only what `SPEC.md` describes. Do not add public functions, parameters, or modules that are not in the spec.
2. Every public function validates its inputs using helpers from `core/validation.py`. Raise `TypeError` for wrong types and `ValueError` for invalid values. Error messages name the parameter and show the received value.
3. Every computation returns a `Result` subclass with a non-empty `StepLog`. The value of the last step must equal the result's value.
4. Record steps at the point where each quantity is computed. Do not reconstruct steps after the fact.
5. Use numpy for arrays. Use scipy.stats for distribution functions and quantiles. Do not reimplement functions that scipy already provides.
6. Docstrings: NumPy style for all public classes, methods, and functions, with Parameters, Returns, Raises, and at least one Examples section. The examples must be runnable doctests. Private helpers get a one-line docstring.
7. Style: PEP 8. Type hints on all public signatures. Run `ruff check` and `ruff format` before finishing.
8. Language: all code, identifiers, comments, docstrings, and printed output are in English.
9. No randomness, no global state, and no `print()` calls in library code. Output goes through `Result.show()` or `to_markdown()`.
10. Do not edit files in `tests/` to make a failing test pass. If a test looks wrong, report it and explain why.
11. Do not write expected numbers in tests unless they are verified against scipy.stats or a textbook example. Cite the source in the test.

## Commands

- Install for development: `pip install -e ".[dev]"`
- Tests: `pytest`
- Doctests: `pytest --doctest-modules statistics_python`
- Lint and format check: `ruff check . && ruff format --check .`

## Workflow

- Work on one module per session. Keep changes small enough to review.
- When you finish, summarize what changed and list the requirement IDs from `SPEC.md` (FR-xx, NFR-xx) that the change covers.
- Commit messages use the format `<module>: <short description>`, for example `hypothesis: add t_test_mean`.
