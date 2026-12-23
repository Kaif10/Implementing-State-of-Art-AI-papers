"""Offline regression tests for code extraction and numerical grading."""
import importlib.util
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location("pot_review_scoring", Path(__file__).resolve().parents[1] / "program_of_thought.py")
pot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pot
spec.loader.exec_module(pot)


@pytest.mark.parametrize("pred,gold", [
    ("1e3", "1000"), ("$1,000.00", "1000"), (".5", "1/2"),
    ("-3", "-3.0"), ("25%", "25"), ("0.1", "1/10"),
])
def test_numeric_equivalence(pred, gold):
    assert pot.is_correct(pred, gold)


@pytest.mark.parametrize("pred,gold", [
    ("1001", "1000"), ("9007199254740993", "9007199254740992"),
    ("1,00", "100"), ("answer 42 or 43", "42"), ("1/0", "1"),
    ("nan", "0"), ("inf", "0"), ("", "0"), (None, "0"),
])
def test_incorrect_or_ambiguous_answers_are_rejected(pred, gold):
    assert not pot.is_correct(pred, gold)


def test_absolute_tolerance_is_explicit():
    assert pot.is_correct("1.001", "1", tol=0.001)
    assert not pot.is_correct("1001", "1000", tol=0.001)


@pytest.mark.parametrize("code,gold", [
    ("answer = 100 * 1.1", "110"), ("answer = 0.1 + 0.2", "0.3"),
    ("answer = 3 * 1.1", "3.3"), ("answer = 10 / 4", "2.5"),
])
def test_float_results_are_graded_with_a_small_tolerance(code, gold):
    pred, status = pot.execute_code(code)
    assert status == "ok" and pot.is_correct(pred, gold)


def test_default_tolerance_does_not_accept_near_misses():
    assert not pot.is_correct("110.01", "110")
    assert not pot.is_correct("17.999", "18")
    assert pot.is_correct("17.9999999999", "18")


def test_code_extraction_and_assignment_fallback():
    assert pot.extract_code("```python\nanswer = 42\n```") == "answer = 42"
    assert pot.last_assigned_name("first = 1\nresult = first + 2") == "result"
    assert pot.last_assigned_name("invalid =") is None


def test_execution_reports_computed_value_and_failure():
    assert pot.execute_code("answer = 6 * 7") == ("42", "ok")
    assert pot.execute_code("total = 2 + 3") == ("5", "ok")
    assert pot.execute_code("raise ValueError('fixture')") == (None, "error")
    assert pot.execute_code("pass") == (None, "no_answer_var")


def test_execution_timeout():
    assert pot.execute_code("while True: pass", timeout=0.5) == (None, "timeout")


@pytest.mark.parametrize("text,code", [
    ("```py\nanswer = 1\n```", "answer = 1"),
    ("```python3\nanswer = 1\n```", "answer = 1"),
    ("```Python\nanswer = 1\n```", "answer = 1"),
    ("```\nanswer = 1\n```", "answer = 1"),
    ("```python answer = 1```", "answer = 1"),
    ("```python\nx = 2\nanswer = x", "x = 2\nanswer = x"),        # closing fence cut off
    ("Sure:\n```python\nanswer = 1\n```\nDone.", "answer = 1"),
    ("```python\npython_version = 3\n```", "python_version = 3"),
    ("answer = 6 * 7", "answer = 6 * 7"),                         # no fences at all
])
def test_code_extraction_variants(text, code):
    assert pot.extract_code(text) == code


@pytest.mark.parametrize("text", ["The answer = 5 dollars", "I cannot solve this.", "```python\n```", ""])
def test_prose_is_not_treated_as_code(text):
    assert pot.extract_code(text) is None


def test_answer_survives_a_clean_exit():
    assert pot.execute_code("answer = 5\nimport sys; sys.exit(0)") == ("5", "ok")
    assert pot.execute_code("answer = 7\nprint('done')\nexit()") == ("7", "ok")
    assert pot.execute_code("answer = 7\nimport sys\nsys.exit(3)") == (None, "error")


def test_printed_number_is_the_fallback_answer():
    assert pot.execute_code("def solve():\n    return 42\nprint(solve())") == ("42", "ok")
    assert pot.execute_code("print('total:')\nprint(41)\nprint(42.5)") == ("42.5", "ok")
    # A numeric variable beats anything printed; a non-numeric one does not.
    assert pot.execute_code("print(1)\nanswer = 2") == ("2", "ok")
    assert pot.execute_code("label = 'eggs'\nprint(9)") == ("9", "ok")
    assert pot.execute_code("print('no numbers here')") == (None, "no_answer_var")


def test_child_process_is_isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("POT_TEST_SECRET", "s3cret")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shadow.py").write_text("answer = 1\n", encoding="utf-8")
    assert pot.execute_code("import os\nanswer = int('POT_TEST_SECRET' in os.environ)") == ("0", "ok")
    assert pot.execute_code("import os\nanswer = int('PATH' in os.environ)") == ("0", "ok")
    # Runs in an empty temp dir, not the current directory, and cannot import from either.
    assert pot.execute_code("import os\nanswer = int(os.path.exists('shadow.py'))") == ("0", "ok")
    assert pot.execute_code("import shadow") == (None, "error")
    assert pot.execute_code("import math\nanswer = math.floor(2.5)") == ("2", "ok")
    assert pot.execute_code("answer = input()") == (None, "error")       # stdin is closed


def test_runaway_output_is_killed():
    code = "while True:\n    print('x' * 10000)"
    assert pot.execute_code(code, timeout=20) == (None, "error")


def test_non_ascii_output_does_not_crash_the_child():
    assert pot.execute_code("print('\\u00a3 \\u2713')\nanswer = 3") == ("3", "ok")


@pytest.mark.parametrize("text,answer", [
    ("5 * 3 = 15. 23 - 15 = 8.\nThe answer is 8.", "8"),
    ("The answer is $1,234.50.", "1234.50"),
    ("The answer is not 5. The answer is **18**.", "18"),
    ("So she has 5 - 3 = 2 left", "2"),
    ("no digits here", None),
])
def test_cot_answer_extraction(text, answer):
    assert pot.extract_cot_answer(text) == answer
