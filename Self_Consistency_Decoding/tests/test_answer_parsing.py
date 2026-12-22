import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("self_consistency_parsing", Path(__file__).resolve().parents[1] / "answer_parsing.py")
parsing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parsing)


def test_equivalent_numbers_share_a_vote():
    assert {parsing.parse_arithmetic("The answer is " + x) for x in ["1000", "1,000.0", "1e3"]} == {"1000"}
    assert parsing.parse_arithmetic("The answer is 0.5.") == "1/2"
    assert parsing.parse_arithmetic("The answer is 1/2.") == "1/2"


def test_missing_and_invalid_answers_abstain():
    for text in ["no conclusion", "The answer is", "The answer is unknown", "The answer is 1/0"]:
        assert parsing.parse_arithmetic(text) is None
    assert parsing.parse_commonsense("The answer is") is None
    assert parsing.parse_commonsense("no conclusion") is None


@pytest.mark.parametrize("text,answer", [
    ("The answer is £61.", "61"),             # the few-shot prompt itself uses the pound sign
    ("The answer is $61.", "61"),
    ("The answer is €1,234.50.", "2469/2"),
    ("The answer is: 225", "225"),
    ("The answer is **225**.", "225"),
    ("The answer is approximately 70 km/h.", "70"),
    ("The answer is about £61", "61"),
    ("The answer is \\boxed{61}", "61"),
    ("The answer is 61.00", "61"),
    ("The answer is 60%.", "60"),
    ("The answer is -5", "-5"),
    ("so the answer is 12.5.", "25/2"),
    ("The answer is 2,100.", "2100"),
    ("The answer is 1,234,567", "1234567"),
    ("The answer is 3/8 of the box", "3/8"),
    ("The answer is 225 minutes", "225"),
])
def test_arithmetic_presentation_variants(text, answer):
    assert parsing.parse_arithmetic(text) == answer


def test_last_stated_answer_wins():
    assert parsing.parse_arithmetic("The answer is not 5 but 7. The answer is 7.") == "7"
    assert parsing.parse_arithmetic("The answer is 5. Wait, 80 * 0.85 = 68. The answer is 61.") == "61"
    assert parsing.parse_commonsense("The answer is a hammer. No: the answer is a screwdriver.") == "screwdriver"


def test_value_after_an_equals_sign_is_the_answer():
    assert parsing.parse_arithmetic("The answer is 3.75 hours = 225 minutes") == "225"
    assert parsing.parse_arithmetic("The answer is 3.75 * 60 = 225.") == "225"
    # A later sentence is not part of the answer.
    assert parsing.parse_arithmetic("The answer is 61. Check: 80 * 0.85 = 68") == "61"


@pytest.mark.parametrize("text", [
    "The answer is 12/25/2020",      # a date, not 12/25
    "The answer is 5 / 0.5",         # an unevaluated expression, not a fraction
    "The answer is 3 + 4",
    "The answer is 1,00",            # malformed grouping
    "The answer is forty",
])
def test_dates_expressions_and_malformed_numbers_abstain(text):
    assert parsing.parse_arithmetic(text) is None


def test_commonsense_normalizes_case_and_whitespace():
    assert parsing.parse_commonsense("The answer is  An Umbrella.") == "umbrella"
    assert parsing.parse_commonsense("The answer is to protect  their skin.") == "to protect their skin"


@pytest.mark.parametrize("text", [
    "The answer is screwdriver.",
    "The answer is a screwdriver.",
    "The answer is A Screwdriver!",
    "The answer is the screwdriver",
    'The answer is "screwdriver".',
    "The answer is: screwdriver",
    "The answer is **screwdriver**.",
    "The answer is a screwdriver.\nQ: something else",
])
def test_commonsense_surface_variants_share_a_vote(text):
    assert parsing.parse_commonsense(text) == "screwdriver"


def test_commonsense_keeps_inner_articles_and_words_that_start_like_articles():
    assert parsing.parse_commonsense("The answer is in the freezer.") == "in the freezer"
    assert parsing.parse_commonsense("The answer is anchor.") == "anchor"
    assert parsing.parse_commonsense("The answer is the.") == "the"


def test_majority_vote_counts_and_winner():
    assert parsing.majority_vote(["2", "3", "2", None]) == ("2", {"2": 2, "3": 1})


def test_majority_vote_ties_go_to_the_first_seen_answer():
    assert parsing.majority_vote(["b", "a", "a", "b"])[0] == "b"
    assert parsing.majority_vote([None, "a", "b"])[0] == "a"


def test_majority_vote_all_abstain():
    assert parsing.majority_vote([None, None]) == (None, {})
    assert parsing.majority_vote([]) == (None, {})


def test_trim_drops_invented_follow_up_questions():
    text = "3 + 2 = 5. The answer is 5.\n\nQ: A new question?\nA: The answer is 9."
    assert parsing.trim_after_first_answer(text) == "3 + 2 = 5. The answer is 5."
    assert parsing.parse_arithmetic(parsing.trim_after_first_answer(text)) == "5"


def test_trim_cuts_at_the_end_of_the_answer_line():
    assert parsing.trim_after_first_answer("Step.\nThe answer is 5.\nExtra chatter 7.") == "Step.\nThe answer is 5."
    assert parsing.trim_after_first_answer("  The answer is 5.  ") == "The answer is 5."


def test_trim_leaves_text_without_an_answer_alone():
    assert parsing.trim_after_first_answer("  thinking...\nQ: next ") == "thinking...\nQ: next"
