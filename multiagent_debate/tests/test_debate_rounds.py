import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mad_core as core
import mad_bio_eval as bio

class FakeClient:
    """Minimal chat.completions client that replays scripted replies and records request kwargs."""
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})  # histories are mutated later
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(self.replies)))])

def debate(replies, task="arithmetic", user_input="1+1", **cfg):
    client = FakeClient(replies)
    return core.run_debate(task=task, user_input=user_input, cfg=core.DebateConfig(**cfg), client=client), client

def test_agreement_requires_all_answers():
    assert not core.all_agree(["1", None])
    assert not core.all_agree([])
    assert core.all_agree(["1", "1"])

@pytest.mark.parametrize("kwargs", [{"agents": 0}, {"rounds": 0}, {"max_tokens": 0}, {"other_mode": "bad"}])
def test_invalid_config_fails_before_api(kwargs):
    with pytest.raises(ValueError):
        core.run_debate(task="arithmetic", user_input="1+1", cfg=core.DebateConfig(**kwargs), client=object())

def test_round_uses_previous_snapshot():
    replies = ["Initial. Final answer: 1", "Initial. Final answer: 2", "Updated. Final answer: 3", "Updated. Final answer: 4"]
    result, client = debate(replies, agents=2, rounds=2)
    prompts = [r["messages"][-1]["content"] for r in client.requests]
    assert "Final answer: 2" in prompts[2] and "Final answer: 1" not in prompts[2]
    assert "Final answer: 1" in prompts[3]
    assert "Updated" not in prompts[3]
    assert result.agent_parsed == ["3", "4"]
    assert result.round_parsed == [["1", "2"], ["3", "4"]]

def test_each_agent_keeps_its_own_history():
    _, client = debate(["Final answer: 1", "Final answer: 2", "Final answer: 3", "Final answer: 4"], agents=2, rounds=2)
    roles = [m["role"] for m in client.requests[3]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert client.requests[3]["messages"][2]["content"] == "Final answer: 2"

def test_request_uses_max_completion_tokens():
    _, client = debate(["Final answer: 2"], agents=1, rounds=1, max_tokens=123)
    assert client.requests[0]["max_completion_tokens"] == 123
    assert "max_tokens" not in client.requests[0]

def test_early_stop_when_all_agents_agree():
    result, client = debate(["Final answer: 2"] * 9, agents=3, rounds=5)
    assert len(client.requests) == 6
    assert result.round_parsed == [["2", "2", "2"], ["2", "2", "2"]]
    assert (result.final_parsed, result.tied) == ("2", False)

def test_debate_converges_and_majority_text_is_returned():
    replies = ["Final answer: 210", "Final answer: 212", "Final answer: 212",
               "I was wrong. Final answer: 212", "Final answer: 212", "Final answer: 210"]
    result, _ = debate(replies, agents=3, rounds=2)
    assert result.round_parsed == [["210", "212", "212"], ["212", "212", "210"]]
    assert result.final_parsed == "212"
    assert result.final_text == "I was wrong. Final answer: 212"
    assert not result.tied

def test_tie_goes_to_first_agent_and_is_flagged():
    result, _ = debate(["Final answer: 9", "Final answer: 10"], agents=2, rounds=1)
    assert (result.final_parsed, result.final_text, result.tied) == ("9", "Final answer: 9", True)
    assert core.majority_vote(["212", "210"]) == "212"
    assert core.majority_vote(["b", "a", "a", "b"]) == "b"
    assert core.majority_vote([None, "7"]) == "7" and not core.vote_is_tied([None, "7"])
    assert core.majority_vote([None]) is None and not core.vote_is_tied([None])

def test_unparseable_answers_fall_back_to_first_agent():
    result, _ = debate(["no idea", "none"], agents=2, rounds=1)
    assert (result.final_parsed, result.final_text) == (None, "no idea")

def test_biography_returns_first_agent_without_vote():
    result, client = debate(["bio A", "bio B", "bio A2", "bio B2"], task="biography", user_input="Ada Lovelace", agents=2, rounds=2)
    assert len(client.requests) == 4
    assert (result.final_text, result.final_parsed) == ("bio A2", None)
    assert "Ada Lovelace" in client.requests[2]["messages"][-1]["content"]

def test_summarize_mode_passes_summary_instead_of_raw_responses():
    replies = ["RAW-ONE Final answer: 1", "RAW-TWO Final answer: 2", "SUMMARY-FOR-1", "Final answer: 2", "SUMMARY-FOR-2", "Final answer: 2"]
    _, client = debate(replies, agents=2, rounds=2, other_mode="summarize")
    assert "RAW-TWO" in client.requests[2]["messages"][-1]["content"]
    debate_prompt = client.requests[3]["messages"][-1]["content"]
    assert "SUMMARY-FOR-1" in debate_prompt and "RAW-TWO" not in debate_prompt


@pytest.mark.parametrize("text", ["Answer: 1,000", "Answer: 1000.0", "Answer: 1e3", "Final answer: 1,000", "**Final answer:** 1000."])
def test_numeric_votes_normalize_equivalent_answers(text):
    assert core.parse_final("arithmetic", text) == "1000"

@pytest.mark.parametrize("text, expected", [
    ("156 + 56 = 212.\n\nI agree with Agent 2.", "212"),
    ("Agents 1 and 3 are right: 12 * 13 + 56 = 212", "212"),
    ("Final answer: 212\n\nThis matches Agent 2 and Agent 3.", "212"),
    ("Final answer: 210\nOn reflection that is wrong.\nFinal answer: 212", "212"),
    ("The final answer is -3.5", "-7/2"),
    ("I agree with Agent 2.", None),
])
def test_arithmetic_prefers_final_answer_line_and_ignores_agent_references(text, expected):
    assert core.parse_final("arithmetic", text) == expected

def test_arithmetic_prompts_ask_for_final_answer_line():
    for prompt in (core.prompt_arithmetic_start("1+1"), core.prompt_arithmetic_debate("others")):
        assert 'Final answer: <number>' in prompt

@pytest.mark.parametrize("boxed, expected", [
    (r"\boxed{1/2}", "1/2"),
    (r"\boxed{0.5}", "1/2"),
    (r"\boxed{\frac{1}{2}}", "1/2"),
    (r"\boxed{\dfrac{3}{6}}", "1/2"),
    (r"\boxed{18}", "18"),
    (r"\boxed{\$18}", "18"),
    (r"\boxed{18\%}", "18"),
    (r"\boxed{18.00 \text{ dollars}}", "18"),
    (r"\boxed{7 apples}", "7"),
    (r"\boxed{1,000}", "1000"),
    (r"First \boxed{3}, corrected to \boxed{4}", "4"),
])
def test_boxed_numeric_answers_normalize(boxed, expected):
    assert core.parse_final("gsm8k", "The answer is " + boxed) == expected

def test_gsm8k_without_box_uses_last_number():
    assert core.parse_final("gsm8k", "12 - 5 leaves 7 apples") == "7"
    assert core.parse_final("gsm8k", "no numbers here") is None

@pytest.mark.parametrize("text, expected", [
    ("The capital is Ottawa, so (B)", "B"),
    ("The answer is (B). Options (A), (C) and (D) are wrong.", "B"),
    ("I first thought (A), but the answer: (b)", "B"),
    ("Not (A). Final answer is **(C)**", "C"),
    ("no letter", None),
])
def test_mmlu_prefers_stated_answer_over_last_option(text, expected):
    assert core.parse_final("mmlu", text) == expected


@pytest.mark.parametrize("raw, label", [
    ("Yes", "yes"), ("Yes.", "yes"), ("**Yes**", "yes"), ("yes, it is", "yes"), ("No.", "no"), ("NO", "no"),
    ("Uncertain.", "uncertain"), ("", "uncertain"), ("maybe", "uncertain"), ("Consistent.", "yes"),
])
def test_bio_label_ignores_punctuation_and_markdown(raw, label):
    assert bio._norm_label(raw) == label

def test_bio_eval_counts_labels_and_formats_prompt():
    client = FakeClient(["Yes.", "No", "uncertain", "**Yes**"])
    ev = bio.eval_biography(person="Ada", generated_bio="BIO", ground_truth_facts=["f1", "f2", "f3", "f4"], client=client)
    assert (ev.total_facts, ev.yes, ev.no, ev.uncertain, ev.decided) == (4, 2, 1, 1, 3)
    assert ev.decided_rate == 0.75
    assert ev.yes_rate_over_decided == pytest.approx(2 / 3)
    prompt = client.requests[1]["messages"][-1]["content"]
    assert "biography of Ada: BIO" in prompt and "f2" in prompt
    assert "max_completion_tokens" in client.requests[0]

def test_bio_eval_reports_no_rate_when_nothing_decided():
    ev = bio.eval_biography(person="Ada", generated_bio="BIO", ground_truth_facts=["f1", "f2"], client=FakeClient(["uncertain", "?"]))
    assert (ev.decided, ev.decided_rate, ev.yes_rate_over_decided) == (0, 0.0, None)

def test_sample_facts_file_loads():
    facts = bio.load_facts(str(Path(__file__).resolve().parents[1] / "facts_alan_turing.txt"))
    assert len(facts) >= 5
    assert all(f and not f.startswith("-") for f in facts)
