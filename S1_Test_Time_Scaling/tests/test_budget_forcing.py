"""Scripted budget-forcing tests; no model or tokenizer downloads."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budget_forcing import BudgetForcer


def scripted(segments):
    obj = object.__new__(BudgetForcer)
    obj.think_open, obj.think_close = "<think>", "</think>"
    obj._build_prefix = lambda *args: "<think>"
    calls = []
    def generate(text, budget, *args, **kwargs):
        calls.append((text, budget, kwargs))
        return segments.pop(0)
    obj._generate_segment = generate
    return obj, calls


def test_extends_then_answers_without_thinking_stop():
    obj, calls = scripted([("first</think>", 3), ("second</think>", 4), ("42", 1)])
    result = obj.generate("question", max_thinking_tokens=10, num_ignore=1)
    assert result.waits_injected == 1
    assert result.thinking_tokens == 7
    assert "Wait" in result.thinking and result.answer == "42"
    assert not result.capped
    assert calls[1][1] == 7
    assert calls[-1][2] == {"stop_thinking": False}
    # The model closed its own thinking, so no answer cue is injected.
    assert calls[-1][0] == "<think>first Waitsecond</think>"


def test_multiple_waits_are_injected_in_order():
    obj, calls = scripted([("a</think>", 2), ("b</think>", 2), ("c</think>", 2),
                           ("d</think>", 2), ("42", 1)])
    result = obj.generate("question", max_thinking_tokens=20, num_ignore=3)
    assert result.waits_injected == 3 and result.thinking_tokens == 8
    assert result.thinking == "a Waitb Waitc Waitd"
    assert [call[1] for call in calls[:4]] == [20, 18, 16, 14]


def test_eos_while_thinking_is_extended_like_the_delimiter():
    # First segment ends by EOS (no delimiter) with budget and waits remaining.
    obj, calls = scripted([("first", 3), ("second</think>", 4), ("42", 1)])
    result = obj.generate("question", max_thinking_tokens=10, num_ignore=1)
    assert result.waits_injected == 1 and not result.capped
    assert result.thinking == "first Waitsecond"
    assert calls[1][0] == "<think>first Wait"


def test_eos_while_thinking_without_waits_closes_and_cues_the_answer():
    obj, calls = scripted([("unfinished", 3), ("42", 1)])
    result = obj.generate("question", max_thinking_tokens=10)
    assert not result.capped and result.waits_injected == 0
    assert calls[-1][0] == "<think>unfinished\n</think>\nFinal Answer:"
    assert result.answer == "42" and result.full_text.endswith("Final Answer:42")


def test_exhaustion_forces_answer_with_cue():
    obj, calls = scripted([("unfinished", 3), ("answer", 1)])
    result = obj.generate("question", max_thinking_tokens=3, num_ignore=2)
    assert result.capped and result.thinking_tokens == 3
    assert result.waits_injected == 0
    assert calls[-1][0].endswith("\n</think>\nFinal Answer:")
    obj, calls = scripted([("unfinished", 3), ("answer", 1)])
    obj.generate("question", max_thinking_tokens=3, answer_cue="")
    assert calls[-1][0].endswith("\n</think>\n")


def test_wait_is_dropped_and_reported_when_the_budget_is_exhausted():
    # The delimiter arrives on the last budgeted token: no room to keep thinking.
    obj, calls = scripted([("first</think>", 10), ("42", 1)])
    result = obj.generate("question", max_thinking_tokens=10, num_ignore=2)
    assert result.waits_injected == 0 and result.capped
    assert len(calls) == 2 and calls[-1][0] == "<think>first</think>"
    # Without pending waits the same ending is a normal stop, not a cap.
    obj, _ = scripted([("first</think>", 10), ("42", 1)])
    assert not obj.generate("question", max_thinking_tokens=10).capped


def test_empty_answer_is_retried_with_the_cue_then_warned_about():
    obj, calls = scripted([("done</think>", 3), ("", 1), ("42", 1)])
    result = obj.generate("question", max_thinking_tokens=10)
    assert result.answer == "42"
    assert calls[-1][0] == "<think>done</think>\nFinal Answer:"
    obj, _ = scripted([("done</think>", 3), ("", 1), ("", 1)])
    with pytest.warns(RuntimeWarning, match="empty answer"):
        assert obj.generate("question", max_thinking_tokens=10).answer == ""


@pytest.mark.parametrize("kwargs", [{"max_thinking_tokens": 0}, {"answer_max_tokens": 0},
                                    {"num_ignore": -1}, {"num_ignore": 1, "wait_phrase": ""}])
def test_invalid_budgets(kwargs):
    obj, _ = scripted([])
    with pytest.raises(ValueError):
        obj.generate("question", **kwargs)


def test_build_prefix_enters_the_thinking_block_exactly_once():
    obj = object.__new__(BudgetForcer)
    obj.think_open = "<think>"
    seen = []
    def template(messages, tokenize, add_generation_prompt):
        seen.append(messages)
        return "|".join(m["role"] + ":" + m["content"] for m in messages) + suffix
    obj.tokenizer = SimpleNamespace(apply_chat_template=template)

    suffix = "|assistant:"
    assert obj._build_prefix("q", None) == "user:q|assistant:<think>\n"
    assert obj._build_prefix("q", "be brief") == "system:be brief|user:q|assistant:<think>\n"
    assert [m["role"] for m in seen[-1]] == ["system", "user"]
    # Templates that already open the thinking block are left alone.
    suffix = "|assistant:<think>\n"
    assert obj._build_prefix("q", None) == "user:q|assistant:<think>\n"


def test_segment_keeps_delimiter_strips_every_eos_and_passes_attention_mask():
    obj = object.__new__(BudgetForcer)
    obj.device, obj.think_close = "cpu", "</think>"
    obj.eos_ids = {8, 9}
    decoded, generate_kwargs = [], {}
    class Tokenizer:
        eos_token, eos_token_id = "<eos>", 9
        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1]]),
                                   attention_mask=torch.tensor([[1]]))
        def decode(self, ids, skip_special_tokens):
            decoded.append(ids.tolist())
            return "reasoning" if skip_special_tokens else "reasoning</think>"
    def generate(ids, **kwargs):
        generate_kwargs.update(kwargs)
        return torch.tensor([[1, 2, 3, 8]])     # ends with the *secondary* EOS id
    obj.tokenizer = Tokenizer()
    obj.model = SimpleNamespace(generate=generate)
    segment, count = obj._generate_segment("prompt", 4, False, 0.6, 0.95)
    # The EOS still counts against the budget but never reaches the text.
    assert segment == "reasoning</think>" and count == 3
    assert decoded == [[2, 3]]
    assert generate_kwargs["attention_mask"].tolist() == [[1]]
    assert generate_kwargs["temperature"] is None and generate_kwargs["top_p"] is None
