"""Offline tests for least-to-most prompting, using scripted stand-ins for the model."""
import contextlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("l2m_under_test", Path(__file__).resolve().parents[1] / "least_to_most.py")
l2m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = l2m
spec.loader.exec_module(l2m)


class ScriptedLLM:
    """Returns queued replies in order and records every prompt."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, system, user, max_new_tokens=220, stop=None):
        self.calls.append(SimpleNamespace(system=system, user=user, stop=stop))
        return self.replies.pop(0)


class LastLetterOracle:
    """Answers last-letter prompts in the demonstrated format.

    For a least-to-most step it does NOT recompute the prefix: it reads the
    previous partial result out of the prompt, so it only succeeds if earlier
    Q/A pairs really are carried forward.
    """

    def __init__(self):
        self.calls = []

    def chat(self, system, user, max_new_tokens=220, stop=None):
        self.calls.append(user)
        words = re.findall(r'Q: "([^"]*)"\nA:$', user)[0].split(", ")
        full, prefix = ", ".join(words), ", ".join(words[:-1])
        if user.startswith(l2m.LL_L2M_FEWSHOT) and len(words) > 2:
            earlier = re.findall(rf'So, "{re.escape(prefix)}" outputs "(\w+)"', user)
            if not earlier:
                return "I cannot see the previous result."
            return f'"{prefix}" outputs "{earlier[-1]}". So, "{full}" outputs "{earlier[-1] + words[-1][-1]}".'
        return f'So, "{full}" outputs "{"".join(w[-1] for w in words)}".'


def test_module_imports_without_torch():
    assert "torch" not in sys.modules and "transformers" not in sys.modules


# ---------------------------------------------------------------- leak guard
LEAKED_GSM8K_TEST_QUESTION = "A robe takes 2 bolts of blue fiber and half that much white fiber"


def test_fewshot_prompts_do_not_contain_the_leaked_gsm8k_test_item():
    prompts = [l2m.GSM_DECOMPOSE_FEWSHOT, l2m.GSM_SOLVE_FEWSHOT, l2m.GSM_COT_FEWSHOT, l2m.GSM_DEMO[0]]
    for prompt in prompts:
        assert LEAKED_GSM8K_TEST_QUESTION not in prompt
        assert "robe" not in prompt and "bolts" not in prompt


def test_cot_and_decomposition_exemplars_use_the_same_problems():
    problems = lambda text: re.findall(r"^Problem: (.+)$", text, re.M)
    assert problems(l2m.GSM_DECOMPOSE_FEWSHOT) == problems(l2m.GSM_COT_FEWSHOT)
    assert len(problems(l2m.GSM_COT_FEWSHOT)) == 2


# --------------------------------------------------------------- last letter
def test_items_are_reproducible_and_gold_is_the_last_letters():
    items = l2m.gen_last_letter(3, 5, seed=1)
    assert items == l2m.gen_last_letter(3, 5, seed=1)
    for question, gold in items:
        assert gold == "".join(w[-1] for w in question.split(", ")) and len(gold) == 5


def test_too_many_words_is_a_clear_error():
    with pytest.raises(ValueError, match="n_words"):
        l2m.gen_last_letter(1, len(l2m._WORDS) + 1, seed=0)


def test_decomposition_is_the_list_of_prefixes():
    assert l2m.ll_decompose("apple, drum, crane, eagle") == [
        "apple, drum", "apple, drum, crane", "apple, drum, crane, eagle"]
    assert l2m.ll_decompose("apple") == ["apple"]


def test_fewshot_demonstrations_are_short_and_correct():
    for fewshot in (l2m.LL_COT_FEWSHOT, l2m.LL_L2M_FEWSHOT):
        for words, letters in re.findall(r'So, "([^"]*)" outputs "(\w+)"', fewshot):
            words = words.split(", ")
            assert len(words) <= 3 and letters == "".join(w[-1] for w in words)
            assert not set(words) & set(l2m._WORDS)       # demo words never appear in test items


def test_each_subproblem_prompt_contains_the_previously_solved_ones():
    question, gold = l2m.gen_last_letter(1, 8, seed=0)[0]
    oracle = LastLetterOracle()
    pred, trace, misses = l2m.ll_solve_sequential(oracle, l2m.ll_decompose(question))
    assert (pred, misses) == (gold, 0) and len(trace) == 7
    for step, prompt in enumerate(oracle.calls):
        for sub, answer, _parsed in trace[:step]:
            assert f'Q: "{sub}"\nA: {answer}\n' in prompt
        for sub, _answer, _parsed in trace[step + 1:]:
            assert f'Q: "{sub}"' not in prompt
        assert prompt.endswith(f'Q: "{trace[step][0]}"\nA:')


def test_parse_miss_is_recorded_and_does_not_enter_the_context():
    llm = ScriptedLLM([
        'So, "apple, drum" outputs "em".',
        "The last letter is e, so the result is eme.",                 # no parsable result
        'So, "apple, drum, crane, eagle" outputs "emee".',
    ])
    subs = l2m.ll_decompose("apple, drum, crane, eagle")
    pred, trace, misses = l2m.ll_solve_sequential(llm, subs)
    assert (pred, misses) == ("emee", 1)
    assert [parsed for _s, _a, parsed in trace] == ["em", None, "emee"]
    last_prompt = llm.calls[2].user
    assert 'Q: "apple, drum"\nA: So, "apple, drum" outputs "em".' in last_prompt   # earlier result kept
    assert "the result is eme" not in last_prompt and 'Q: "apple, drum, crane"' not in last_prompt


def test_unparsable_final_step_gives_no_answer_instead_of_a_stale_one():
    llm = ScriptedLLM(['So, "apple, drum" outputs "em".', "no idea"])
    pred, _trace, misses = l2m.ll_solve_sequential(llm, ["apple, drum", "apple, drum, crane"])
    assert (pred, misses) == (None, 1)
    assert not l2m.ll_grade(pred, "eme")


def test_last_letter_extraction_takes_the_final_result():
    assert l2m.ll_extract('"a, b" outputs "xy". So, "a, b, c" outputs "xyz".') == "xyz"
    assert l2m.ll_extract('So, "a" outputs "".') == ""
    assert l2m.ll_extract("the letters are xyz") is None
    assert l2m.ll_grade("XYZ ", "xyz") and not l2m.ll_grade("", "xyz")


# --------------------------------------------------------------------- stops
def test_cut_at_stop_removes_the_stop_string_and_everything_after():
    assert l2m.cut_at_stop("17.\nProblem: next", ["\nProblem:"]) == "17."
    assert l2m.cut_at_stop("a\nQ: b\nProblem: c", ["\nProblem:", "\nQ:"]) == "a"
    assert l2m.cut_at_stop("unchanged", ["\nQ:"]) == "unchanged"
    assert l2m.cut_at_stop("unchanged", None) == "unchanged"


def test_llm_chat_strips_stop_strings_from_generated_text():
    class Ids:
        shape = (1, 3)

    class Inputs(dict):
        def to(self, device):
            return self

    class Tok:
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return Inputs(input_ids=Ids())

        def decode(self, tokens, skip_special_tokens):
            return ' So, "a, b" outputs "xy".\nQ:'

    class Model:
        def generate(self, **kwargs):
            self.kwargs = kwargs
            return {(0, slice(3, None, None)): "new tokens"}

    llm = object.__new__(l2m.LLM)
    llm.device, llm.tok, llm.model = "cpu", Tok(), Model()
    llm._torch = SimpleNamespace(no_grad=contextlib.nullcontext)
    assert llm.chat("sys", "user", stop=["\nQ:"]) == 'So, "a, b" outputs "xy".'
    assert llm.model.kwargs["stop_strings"] == ["\nQ:"] and llm.model.kwargs["do_sample"] is False
    assert [m["role"] for m in llm.tok.messages] == ["system", "user"]


class FakeOpenAIClient:
    def __init__(self, reply):
        self.reply, self.requests = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def test_openai_backend_has_the_same_chat_interface():
    client = FakeOpenAIClient(' So, "a, b" outputs "xy".\nQ: "invented"')
    llm = l2m.OpenAILLM("gpt-test", client=client)
    assert llm.chat("sys", "user", max_new_tokens=50, stop=["\nQ:"]) == 'So, "a, b" outputs "xy".'
    request = client.requests[0]
    assert request["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]
    assert (request["model"], request["temperature"], request["max_tokens"], request["stop"]) == (
        "gpt-test", 0.0, 50, ["\nQ:"])
    assert l2m.OpenAILLM("gpt-test", client=FakeOpenAIClient(None)).chat("", "user") == ""


def test_cli_backend_selects_the_default_model(tmp_path):
    made = []
    for argv in (["--backend", "openai"], [], ["--backend", "openai", "--model", "other"]):
        l2m.main(argv + ["--n-words", "2", "--num-samples", "1", "--output", str(tmp_path / "o.jsonl")],
                 make_llm=lambda *a: made.append(a) or LastLetterOracle())
    assert made == [("openai", "gpt-4o-mini", None), ("hf", "Qwen/Qwen2.5-1.5B-Instruct", None),
                    ("openai", "other", None)]
    assert "torch" not in sys.modules


# --------------------------------------------------------------------- gsm8k
def test_decomposition_ignores_subquestions_of_an_invented_problem():
    raw = "1. How many bags?\n2. Total?\n\nProblem: Bob has 3 cats.\nSubquestions:\n1. Bogus?"
    llm = ScriptedLLM([raw])
    assert l2m.gsm_decompose(llm, "P") == (["How many bags?", "Total?"], False)
    assert llm.calls[0].stop == ["\nProblem:"]


def test_decomposition_accepts_bullets_and_flags_the_fallback():
    assert l2m.gsm_decompose(ScriptedLLM(["- first?\n* second?\n3) third?"]), "P") == (
        ["first?", "second?", "third?"], False)
    assert l2m.gsm_decompose(ScriptedLLM(["I would start by reading the problem."]), "P") == (["P"], True)


def test_gsm_subquestions_accumulate_without_stop_string_residue():
    llm = ScriptedLLM(["3 x 4 = 12. The answer is 12.\nProblem: invented", "5 + 12 = 17. The answer is 17."])
    pred, solved = l2m.gsm_solve_sequential(llm, "P", ["q1", "q2"])
    assert pred == "17" and [n for _q, _a, n in solved] == ["12", "17"]
    assert llm.calls[1].user.endswith("Problem: P\nQ1: q1\nA1: 3 x 4 = 12. The answer is 12.\nQ2: q2\nA2:")


@pytest.mark.parametrize("text,number", [
    ("5 + 12 = 17. The answer is 17.", "17"),
    ("The answer is **18**.", "18"),
    ("The answer is: $1,234.50.", "1234.50"),
    ("The answer is 5. Rechecking, the answer is 7.", "7"),
    ("The answer is -3.", "-3"),
    ("So she has 5-3 left", "3"),
    ("That makes 18 dollars, or 2 per day, 18 in total", "18"),
    ("no digits", None),
])
def test_gsm_number(text, number):
    assert l2m.gsm_number(text) == number


def test_gsm_grade():
    assert l2m.gsm_grade("17", "17") and l2m.gsm_grade("17.0", "17")
    assert not l2m.gsm_grade("16", "17") and not l2m.gsm_grade(None, "17")


# ------------------------------------------------------------------- harness
def test_evaluate_runs_both_methods_on_the_same_items_and_writes_rows(tmp_path):
    data = l2m.gen_last_letter(3, 4, seed=0)
    out = tmp_path / "rows.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        stats = l2m.evaluate(LastLetterOracle(), "last_letter", data, ["cot", "least_to_most"], f)
    assert stats["cot"]["correct"] == stats["least_to_most"]["correct"] == 3
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["item"], r["method"]) for r in rows] == [(q, m) for q, _g in data for m in ("cot", "least_to_most")]
    assert all(r["correct"] and r["parse_misses"] == 0 for r in rows)


def test_parallel_workers_keep_item_order_and_totals(tmp_path):
    class StatelessOracle(LastLetterOracle):
        def chat(self, system, user, max_new_tokens=220, stop=None):
            return LastLetterOracle().chat(system, user, max_new_tokens, stop)

    data = l2m.gen_last_letter(12, 5, seed=3)
    out = tmp_path / "rows.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        stats = l2m.evaluate(StatelessOracle(), "last_letter", data, ["cot", "least_to_most"], f, workers=4)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["item"], r["method"]) for r in rows] == [(q, m) for q, _g in data for m in ("cot", "least_to_most")]
    assert stats["cot"]["correct"] == stats["least_to_most"]["correct"] == 12


def test_workers_above_one_need_the_openai_backend():
    with pytest.raises(SystemExit):
        l2m.main(["--workers", "4"], make_llm=lambda *a: pytest.fail("model must not load"))


def test_rows_are_on_disk_before_the_next_item_runs(tmp_path):
    out = tmp_path / "rows.jsonl"

    class FailsOnSecondItem(LastLetterOracle):
        def chat(self, system, user, max_new_tokens=220, stop=None):
            if len(self.calls) == 1:
                assert len(out.read_text(encoding="utf-8").splitlines()) == 1
                raise RuntimeError("interrupted")
            return super().chat(system, user, max_new_tokens, stop)

    with open(out, "w", encoding="utf-8") as f, pytest.raises(RuntimeError):
        l2m.evaluate(FailsOnSecondItem(), "last_letter", l2m.gen_last_letter(2, 3, seed=0), ["cot"], f)


def test_evaluate_counts_misses_and_decomposition_fallbacks(tmp_path):
    llm = ScriptedLLM(["no list here", "4 x 6 = 24, minus 15. The answer is 9."])
    with open(tmp_path / "rows.jsonl", "w", encoding="utf-8") as f:
        stats = l2m.evaluate(llm, "gsm8k", [("P", "9")], ["least_to_most"], f)
    assert stats["least_to_most"] == {"correct": 1, "parse_misses": 0, "decompose_fallbacks": 1}

    llm = ScriptedLLM(['So, "apple, drum" outputs "em".', "lost track"])
    with open(tmp_path / "rows.jsonl", "w", encoding="utf-8") as f:
        stats = l2m.evaluate(llm, "last_letter", [("apple, drum, crane", "eme")], ["least_to_most"], f)
    assert stats["least_to_most"] == {"correct": 0, "parse_misses": 1, "decompose_fallbacks": 0}


def test_cli_length_sweep(tmp_path, capsys):
    out = tmp_path / "sweep.jsonl"
    l2m.main(["--n-words", "2", "5", "--num-samples", "2", "--output", str(out)],
             make_llm=lambda *a: LastLetterOracle())
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["item"].count(",") + 1 for r in rows] == [2] * 4 + [5] * 4
    printed = capsys.readouterr().out
    assert "n_words=2" in printed and "n_words=5" in printed
    assert "cot 2/2 = 100.0%   least_to_most 2/2 = 100.0%   diff +0.0%" in printed


@pytest.mark.parametrize("argv", [["--num-samples", "0"], ["--n-words", "4", "99"], ["--n-words", "0"]])
def test_cli_rejects_bad_sizes_before_loading_a_model(argv):
    with pytest.raises(SystemExit):
        l2m.main(argv, make_llm=lambda *a, **k: pytest.fail("model must not load"))


def test_demo_prints_decomposition_steps_and_both_answers(capsys):
    l2m.main(["--demo", "--n-words", "4", "--seed", "0"], make_llm=lambda *a: LastLetterOracle())
    out = capsys.readouterr().out
    question, gold = l2m.gen_last_letter(1, 4, seed=0)[0]
    subs = l2m.ll_decompose(question)
    assert all(f'  {i}. "{sub}"' in out for i, sub in enumerate(subs, 1))
    assert all(f'  A{i}: ' in out and f'So, "{sub}" outputs' in out for i, sub in enumerate(subs, 1))
    assert f'Least-to-most answer: "{gold}"   CORRECT' in out
    assert f'CoT baseline answer:  "{gold}"   CORRECT' in out
    assert max(len(line) for line in out.splitlines()) <= 110


def test_gsm_demo_uses_the_handwritten_problem(capsys):
    llm = ScriptedLLM([
        "1. How many books are there at first?\n2. How many books are in the library now?",
        "5 x 24 = 120. The answer is 120.",
        "120 - 37 + 12 = 95. The answer is 95.",
        "5 x 24 = 120. 120 - 37 = 83. The answer is 83.",
    ])
    l2m.run_demo(llm, "gsm8k", n_words=4, seed=0)
    out = capsys.readouterr().out
    assert "  2. How many books are in the library now?" in out and "  A2: 120 - 37 + 12 = 95." in out
    assert "Least-to-most answer: 95   CORRECT" in out and "CoT baseline answer:  83   INCORRECT" in out
