"""Offline tests for the sampling/voting pipeline and CLI, using a scripted generator."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import self_consistency as sc  # noqa: E402


class FakeGenerator:
    """Scripted completions; records prompts and configs instead of running a model."""

    def __init__(self, greedy="", samples=()):
        self.greedy_text, self.samples = greedy, list(samples)
        self.prompts, self.cfgs = [], []

    def greedy(self, prompt, max_new_tokens=256):
        self.prompts.append(prompt)
        return self.greedy_text

    def sample(self, prompt, cfg):
        self.prompts.append(prompt)
        self.cfgs.append(cfg)
        return self.samples[: cfg.m]


def test_module_imports_without_loading_torch():
    assert "torch" not in sys.modules and "transformers" not in sys.modules


def test_prompt_contains_examples_then_the_question():
    prompt = sc.build_prompt(sc.ARITH_EX, "How many?")
    assert prompt.endswith("Q: How many?\nA:")
    assert "A: 3 + 2 = 5. The answer is 5." in prompt
    assert prompt.count("\nQ: ") == len(sc.ARITH_EX) + 1


def test_majority_answer_wins_and_unparsed_paths_abstain():
    gen = FakeGenerator(samples=[
        "60 * 3.75 = 225. The answer is 225.",
        "3.75 * 60 = 270. The answer is 270.",
        "The answer is **225**.\n\nQ: What is 2 + 2?\nA: The answer is 4.",
        "I am not sure.",
        "The answer is 225 minutes.",
    ])
    final, counts, comps, parsed = sc.self_consistency(
        gen, "How many minutes are in 3.75 hours?", examples=sc.ARITH_EX,
        parser=sc.parse_arithmetic, cfg=sc.GenCfg(m=5))
    assert final == "225" and counts == {"225": 3, "270": 1}
    assert parsed == ["225", "270", "225", None, "225"]
    assert comps[2] == "The answer is **225**."          # invented follow-up question removed
    assert gen.prompts == [sc.build_prompt(sc.ARITH_EX, "How many minutes are in 3.75 hours?")]
    assert gen.cfgs[0].m == 5


def test_all_paths_abstaining_gives_no_answer():
    gen = FakeGenerator(samples=["no idea", "still no idea"])
    final, counts, _comps, parsed = sc.self_consistency(
        gen, "q", examples=sc.ARITH_EX, parser=sc.parse_arithmetic, cfg=sc.GenCfg(m=2))
    assert (final, counts, parsed) == (None, {}, [None, None])


def test_commonsense_votes_are_normalized():
    gen = FakeGenerator(samples=["The answer is a screwdriver.", "The answer is Screwdriver.", "The answer is a wrench."])
    final, counts, _comps, _parsed = sc.self_consistency(
        gen, "q", examples=sc.COMMON_EX, parser=sc.parse_commonsense, cfg=sc.GenCfg(m=3))
    assert final == "screwdriver" and counts == {"screwdriver": 2, "wrench": 1}


def test_greedy_baseline_uses_the_same_prompt():
    gen = FakeGenerator(greedy="60 * 3.75 = 225. The answer is 225.\nQ: next?")
    answer, text = sc.greedy_cot(gen, "q", examples=sc.ARITH_EX, parser=sc.parse_arithmetic)
    assert (answer, text) == ("225", "60 * 3.75 = 225. The answer is 225.")
    assert gen.prompts == [sc.build_prompt(sc.ARITH_EX, "q")]


def test_show_prints_fractions_as_decimals():
    assert [sc.show(x) for x in ["225", "15/4", "umbrella", None]] == ["225", "3.75", "umbrella", "(none)"]


def test_cli_prints_greedy_paths_votes_and_final_answer(capsys):
    gen = FakeGenerator(greedy="3.75 * 60 = 270. The answer is 270.",
                        samples=["The answer is 225.", "The answer is 270.", "The answer is 225.", "hmm"])
    made = []
    sc.main(["--num-samples", "4", "--seed", "7"], make_generator=lambda *a: made.append(a) or gen)
    out = capsys.readouterr().out
    assert made == [("hf", sc.DEFAULT_MODELS["hf"], "auto")]
    assert gen.cfgs[0] == sc.GenCfg(m=4, seed=7)
    assert f"Q: {sc.DEFAULT_QUESTION}" in out
    assert "Greedy CoT (one path)\n  270 " in out
    assert "  [ 1] 225 " in out and "  [ 4] (none) " in out
    assert "Votes (3/4 paths parsed)\n  225        ## 2\n  270        # 1" in out
    assert "Self-consistency answer: 225   (greedy CoT: 270)" in out
    assert max(len(line) for line in out.splitlines()) <= 110


class FakeOpenAIClient:
    def __init__(self, replies):
        self.replies, self.requests = replies, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        texts = self.replies[: kwargs.get("n", 1)]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=t)) for t in texts])


def test_openai_backend_samples_all_paths_in_one_request():
    client = FakeOpenAIClient(["The answer is 225.", "The answer is 270.", None, " The answer is 225. "])
    gen = sc.OpenAIGenerator("gpt-test", client=client)
    final, counts, comps, parsed = sc.self_consistency(
        gen, "q", examples=sc.ARITH_EX, parser=sc.parse_arithmetic, cfg=sc.GenCfg(m=4, temperature=0.7, seed=3))
    assert final == "225" and counts == {"225": 2, "270": 1} and parsed[2] is None
    assert len(client.requests) == 1
    request = client.requests[0]
    assert (request["n"], request["temperature"], request["seed"], request["model"]) == (4, 0.7, 3, "gpt-test")
    assert request["messages"] == [{"role": "user", "content": sc.build_prompt(sc.ARITH_EX, "q")}]
    assert request["stop"] == [sc.STOP]


def test_openai_backend_greedy_path_uses_temperature_zero():
    client = FakeOpenAIClient(["3 + 2 = 5. The answer is 5."])
    gen = sc.OpenAIGenerator("gpt-test", client=client)
    assert sc.greedy_cot(gen, "q", examples=sc.ARITH_EX, parser=sc.parse_arithmetic)[0] == "5"
    assert client.requests[0]["temperature"] == 0.0 and "n" not in client.requests[0]


def test_cli_backend_selects_the_default_model():
    made = []
    gen = FakeGenerator(greedy="The answer is 1.", samples=["The answer is 1."])
    sc.main(["--backend", "openai", "--num-samples", "1"], make_generator=lambda *a: made.append(a) or gen)
    assert made == [("openai", "gpt-4o-mini", "auto")] and "torch" not in sys.modules


def test_evaluate_grades_both_methods_on_the_same_items(tmp_path):
    class PerQuestion(FakeGenerator):
        def greedy(self, prompt, max_new_tokens=256):
            return "The answer is 1,000." if "first" in prompt else "The answer is 4."

        def sample(self, prompt, cfg):
            if "first" in prompt:
                return ["The answer is 999.", "The answer is 999.", "The answer is 1000."]
            return ["The answer is 5.", "The answer is 4.", "The answer is 5.0."]

    out = tmp_path / "results.jsonl"
    tally = sc.evaluate(PerQuestion(), [("first question", "1,000"), ("second question", "5")],
                        sc.GenCfg(m=3), str(out))
    assert tally == {"greedy": 1, "self_consistency": 1}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["gold"], r["greedy_pred"], r["greedy_correct"], r["sc_pred"], r["sc_correct"]) for r in rows] == [
        ("1000", "1000", True, "999", False), ("5", "4", False, "5", True)]
    assert rows[1]["votes"] == {"5": 2, "4": 1} and rows[1]["m"] == 3


def test_parallel_workers_keep_item_order_and_totals(tmp_path):
    class EchoGenerator:
        """Greedy answers N + 1, the sampled paths mostly answer N, for 'What is N?'."""

        def greedy(self, prompt, max_new_tokens=256):
            return f"The answer is {int(prompt.split()[-2].rstrip('?')) + 1}."

        def sample(self, prompt, cfg):
            n = int(prompt.split()[-2].rstrip("?"))
            return [f"The answer is {n}.", f"The answer is {n}.", "The answer is 999."]

    data = [(f"What is {n}?", str(n)) for n in range(12)]
    out = tmp_path / "results.jsonl"
    tally = sc.evaluate(EchoGenerator(), data, sc.GenCfg(m=3), str(out), workers=4)
    assert tally == {"greedy": 0, "self_consistency": 12}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["index"], r["gold"], r["sc_pred"]) for r in rows] == [(i, str(i), str(i)) for i in range(12)]


@pytest.mark.parametrize("argv", [["--num-samples", "0"], ["--temperature", "0"], ["--eval", "gsm8k", "--limit", "0"],
                                  ["--workers", "4"]])
def test_invalid_arguments_are_rejected_before_loading_a_model(argv):
    with pytest.raises(SystemExit):
        sc.main(argv, make_generator=lambda *a: pytest.fail("model must not load"))
