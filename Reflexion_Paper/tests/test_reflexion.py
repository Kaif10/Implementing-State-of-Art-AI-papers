"""Offline tests for the Reflexion loop, the actor format and JSON parsing (scripted LLM)."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("reflexion_loop_core", Path(__file__).resolve().parents[1] / "core.py")
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)

PASS = '{"passed": true, "must_fix": [], "feedback": "ok"}'
FAIL = '{"passed": false, "must_fix": ["fix it"], "feedback": "missing"}'


class ScriptedLLM:
    """Plays the three roles: the judge passes on trial `pass_on`, never if None."""

    def __init__(self, pass_on=None, actor_reply=None):
        self.pass_on, self.actor_reply = pass_on, actor_reply
        self.actor_prompts, self.reflect_prompts, self.judge_calls = [], [], 0

    def call(self, system, user, **kwargs):
        if "Actor" in system:
            self.actor_prompts.append(user)
            n = len(self.actor_prompts)
            return self.actor_reply or f"TRAJECTORY:\n1) step for try {n}\nANSWER:\nanswer {n}"
        if "Evaluator" in system:
            self.judge_calls += 1
            return PASS if self.judge_calls == self.pass_on else FAIL
        self.reflect_prompts.append(user)
        return f"REFLECTION-{len(self.reflect_prompts)}"


def run(llm, **kwargs):
    return core.reflexion_run(llm, llm, llm, core.Task("do the thing"), **kwargs)


def memory_lines(prompt):
    return [line[2:] for line in prompt.split("TASK:")[0].splitlines() if line.startswith("- ")]


def test_passes_first_try_without_reflecting():
    llm = ScriptedLLM(pass_on=1)
    ok, memory, attempts = run(llm, trials=4)
    assert ok and memory == [] and len(attempts) == 1
    assert attempts[0].answer == "answer 1" and attempts[0].trajectory == "1) step for try 1"
    assert attempts[0].reflection is None and llm.reflect_prompts == []
    assert "REFLECTIONS: none" in llm.actor_prompts[0]


def test_reflections_are_carried_into_later_trials_and_run_stops_on_pass():
    llm = ScriptedLLM(pass_on=3)
    ok, memory, attempts = run(llm, trials=5, omega=3)
    assert ok and len(attempts) == 3 and llm.judge_calls == 3
    assert [memory_lines(p) for p in llm.actor_prompts] == [
        [], ["REFLECTION-1"], ["REFLECTION-1", "REFLECTION-2"]]
    assert [a.reflection for a in attempts] == ["REFLECTION-1", "REFLECTION-2", None]
    assert memory == ["REFLECTION-1", "REFLECTION-2"]


def test_reflector_sees_the_failed_answer_trajectory_and_feedback():
    llm = ScriptedLLM(pass_on=2)
    run(llm, trials=2)
    prompt = llm.reflect_prompts[0]
    assert "answer 1" in prompt and "1) step for try 1" in prompt
    assert "missing" in prompt and "- fix it" in prompt


def test_memory_window_keeps_only_the_most_recent_omega_reflections():
    llm = ScriptedLLM()
    ok, memory, attempts = run(llm, trials=5, omega=2)
    assert not ok and len(attempts) == 5
    assert [memory_lines(p) for p in llm.actor_prompts] == [
        [], ["REFLECTION-1"], ["REFLECTION-1", "REFLECTION-2"],
        ["REFLECTION-2", "REFLECTION-3"], ["REFLECTION-3", "REFLECTION-4"]]
    assert memory == ["REFLECTION-3", "REFLECTION-4"]


def test_omega_zero_means_no_memory_and_no_reflection_calls():
    llm = ScriptedLLM()
    ok, memory, attempts = run(llm, trials=3, omega=0)
    assert not ok and memory == [] and llm.reflect_prompts == []
    assert all("REFLECTIONS: none" in p for p in llm.actor_prompts)
    assert all(a.reflection is None for a in attempts)


def test_no_reflection_is_generated_after_the_final_failed_trial():
    llm = ScriptedLLM()
    ok, _memory, attempts = run(llm, trials=3, omega=3)
    assert not ok and len(llm.reflect_prompts) == 2
    assert [a.reflection for a in attempts] == ["REFLECTION-1", "REFLECTION-2", None]


def test_on_trial_reports_each_attempt_with_the_memory_the_actor_saw():
    seen_by_trial = []
    llm = ScriptedLLM(pass_on=2)
    core.reflexion_run(llm, llm, llm, core.Task("t"), trials=3,
                       on_trial=lambda t, att, seen: seen_by_trial.append((t, att.eval.passed, seen)))
    assert seen_by_trial == [(1, False, []), (2, True, ["REFLECTION-1"])]


# ----------------------------------------------------------------- actor output
def test_actor_answer_is_plain_text_even_when_it_contains_structure():
    raw = 'TRAJECTORY:\n1) plan\n2) check totals\nANSWER:\nT-24 | Objective: prepare\n{"Medical": 30}\nRisks:\n- a'
    answer, trajectory = core.parse_actor_output(raw)
    assert answer == 'T-24 | Objective: prepare\n{"Medical": 30}\nRisks:\n- a'
    assert trajectory == "1) plan\n2) check totals"


def test_actor_request_does_not_force_json_output():
    calls = []
    llm = SimpleNamespace(call=lambda system, user, **kw: calls.append(kw) or "TRAJECTORY:\n1) x\nANSWER:\ny")
    assert core.actor(llm, core.Task("t"), []) == ("y", "1) x")
    assert not calls[0].get("json_object")


@pytest.mark.parametrize("raw", ["just an answer with no headers", "TRAJECTORY:\n1) x\nANSWER:\n", '{"responsePlan": {"a": 1}}'])
def test_actor_format_miss_falls_back_to_raw_text_and_is_marked(raw):
    answer, trajectory = core.parse_actor_output(raw)
    assert answer == raw.strip() and trajectory.startswith("PARSE_ERROR")


def test_loop_survives_an_actor_format_miss():
    llm = ScriptedLLM(pass_on=1, actor_reply="free text")
    ok, _memory, attempts = run(llm, trials=1)
    assert ok and attempts[0].answer == "free text" and attempts[0].trajectory.startswith("PARSE_ERROR")


# ------------------------------------------------------------------ JSON parsing
@pytest.mark.parametrize("raw,expected", [
    ('{"passed": true}', {"passed": True}),
    ('```json\n{"passed": false}\n```', {"passed": False}),
    ('Here is my verdict: {"passed": true} Hope that helps.', {"passed": True}),
    ('{"passed": false, "feedback": "unbalanced } brace and { another"}',
     {"passed": False, "feedback": "unbalanced } brace and { another"}),
    ('Note {not json} then {"passed": true}', {"passed": True}),
    ('{"passed": true, "must_fix": ["a",],}', {"passed": True, "must_fix": ["a"]}),      # repaired
    ('{"passed": true, "nested": {"k": [1, 2]}}', {"passed": True, "nested": {"k": [1, 2]}}),
])
def test_parse_json_object(raw, expected):
    assert core.parse_json_object(raw, required_keys=("passed",)) == expected


@pytest.mark.parametrize("raw", ["", "no json here", "[1, 2]", '{"other": 1}', '{"passed": tru', '"passed"'])
def test_parse_json_object_rejects(raw):
    assert core.parse_json_object(raw, required_keys=("passed",)) is None


def test_valid_json_is_not_altered_by_the_trailing_comma_repair():
    raw = '{"passed": false, "feedback": "use [a, ] and {b, } literally"}'
    assert core.parse_json_object(raw)["feedback"] == "use [a, ] and {b, } literally"


def test_judge_feedback_with_braces_is_parsed():
    llm = SimpleNamespace(call=lambda *a, **k: '{"passed": false, "must_fix": [], "feedback": "write {x} not }"}')
    result = core.judge(llm, core.Task("t"), "a")
    assert not result.passed and result.feedback == "write {x} not }"


def test_judge_gets_room_for_a_full_verdict():
    caps = []
    llm = SimpleNamespace(call=lambda *a, **k: caps.append(k["max_tokens"]) or PASS)
    core.judge(llm, core.Task("t"), "a")
    assert caps[0] >= 500


def test_prompts_keep_literal_braces_from_task_and_answer():
    prompts = []
    llm = SimpleNamespace(call=lambda system, user, **k: prompts.append(user) or PASS)
    core.judge(llm, core.Task("return {name} and {{x}}"), "answer with {braces}")
    assert "return {name} and {{x}}" in prompts[0] and "answer with {braces}" in prompts[0]


# --------------------------------------------------------------------- LLM + CLI
class FakeClient:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(output_text=self.replies.pop(0))


def test_llm_uses_the_injected_client():
    client = FakeClient(["  hi  "])
    assert core.LLM("some-model", client).call("sys", "user", json_object=True) == "hi"
    request = client.requests[0]
    assert request["model"] == "some-model" and request["text"] == {"format": {"type": "json_object"}}
    assert [m["role"] for m in request["input"]] == ["system", "user"]


def test_cli_trace_shows_fail_reflection_and_pass(capsys):
    client = FakeClient([
        "TRAJECTORY:\n1) draft\nANSWER:\nfirst draft\nline two", FAIL, "I skipped the total; next time I will add it.",
        "TRAJECTORY:\n1) redo\nANSWER:\nsecond draft", PASS,
    ])
    assert core.main(["--task", "Write a plan\nwith details", "--max-trials", "3"], client=client) is True
    out = capsys.readouterr().out
    assert "=== Trial 1 ===" in out and "=== Trial 2 ===" in out and "=== Trial 3 ===" not in out
    assert "FAIL. missing" in out and "- fix it" in out
    assert "Reflect   I skipped the total; next time I will add it." in out
    assert "Memory    1 reflection(s) in the actor prompt" in out
    assert "Answer    2 lines, 20 chars. Starts: first draft" in out
    assert "PASS. ok" in out and "Result: PASSED after 2 trial(s)" in out
    assert max(len(line) for line in out.splitlines()) <= 110
    assert "- I skipped the total; next time I will add it." in client.requests[3]["input"][1]["content"]


def test_cli_reports_failure_and_can_print_the_final_answer(capsys):
    client = FakeClient(["TRAJECTORY:\n1) x\nANSWER:\nonly try", FAIL])
    assert core.main(["--max-trials", "1", "--show-answer"], client=client) is False
    out = capsys.readouterr().out
    assert "Result: NOT PASSED after 1 trial(s)" in out and out.rstrip().endswith("only try")
