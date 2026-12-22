"""Offline tests for the generate -> extract -> execute -> grade pipeline (fake model)."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("pot_review_pipeline", Path(__file__).resolve().parents[1] / "program_of_thought.py")
pot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pot
spec.loader.exec_module(pot)


class FakeModel:
    """Returns a scripted reply per method; records the prompts it was given."""

    def __init__(self, pot_reply="", cot_reply=""):
        self.replies = {pot.POT_SYSTEM_PROMPT: pot_reply, pot.COT_SYSTEM_PROMPT: cot_reply}
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        return self.replies[messages[0]["content"]]


def test_solve_runs_the_generated_program():
    model = FakeModel("```python\nprice = 80\nanswer = price * 0.85 - 7\n```")
    r = pot.solve(model, "What is the final price?", "61")
    assert (r.method, r.pred, r.exec_status, r.correct) == ("pot", "61.0", "ok", True)
    assert r.code == "price = 80\nanswer = price * 0.85 - 7"
    assert model.calls[0][-1] == {"role": "user", "content": "What is the final price?"}


def test_solve_grades_float_arithmetic_as_correct():
    r = pot.solve(FakeModel("```python\nanswer = 100 * 1.1\n```"), "q", "110")
    assert r.pred == "110.00000000000001" and r.correct


def test_solve_reports_wrong_answers_and_failures():
    assert not pot.solve(FakeModel("```python\nanswer = 41\n```"), "q", "42").correct
    r = pot.solve(FakeModel("```python\nanswer = 1 / 0\n```"), "q", "42")
    assert (r.pred, r.exec_status, r.correct) == (None, "error", False)


def test_solve_no_code_path_does_not_execute_anything():
    r = pot.solve(FakeModel("I think the answer is forty-two."), "q", "42")
    assert (r.code, r.pred, r.exec_status, r.correct) == (None, None, "no_code", False)


def test_cot_baseline_parses_the_final_answer():
    r = pot.solve_cot(FakeModel(cot_reply="80 * 0.85 = 68. 68 - 7 = 61.\nThe answer is 61."), "q", "61")
    assert (r.method, r.code, r.pred, r.exec_status, r.correct) == ("cot", None, "61", "ok", True)
    r = pot.solve_cot(FakeModel(cot_reply="I am not sure."), "q", "61")
    assert (r.pred, r.exec_status, r.correct) == (None, "no_answer", False)


def test_both_methods_use_the_same_fewshot_questions():
    for method in ("pot", "cot"):
        users = [m["content"] for m in pot.build_messages("Q?", method) if m["role"] == "user"]
        assert users == [q for q, _code, _rationale in pot.FEWSHOT] + ["Q?"]


def test_fewshot_programs_and_rationales_agree():
    for _q, code, rationale in pot.FEWSHOT:
        pred, status = pot.execute_code(code)
        assert status == "ok" and pot.is_correct(pred, pot.extract_cot_answer(rationale))


def test_evaluate_writes_one_row_per_item_and_method(tmp_path, capsys):
    model = FakeModel("```python\nanswer = 2 + 3\n```", "2 + 3 = 6. The answer is 6.")
    out = tmp_path / "results.jsonl"
    correct, statuses = pot.evaluate(model, [("q1", "5"), ("q2", "6")], ["cot", "pot"], str(out))
    assert correct == {"cot": 1, "pot": 1}
    assert statuses == {"cot": {"ok": 2}, "pot": {"ok": 2}}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["index"], r["method"], r["correct"]) for r in rows] == [
        (0, "cot", False), (0, "pot", True), (1, "cot", True), (1, "pot", False)]
    assert len(capsys.readouterr().out.splitlines()) == 4


def test_parallel_workers_keep_item_order_and_totals(tmp_path):
    class EchoModel:
        """Answers 'What is N?' with N (PoT) or N + 1 (CoT), whatever the call order."""

        def generate(self, messages):
            n = int(messages[-1]["content"].split()[-1].rstrip("?"))
            if messages[0]["content"] == pot.POT_SYSTEM_PROMPT:
                return f"```python\nanswer = {n}\n```"
            return f"The answer is {n + 1}."

    data = [(f"What is {n}?", str(n)) for n in range(12)]
    out = tmp_path / "results.jsonl"
    correct, _statuses = pot.evaluate(EchoModel(), data, ["cot", "pot"], str(out), workers=4)
    assert correct == {"cot": 0, "pot": 12}
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["index"], r["method"], r["gold"]) for r in rows] == [
        (i, m, str(i)) for i in range(12) for m in ("cot", "pot")]


def test_workers_above_one_need_the_openai_backend(monkeypatch):
    monkeypatch.setattr(pot, "PoTModel", lambda *a, **k: pytest.fail("model must not load"))
    with pytest.raises(SystemExit):
        pot.main(["--workers", "4"])


def test_demo_prints_question_program_result_and_verdict(capsys):
    model = FakeModel("```python\ntotal = 2 * 3 + 1 * 2\nanswer = total * 0.9\n```",
                      "6 + 2 = 8. 8 * 0.9 = 7.4. The answer is 7.4.")
    pot.run_demo(model, ["cot", "pot"], exec_timeout=10)
    out = capsys.readouterr().out
    assert pot.DEMO_QUESTION in " ".join(out.split()) and "answer = total * 0.9" in out
    assert max(len(line) for line in out.splitlines()) <= 110
    assert "parsed answer -> 7.4   INCORRECT" in out
    assert "answer -> 7.2   status=ok   CORRECT" in out


class FakeOpenAIClient:
    def __init__(self, reply):
        self.reply, self.requests = reply, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def test_openai_backend_has_the_same_interface_as_the_local_model():
    client = FakeOpenAIClient("```python\nanswer = 6 * 7\n```")
    model = pot.OpenAIModel("gpt-test", temperature=0.0, max_new_tokens=64, client=client)
    r = pot.solve(model, "What is six times seven?", "42")
    assert (r.pred, r.exec_status, r.correct) == ("42", "ok", True)
    request = client.requests[0]
    assert request["messages"] == pot.build_messages("What is six times seven?", "pot")
    assert (request["model"], request["temperature"], request["max_tokens"]) == ("gpt-test", 0.0, 64)


def test_openai_backend_handles_an_empty_reply():
    model = pot.OpenAIModel("gpt-test", 0.0, 64, client=FakeOpenAIClient(None))
    assert pot.solve(model, "q", "1").exec_status == "no_code"


def test_backend_selects_the_default_model_and_never_builds_the_local_one(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(pot, "PoTModel", lambda *a, **k: pytest.fail("local model must not load"))
    monkeypatch.setattr(pot, "OpenAIModel", lambda name, *a, **k: built.append(name) or FakeModel(
        "```python\nanswer = 7.2\n```", "The answer is 7.2."))
    pot.main(["--backend", "openai", "--demo"])
    pot.main(["--backend", "openai", "--model", "other", "--demo", "--method", "pot"])
    assert built == ["gpt-4o-mini", "other"] and "torch" not in sys.modules
    assert capsys.readouterr().out.count("CORRECT") == 3


def test_num_samples_zero_is_rejected_before_loading_a_model(monkeypatch):
    monkeypatch.setattr(pot, "PoTModel", lambda *a, **k: pytest.fail("model must not load"))
    with pytest.raises(SystemExit):
        pot.main(["--num-samples", "0"])


def test_parse_rows_reads_both_dataset_formats():
    gsm8k = ['{"question": "Q1", "answer": "2 + 2 = <<2+2=4>>4\\n#### 4"}', ""]
    hard = ['{"input": "Q1 with 4933828", "code": "ignored", "target": -9867630.0}']
    assert pot.parse_rows("gsm8k", gsm8k) == [("Q1", "4")]
    assert pot.parse_rows("gsm-hard", hard) == [("Q1 with 4933828", "-9867630.0")]
    assert pot.is_correct("-9867630", "-9867630.0")


def test_generated_program_can_import_installed_packages_but_not_the_working_directory():
    # json is standard library; the isolated interpreter must still find it, and
    # a module name that only exists in the caller's directory must not resolve.
    assert pot.execute_code("import json\nanswer = len(json.dumps([1, 2]))") == ("6", "ok")
    assert pot.execute_code("import test_pipeline\nanswer = 1")[1] == "error"
