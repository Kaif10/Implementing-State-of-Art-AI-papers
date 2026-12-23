"""Offline tests for the accuracy-vs-compute evaluation (fake forcer, no model)."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate as ev


class FakeForcer:
    """Answers correctly only when it is allowed at least 100 thinking tokens."""

    def __init__(self):
        self.calls = []

    def generate(self, question, num_ignore, max_thinking_tokens, answer_max_tokens, system_prompt):
        self.calls.append((question, num_ignore, max_thinking_tokens))
        enough = max_thinking_tokens >= 100
        used = min(max_thinking_tokens, 100) + 20 * num_ignore
        return SimpleNamespace(answer="The answer is 18." if enough else "I am not sure.",
                               thinking_tokens=used, waits_injected=num_ignore,
                               capped=not enough)


def test_number_parsing_and_grading():
    assert ev.is_correct("So she makes $1,234.50 in total.", "1234.5")
    assert ev.is_correct("3 apples, then 18", "18")
    assert not ev.is_correct("18 apples, then 3", "18")
    assert not ev.is_correct("no number here", "18")


def test_boxed_final_answer_wins_over_later_numbers():
    answer = "Step 1: 16 - 3 = 13.\n\\boxed{18}\nChecked against 3 other cases."
    assert ev.is_correct(answer, "18")
    assert ev.is_complete(answer)
    assert ev.is_correct("Total: \\boxed{\\$70,000}", "70000")
    # A cut-off answer has no box, so the last number is used and it is flagged.
    cut_off = "Profit = 200,000 - 130,000 ="
    assert not ev.is_complete(cut_off)
    assert not ev.is_correct(cut_off, "70000")


def test_parse_gsm8k_takes_the_answer_after_the_marker():
    line = json.dumps({"question": "Q", "answer": "16 - 3 = <<16-3=13>>13\n#### 13"})
    assert ev.parse_gsm8k([line, ""]) == [("Q", "13")]


def test_settings_cover_caps_then_waits():
    settings = ev.build_settings([32, 128], [0, 2], 2048)
    assert [s["name"] for s in settings] == ["cap=32", "cap=128", "waits=0", "waits=2"]
    assert settings[0] == {"name": "cap=32", "num_ignore": 0, "max_thinking_tokens": 32}
    assert settings[3] == {"name": "waits=2", "num_ignore": 2, "max_thinking_tokens": 2048}


def test_evaluate_runs_every_setting_on_the_same_questions(tmp_path):
    forcer = FakeForcer()
    data = [("q1", "18"), ("q2", "18"), ("q3", "7")]
    out = tmp_path / "rows.jsonl"
    summaries = ev.evaluate(forcer, data, ev.build_settings([32, 128], [1], 2048), out)

    assert [s["correct"] for s in summaries] == [0, 2, 2]
    assert summaries[0]["capped"] == 3 and summaries[1]["capped"] == 0
    assert summaries[2]["mean_thinking_tokens"] == 120
    assert summaries[2]["mean_waits_injected"] == 1
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 9
    assert [r["index"] for r in rows[:3]] == [0, 1, 2]
    assert {r["setting"] for r in rows} == {"cap=32", "cap=128", "waits=1"}
    assert [question for question, _, _ in forcer.calls[:3]] == ["q1", "q2", "q3"]


def test_demo_summary_has_one_row_per_budget():
    import demo

    runs = [{"waits_injected": 0, "thinking_tokens": 336, "capped": False, "answer": "Work...\n\n\\boxed{5}\n"},
            {"waits_injected": 2, "thinking_tokens": 769, "capped": True, "answer": "x" * 200}]
    lines = demo.summary(runs).splitlines()
    assert len(lines) == 3
    assert lines[1].endswith("\\boxed{5}") and "336" in lines[1]
    assert lines[2].endswith("...") and "True" in lines[2]
    assert demo.last_line("") == "(empty)"
    assert demo.last_line("\\boxed{7}\n\\]\n") == "\\boxed{7}"
    assert demo.last_line("So the total is 7.\n\\]\n") == "So the total is 7."


def test_start_offset_numbers_rows_from_the_first_question(tmp_path):
    out = tmp_path / "rows.jsonl"
    ev.evaluate(FakeForcer(), [("q1", "18"), ("q2", "7")], ev.build_settings([], [0], 2048), out, start=50)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["index"] for r in rows] == [50, 51]
