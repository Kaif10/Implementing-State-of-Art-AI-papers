import sys
from pathlib import Path
import httpx
import openai
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coa.coa as core
from coa import llm
from coa.coa import _choose_order_indices, majority_vote, run_multipath, run_single_path

class Encoder:
    def encode(self, text): return list(text)
    def decode(self, tokens): return "".join(tokens)

# Three 8-character sentences; run_args() leaves a chunk budget of 10 so each is its own chunk.
DOC = "Aaa bbb. Ccc ddd. Eee fff."
CHUNKS = ["Aaa bbb.", "Ccc ddd.", "Eee fff."]
TEMPLATES = dict(
    WORKER_QUERY="W{i}|{chunk}|{prev_cu}|{query}",
    WORKER_NONQUERY="S{i}|{chunk}|{prev_cu}",
    MANAGER_QUERY="M|{task_requirements}|{final_cu}|{query}",
    MANAGER_NONQUERY="N|{task_requirements}|{final_cu}",
    JUDGE_PROMPT="J|{task_requirements}|{query}|{candidates}",
)

@pytest.fixture
def prompts(monkeypatch):
    """Short templates and a scripted LLM that echoes which prompt it answered."""
    for name, template in TEMPLATES.items():
        monkeypatch.setattr(core.P, name, template)
    seen = []
    def generate(client, model, prompt, **kwargs):
        seen.append(prompt)
        return f"out{len(seen)}"
    monkeypatch.setattr(core, "generate", generate)
    return seen

def run_args(query="q?", **kwargs):
    template = TEMPLATES["WORKER_QUERY" if query else "WORKER_NONQUERY"]
    buffer = 100 - len(template) - len(query) - 10
    args = dict(model="fake", enc=Encoder(), x=DOC, task_requirements="req", query=query, k=100, prev_cu_token_buffer=buffer)
    args.update(kwargs)
    return args

def single(**kwargs):
    return run_single_path(object(), **run_args(**kwargs))

def test_each_worker_receives_previous_cu_and_manager_gets_last(prompts):
    r = single()
    assert prompts == [
        "W1|Aaa bbb.||q?",
        "W2|Ccc ddd.|out1|q?",
        "W3|Eee fff.|out2|q?",
        "M|req|out3|q?",
    ]
    assert r["chunks_used"] == CHUNKS
    assert r["communication_units"] == ["", "out1", "out2", "out3"]
    assert r["final_cu"] == "out3"
    assert r["answer"] == "out4"

def test_rtl_reads_chunks_in_reverse(prompts):
    r = single(order="rtl")
    assert r["chunks_used"] == CHUNKS[::-1]
    assert prompts[0] == "W1|Eee fff.||q?"
    assert prompts[2] == "W3|Aaa bbb.|out2|q?"

def test_non_query_task_uses_non_query_templates(prompts):
    single(query="")
    assert prompts[0] == "S1|Aaa bbb.|"
    assert prompts[-1] == "N|req|out3"

def test_previous_cu_is_trimmed_to_cap(prompts, monkeypatch):
    monkeypatch.setattr(core, "generate", lambda c, m, prompt, **kw: prompts.append(prompt) or "abcdefgh")
    single(max_prev_cu_tokens=4)
    assert prompts[1] == "W2|Ccc ddd.|abgh|q?"

@pytest.mark.parametrize("text", ["", "   \n"])
def test_empty_input_rejected_before_api(prompts, text):
    with pytest.raises(ValueError, match="empty"):
        single(x=text)
    assert prompts == []

def test_permutations_are_distinct_and_wrap_at_factorial():
    perms = [_choose_order_indices(3, "perm", seed=0, perm_index=j) for j in range(6)]
    assert sorted(perms) == [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
    assert _choose_order_indices(3, "perm", seed=0, perm_index=6) == perms[0]
    assert perms == [_choose_order_indices(3, "perm", seed=0, perm_index=j) for j in range(6)]
    assert _choose_order_indices(1, "perm", seed=0, perm_index=4) == [0]

def test_majority_vote_normalizes_and_breaks_ties_by_first():
    assert majority_vote(["Tier 2", "tier 4.", "Tier  4", "TIER 4"]) == "tier 4."
    assert majority_vote(["4", "5", "5.", " 4 "]) == "4"
    assert majority_vote(["a", "b"]) == "a"
    assert majority_vote([]) == ""

def multi(**kwargs):
    return run_multipath(object(), **run_args(**kwargs))

@pytest.mark.parametrize("kwargs", [dict(mode="bidir", selector="vote"), dict(mode="perm5", selector="best")])
def test_invalid_selector_rejected_before_api(prompts, kwargs):
    with pytest.raises(ValueError, match="selector|majority"):
        multi(**kwargs)
    assert prompts == []

def test_bidir_judge_answers_from_selected_cu(prompts, monkeypatch):
    def generate(client, model, prompt, **kwargs):
        prompts.append(prompt)
        if prompt.startswith("J|"):
            return "path_2\nfinal answer\nsecond line"
        return "cu-" + prompt.split("|")[1] if prompt[0] == "W" else "ans"
    monkeypatch.setattr(core, "generate", generate)
    r = multi(mode="bidir", selector="judge")
    assert r["path_final_cus"] == ["cu-Eee fff.", "cu-Aaa bbb."]
    assert prompts[-1] == "J|req|q?|path_1:\ncu-Eee fff.\n\npath_2:\ncu-Aaa bbb."
    assert r["final"] == "final answer\nsecond line"

def test_judge_output_without_path_line_is_returned_whole(prompts, monkeypatch):
    monkeypatch.setattr(core, "generate", lambda c, m, prompt, **kw: "just the answer")
    assert multi(mode="bidir", selector="judge")["final"] == "just the answer"

def test_perm5_runs_five_distinct_orders_and_votes(prompts, monkeypatch):
    orders = []
    def generate(client, model, prompt, **kwargs):
        if prompt.startswith("W1|"):
            orders.append([])
        if prompt[0] == "W":
            orders[-1].append(prompt.split("|")[1])
            return "cu"
        return "Tier 4" if len(orders) % 2 else "tier 4."
    monkeypatch.setattr(core, "generate", generate)
    r = multi(mode="perm5", selector="vote")
    assert len(orders) == 5
    assert len({tuple(o) for o in orders}) == 5
    assert all(sorted(o) == CHUNKS for o in orders)
    assert r["final"] == "Tier 4"

def test_perm5_does_not_repeat_orders_on_short_input(prompts):
    r = multi(mode="perm5", selector="vote", x="Aaa bbb. Ccc ddd.")
    assert len(r["path_answers"]) == 2
    assert {p.split("|")[1] for p in prompts if p.startswith("W1|")} == {"Aaa bbb.", "Ccc ddd."}

def test_self5_requires_sampling_temperature(prompts):
    with pytest.raises(ValueError, match="self_consistency_temperature"):
        multi(mode="self5", selector="vote")
    assert prompts == []

class Responses:
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0
    def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return type("Resp", (), {"output_text": " ok "})()

def api_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", "http://test"))
    return cls("boom", response=response, body=None)

def test_generate_retries_transient_errors_only():
    transient = Responses([api_error(openai.RateLimitError, 429), api_error(openai.InternalServerError, 500)])
    client = type("Client", (), {"responses": transient})()
    assert llm.generate(client, "m", "p", temperature=0, max_output_tokens=5, retries=2, retry_sleep_s=0) == "ok"
    assert transient.calls == 3

    auth = Responses([api_error(openai.AuthenticationError, 401)] * 3)
    client = type("Client", (), {"responses": auth})()
    with pytest.raises(openai.AuthenticationError):
        llm.generate(client, "m", "p", temperature=0, max_output_tokens=5, retries=2, retry_sleep_s=0)
    assert auth.calls == 1

def test_generate_raises_after_retries_exhausted():
    failing = Responses([api_error(openai.RateLimitError, 429)] * 2)
    client = type("Client", (), {"responses": failing})()
    with pytest.raises(openai.RateLimitError):
        llm.generate(client, "m", "p", temperature=0, max_output_tokens=5, retries=1, retry_sleep_s=0)
    assert failing.calls == 2
