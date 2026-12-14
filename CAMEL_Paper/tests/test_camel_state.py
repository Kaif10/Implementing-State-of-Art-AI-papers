import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agents
from agents import ChatAgent, OpenAIChatClient, ChatMessage
from session import (
    AiSocietyConfig,
    CamelRolePlay,
    CodeConfig,
    TerminationConfig,
    assistant_is_instructing,
    is_task_done,
    parse_instruction,
)

INSTRUCT = "Instruction: Solve\nInput: None"

class Model:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
    def complete(self, messages):
        self.calls.append(list(messages))
        return next(self.replies)

def make_session(user_replies, assistant_replies, **term):
    user = ChatAgent(Model(user_replies), "user")
    assistant = ChatAgent(Model(assistant_replies), "assistant")
    return CamelRolePlay(assistant, user, "task", TerminationConfig(**term))

def test_client_reused(monkeypatch):
    created = []
    def factory(**kwargs):
        created.append(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]))))
    monkeypatch.setattr(agents, "OpenAI", factory)
    client = OpenAIChatClient("fake")
    for _ in range(2): assert client.complete([ChatMessage("user", "hi")]) == "ok"
    assert len(created) == 1

def test_done_stops_without_extra_assistant_call():
    session = make_session([INSTRUCT, "<CAMEL_TASK_DONE>"], ["Done"])
    assert len(session.run()) == 1
    assert session.assistant_agent.history[-1].content == "Done"
    assert session.termination_reason == "task_done"

@pytest.mark.parametrize("text", ["<CAMEL_TASK_DONE>", " <CAMEL_TASK_DONE>.", "Great work!\n<CAMEL_TASK_DONE>", "**<CAMEL_TASK_DONE>**"])
def test_done_token_detected_with_surrounding_text(text):
    assert is_task_done(text)
    session = make_session([text], [])
    assert session.run() == []
    assert session.termination_reason == "task_done"

def test_invalid_instructions_stop_at_limit():
    session = make_session(["hello"] * 3, ["reply"] * 2)
    assert len(session.run()) == 2
    assert session.termination_reason == "user_no_instruct"

def test_no_instruct_counter_resets_on_valid_instruction():
    session = make_session(["hello", "hello", INSTRUCT, "hello", "hello", "hello"], ["reply"] * 5)
    assert len(session.run()) == 5
    assert session.termination_reason == "user_no_instruct"

@pytest.mark.parametrize("text, instruction, input_", [
    ("Instruction: Solve\nInput: None", "Solve", "None"),
    ("Instruction: Solve", "Solve", "None"),
    ("**Instruction:** Solve\n**Input:** data.csv", "Solve", "data.csv"),
    ("**Instruction**: Solve\n**Input**: None", "Solve", "None"),
    ("1. Instruction: Solve\n- Input: None", "Solve", "None"),
    ("Instruction:\nSolve the task\nInput:\nNone", "Solve the task", "None"),
    ("instruction: Write code\nwith tests\ninput: None", "Write code\nwith tests", "None"),
])
def test_parse_instruction_accepts_common_formats(text, instruction, input_):
    parsed = parse_instruction(text)
    assert (parsed.instruction, parsed.input) == (instruction, input_)

@pytest.mark.parametrize("text", ["hello", "Instruction:", "Input: None", "My instruction: do it", "<CAMEL_TASK_DONE>"])
def test_parse_instruction_rejects_non_instructions(text):
    assert parse_instruction(text) is None

def test_role_reversal_detected_on_any_line():
    assert assistant_is_instructing("Instruction: you do it")
    assert assistant_is_instructing("Solution: done.\nNext request.\n\n**Instruction:** now write tests\nInput: None")
    assert not assistant_is_instructing("Solution: follow the instruction: add numbers.\nNext request.")

def test_role_reversal_keeps_final_exchange():
    reversed_reply = "Solution: x\nInstruction: your turn"
    seen = []
    session = make_session([INSTRUCT, INSTRUCT], ["Solution: ok. Next request.", reversed_reply])
    turns = session.run(on_step=lambda u, a: seen.append((u, a)))
    assert session.termination_reason == "role_reversal"
    assert [t.assistant for t in turns] == ["Solution: ok. Next request.", reversed_reply]
    assert seen[-1] == (INSTRUCT, reversed_reply)

@pytest.mark.parametrize("max_messages, turns, user_calls, assistant_calls", [(4, 2, 2, 2), (3, 1, 2, 1), (0, 0, 0, 0)])
def test_max_messages_counts_both_roles(max_messages, turns, user_calls, assistant_calls):
    session = make_session([INSTRUCT] * 5, ["Solution: ok. Next request."] * 5, max_messages=max_messages)
    assert len(session.run()) == turns
    assert session.termination_reason == "max_messages"
    assert len(session.user_agent.model.calls) == user_calls
    assert len(session.assistant_agent.model.calls) == assistant_calls

def test_each_agent_sees_counterpart_as_user_role():
    session = make_session([INSTRUCT, "<CAMEL_TASK_DONE>"], ["Solution: ok. Next request."])
    session.run()
    assert [(m.role, m.content) for m in session.assistant_agent.history] == [
        ("system", "assistant"), ("user", INSTRUCT), ("assistant", "Solution: ok. Next request.")]
    assert [(m.role, m.content) for m in session.user_agent.history] == [
        ("system", "user"), ("assistant", INSTRUCT), ("user", "Solution: ok. Next request."), ("assistant", "<CAMEL_TASK_DONE>")]

def test_ai_society_prompts_are_filled_with_specified_task():
    model = Model(["  Build a moving-average bot.  "])
    cfg = AiSocietyConfig(assistant_role="Python Programmer", user_role="Stock Trader", preliminary_task="Make a bot", word_limit=20)
    session = CamelRolePlay.create_ai_society(model, cfg)
    spec_prompt = model.calls[0][-1].content
    assert "Python Programmer will help Stock Trader to complete: Make a bot." in spec_prompt
    assert "20 words or less" in spec_prompt
    assert session.specified_task == "Build a moving-average bot."
    assistant_sys, user_sys = session.assistant_agent.system_prompt, session.user_agent.system_prompt
    assert "Here is the task: Build a moving-average bot.." in assistant_sys and "Here is the task: Build a moving-average bot.." in user_sys
    assert "you are a\nPython Programmer and I am a\nStock Trader" in assistant_sys
    assert "you are a Stock Trader and I am a Python Programmer" in user_sys
    for prompt in (spec_prompt, assistant_sys, user_sys):
        assert not any(key in prompt for key in ("<ASSISTANT_ROLE>", "<USER_ROLE>", "<TASK>", "<WORD_LIMIT>"))

def test_code_prompts_are_filled_with_specified_task():
    model = Model(["Write add(a, b)."])
    session = CamelRolePlay.create_code(model, CodeConfig(domain="Finance", language="Python", preliminary_task="Add numbers"))
    assert "person working in Finance to complete using\nPython: Add numbers." in model.calls[0][-1].content
    for prompt in (session.assistant_agent.system_prompt, session.user_agent.system_prompt):
        assert "Here is the task: Write add(a, b).." in prompt
        assert "Python programming language" in prompt
        assert not any(key in prompt for key in ("<DOMAIN>", "<LANGUAGE>", "<TASK>"))
