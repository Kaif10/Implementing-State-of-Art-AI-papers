from dataclasses import dataclass
import argparse
import json
import re
import textwrap
from typing import Callable


@dataclass
class Task:
    instruction: str
    context: str = ""


@dataclass
class EvalResult:
    passed: bool
    feedback: str


@dataclass
class Attempt:
    answer: str
    trajectory: str
    eval: EvalResult
    reflection: str | None = None



# LLM

class LLM:
    def __init__(self, model: str, client=None):
        if client is None:
            from openai import OpenAI  # reads OPENAI_API_KEY from the environment
            client = OpenAI()
        self.model = model
        self.client = client

    def call(self, system: str, user: str, *, temperature=0.0, max_tokens=500, json_object=False) -> str:
        text_arg = {"format": {"type": "json_object"}} if json_object else None
        r = self.client.responses.create(
            model=self.model,
            input=[{"role": "system", "content": system},
                   {"role": "user", "content": user}],
            text=text_arg,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        return (r.output_text or "").strip()


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _json_objects(text: str):
    """Yield every JSON object that starts at a '{' in text, outermost first.

    Uses the real JSON decoder, so braces inside string values are handled and
    prose before or after the object is ignored.
    """
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            obj, _end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def _clean_json(text: str) -> str:
    # Remove trailing commas before } or ]
    return re.sub(r",\s*([}\]])", r"\1", text)


def parse_json_object(raw: str, required_keys: tuple[str, ...] = ()) -> dict | None:
    if not raw:
        return None
    text = _strip_code_fences(raw)
    # The trailing-comma repair can also alter string values, so it is only
    # tried when the text does not parse as it is.
    for candidate in (text, _clean_json(text)):
        for obj in _json_objects(candidate):
            if all(k in obj for k in required_keys):
                return obj
    return None

# Roles.

# Actor
# The actor replies in two plain-text sections rather than JSON. With JSON
# output, a task that asks for a structured deliverable (a plan, a table) made
# the model nest the deliverable as a JSON object, or drop the schema keys
# altogether, so the "answer" was no longer the text the task asked for.
_ACTOR_SECTIONS = re.compile(r"^TRAJECTORY:\s*(.*?)\s*^ANSWER:\s*(.*)", re.DOTALL | re.MULTILINE)


def parse_actor_output(raw: str) -> tuple[str, str]:
    """Split the actor reply into (answer, trajectory); raw text on a format miss."""
    m = _ACTOR_SECTIONS.search(raw)
    if not m or not m.group(2).strip():
        return raw.strip(), "PARSE_ERROR: actor reply did not follow the TRAJECTORY/ANSWER format"
    return m.group(2).strip(), m.group(1).strip()


def actor(llm: LLM, task: Task, memory: list[str]) -> tuple[str, str]:
    mem = ""
    if memory:
        mem = "REFLECTIONS (lessons from prior failed attempts):\n" + "\n".join(f"- {m}" for m in memory)
    else:
        mem = "REFLECTIONS: none"

    user = textwrap.dedent("""\
    {mem}

    TASK:
    {instruction}

    CONTEXT:
    {context}

    Solve the task. Treat the reflections as distilled lessons to avoid repeating mistakes,
    but do not mention them in the answer.
    First write a brief, high-level trajectory (3-7 steps). Then give the final answer.

    Reply in exactly this format, with both headers on their own lines:
    TRAJECTORY:
    1) ...
    2) ...
    ANSWER:
    <the final answer as plain text, exactly as it should be delivered>
    """).format(mem=mem, instruction=task.instruction, context=task.context)
    raw = llm.call(
        "You are the Actor, an expert problem solver. Follow the task and constraints exactly.",
        user,
        temperature=0.7,
        max_tokens=2000,
    )
    return parse_actor_output(raw)


#Judge (The original paper uses different hard evaluation criteria for each task; here we use a generic LLM based evaluator)
def judge(llm: LLM, task: Task, answer: str) -> EvalResult:
    user = textwrap.dedent("""\
    You are grading whether the CANDIDATE ANSWER fully satisfies the TASK and any constraints in the CONTEXT.

    TASK:
    {instruction}

    CONTEXT:
    {context}

    CANDIDATE ANSWER:
    {answer}

    Decide PASS/FAIL. Be strict:
    - FAIL if any required constraint is missing or violated.
    - FAIL if the answer contradicts the task or context.
    - If information is insufficient to verify a requirement, FAIL and say what is missing.
    - Do NOT invent extra requirements beyond what is stated.

    Output ONLY valid JSON exactly in this schema:
    {{
      "passed": true/false,
      "must_fix": ["...","..."],
      "feedback": "one short paragraph"
    }}
    Rules: JSON only, no extra keys, double quotes, no trailing commas.

    Notes:
    - If passed=false, must_fix must list the concrete problems to fix.
    - Be strict and specific.
    """).format(instruction=task.instruction, context=task.context, answer=answer)
    # A verdict cut off by the token limit is invalid JSON and fails closed,
    # so the cap leaves room for several must_fix items.
    raw = llm.call("You are the Evaluator. Judge only against the task and context, and output JSON only.",
        user, temperature=0.0, max_tokens=600, json_object=True)


    obj = parse_json_object(raw, required_keys=("passed",))
    if not obj or type(obj.get("passed")) is not bool:
        return EvalResult(False, "Evaluator output must contain a JSON boolean 'passed'.")
    passed = obj["passed"]
    must_fix = obj.get("must_fix", [])
    feedback = obj.get("feedback", "")
    if not isinstance(feedback, str) or not isinstance(must_fix, list) or any(
        not isinstance(item, str) for item in must_fix
    ):
        return EvalResult(False, "Evaluator feedback or must_fix has an invalid type.")

    # fold must_fix into feedback so your reflector sees it even if you keep EvalResult simple
    if (not passed) and must_fix:
        feedback = feedback.strip() + "\nMust fix:\n- " + "\n- ".join(str(x) for x in must_fix)

    return EvalResult(passed, feedback)


# reflector agent
def reflect(llm: LLM, task: Task, trajectory: str, answer: str, ev: EvalResult) -> str:
    user = textwrap.dedent("""\
    TASK:
    {instruction}

    TRAJECTORY (step history):
    {trajectory}

    ANSWER:
    {answer}

    EVALUATOR FEEDBACK:
    {feedback}

    Write a concise self-reflection in first person:
    - what went wrong (if anything)
    - a generalized lesson that would help on similar tasks
    - the concrete change for the next attempt
    Keep it brief (2-4 sentences).
    Output ONLY the reflection.
    """).format(instruction=task.instruction, trajectory=trajectory, answer=answer, feedback=ev.feedback)
    return llm.call(
        "You are the Self-Reflector. Be concise, actionable, and generalize lessons.",
        user,
        temperature=0.0,
        max_tokens=160,
    )


# Entire Reflexion loop (core)

def reflexion_run(actor_llm: LLM, judge_llm: LLM, reflect_llm: LLM, task: Task, *, trials: int = 4, omega: int = 3,
                  on_trial: Callable[[int, Attempt, list[str]], None] | None = None):
    """Run up to `trials` attempts; return (passed, memory, attempts).

    The actor sees the most recent `omega` reflections; omega=0 means no
    memory (plain retries, no reflection calls). No reflection is generated
    after the last trial, since no attempt would read it. `on_trial(t,
    attempt, memory_seen_by_actor)` is called after each trial.
    """
    memory: list[str] = []
    attempts: list[Attempt] = []

    for t in range(1, trials + 1):
        seen = list(memory)
        ans, traj = actor(actor_llm, task, seen)
        ev = judge(judge_llm, task, ans)
        att = Attempt(answer=ans, trajectory=traj, eval=ev)
        attempts.append(att)

        if not ev.passed and t < trials and omega > 0:
            att.reflection = reflect(reflect_llm, task, traj, ans, ev)
            memory = (memory + [att.reflection])[-omega:]
        if on_trial:
            on_trial(t, att, seen)
        if ev.passed:
            return True, memory, attempts

    return False, memory, attempts


# Demo Run

DEFAULT_TASK = (
    "Design a 48-hour emergency response plan for a coastal city facing a major hurricane landfall.\n\n"
    "Output requirements:\n"
    "- Use exactly 8 time blocks labeled: T-24, T-18, T-12, T-6, T+0, T+6, T+12, T+18\n"
    "- For each block include: Objective, 2-3 Actions, Lead agency\n"
    "- Include at least 3 decision triggers written as IF/THEN\n"
    "- Include a resource table with totals that sum to exactly 120 units across: Medical, Shelter, Power, Transport\n"
    "- Include a communication plan with exactly 4 channels\n"
    "- End with a 3-item risk/mitigation list\n"
    "- Output ONLY the plan (no preamble)"
)


def _block(label: str, text: str, width: int = 106) -> str:
    """Wrap text under a fixed-width label so the trace stays within the terminal."""
    lines = []
    for paragraph in text.splitlines():
        lines += textwrap.wrap(paragraph, width - 10) or [""]
    return "\n".join(f"{label if i == 0 else '':<10}{line}" for i, line in enumerate(lines or [""]))


def print_trial(t: int, att: Attempt, seen: list[str]) -> None:
    lines = att.answer.splitlines() or [""]
    print(f"\n=== Trial {t} ===")
    print(_block("Memory", f"{len(seen)} reflection(s) in the actor prompt"))
    print(_block("Answer", f"{len(lines)} lines, {len(att.answer)} chars. Starts: {textwrap.shorten(lines[0], 60)}"))
    print(_block("Judge", ("PASS. " if att.eval.passed else "FAIL. ") + att.eval.feedback))
    if att.reflection:
        print(_block("Reflect", att.reflection))


def main(argv: list[str] | None = None, client=None) -> bool:
    ap = argparse.ArgumentParser(description="Reflexion: actor -> evaluator -> self-reflection -> retry.")
    ap.add_argument("--task", default=DEFAULT_TASK, help="Task instruction for the actor.")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--max-trials", type=int, default=5)
    ap.add_argument("--omega", type=int, default=3, help="Reflections kept in memory; 0 = no memory.")
    ap.add_argument("--show-answer", action="store_true", help="Print the final answer in full.")
    args = ap.parse_args(argv)
    if args.max_trials < 1 or args.omega < 0:
        ap.error("--max-trials must be at least 1 and --omega at least 0")

    llm = LLM(args.model, client)
    print(_block("Task", args.task.splitlines()[0]))
    print(_block("Setup", f"{args.model} as actor, evaluator and reflector | max trials {args.max_trials} | omega {args.omega}"))

    ok, _memory, attempts = reflexion_run(llm, llm, llm, Task(args.task), trials=args.max_trials,
                                          omega=args.omega, on_trial=print_trial)
    print(f"\nResult: {'PASSED' if ok else 'NOT PASSED'} after {len(attempts)} trial(s)")
    if args.show_answer:
        print("\n" + attempts[-1].answer)
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 2)
