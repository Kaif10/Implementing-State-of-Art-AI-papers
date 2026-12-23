"""
Program of Thoughts (PoT) - minimal end-to-end implementation.

Reference: Chen et al., 2022, "Program of Thoughts Prompting: Disentangling
Computation from Reasoning for Numerical Reasoning Tasks" (https://arxiv.org/abs/2211.12588).

Core idea: instead of asking the LLM to do arithmetic itself (Chain of Thought),
we ask it to *write a Python program* that computes the answer, then we run that
program in a real Python interpreter. The LLM does the reasoning; the interpreter
does the computation. The paper's claim is comparative (PoT beats CoT), so this
script grades both methods on the same questions with the same model.

Usage:
    # One question: prints the question, the generated program, the executed
    # result and correct/incorrect (plus the CoT answer for comparison):
    python program_of_thought.py --demo

    # CoT vs PoT on the first N GSM8K test questions:
    python program_of_thought.py --num-samples 50

    # PoT only, with the 3B model instead of the 1.5B default:
    python program_of_thought.py --method pot --model Qwen/Qwen2.5-3B-Instruct

    # Same pipeline through the OpenAI API instead of a local model:
    python program_of_thought.py --backend openai --num-samples 200
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from fractions import Fraction
from typing import Optional

# ----------------------------------------------------------------------------
# 1. Prompts. The three questions are taken from the eight GSM8K-style
#    exemplars of the CoT paper (Wei et al., 2022); the programs were written by
#    hand for this repo. CoT and PoT share the same questions so the only
#    difference between the two prompts is who does the arithmetic.
# ----------------------------------------------------------------------------

POT_SYSTEM_PROMPT = (
    "You are an expert at solving math word problems by writing Python code. "
    "For each question, write a short Python program that computes the answer. "
    "Do NOT do the arithmetic in your head - let Python compute it. "
    "Store the final numeric result in a variable named `answer`. "
    "Respond with a single ```python code block and nothing else."
)

COT_SYSTEM_PROMPT = (
    "You are an expert at solving math word problems. Reason step by step, "
    "then finish with a final line of the form: The answer is <number>."
)

# (question, PoT program, CoT rationale)
FEWSHOT = [
    (
        "Olivia has $23. She bought five bagels for $3 each. "
        "How much money does she have left?",
        "money_initial = 23\n"
        "bagels = 5\n"
        "bagel_cost = 3\n"
        "money_spent = bagels * bagel_cost\n"
        "answer = money_initial - money_spent",
        "Five bagels at $3 each cost 5 * 3 = 15 dollars. "
        "She has 23 - 15 = 8 dollars left.\nThe answer is 8.",
    ),
    (
        "Michael had 58 golf balls. On Tuesday, he lost 23 golf balls. "
        "On Wednesday, he lost 2 more. How many golf balls did he have at "
        "the end of Wednesday?",
        "golf_balls_initial = 58\n"
        "golf_balls_lost_tuesday = 23\n"
        "golf_balls_lost_wednesday = 2\n"
        "answer = golf_balls_initial - golf_balls_lost_tuesday - golf_balls_lost_wednesday",
        "After Tuesday he had 58 - 23 = 35 golf balls. "
        "After Wednesday he had 35 - 2 = 33.\nThe answer is 33.",
    ),
    (
        "There were nine computers in the server room. Five more computers were "
        "installed each day, from Monday to Thursday. How many computers are now "
        "in the server room?",
        "computers_initial = 9\n"
        "computers_per_day = 5\n"
        "num_days = 4  # Monday through Thursday\n"
        "computers_added = computers_per_day * num_days\n"
        "answer = computers_initial + computers_added",
        "Monday to Thursday is 4 days, so 5 * 4 = 20 computers were added. "
        "9 + 20 = 29.\nThe answer is 29.",
    ),
]


def build_messages(question: str, method: str = "pot") -> list[dict]:
    """Build the chat message list: system + few-shot turns + the real question."""
    system = POT_SYSTEM_PROMPT if method == "pot" else COT_SYSTEM_PROMPT
    messages = [{"role": "system", "content": system}]
    for q, code, rationale in FEWSHOT:
        messages.append({"role": "user", "content": q})
        reply = f"```python\n{code}\n```" if method == "pot" else rationale
        messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "user", "content": question})
    return messages


# ----------------------------------------------------------------------------
# 2. Extract the Python code from the model's response.
# ----------------------------------------------------------------------------

# Opening fence with an optional language tag. The newline is optional so that
# one-line fences (```python answer = 1```) are handled too.
_FENCE_OPEN = re.compile(r"```[ \t]*(?:python3|python|py)?(?!\w)[ \t]*\n?", re.IGNORECASE)


def extract_code(text: str) -> Optional[str]:
    """Pull the first fenced code block; fall back to raw text if it parses.

    A missing closing fence (output cut off by the token limit) is tolerated:
    everything after the opening fence is used.
    """
    m = _FENCE_OPEN.search(text)
    if m:
        body = text[m.end():]
        end = body.find("```")
        return (body if end == -1 else body[:end]).strip() or None
    # Some models forget the fences. Use the text only if it is valid Python,
    # so prose such as "The answer = 5 dollars" is not sent to the interpreter.
    if "=" in text:
        try:
            ast.parse(text)
        except SyntaxError:
            return None
        return text.strip()
    return None


# ----------------------------------------------------------------------------
# 3. Execute the generated program in a real interpreter. This runs
#    MODEL-GENERATED CODE in a child process with a timeout, an isolated
#    interpreter (-I), a minimal environment, an empty temp working
#    directory, no stdin and an output cap. That limits accidents; it is NOT a
#    sandbox (see the README security note).
# ----------------------------------------------------------------------------

_ANS_TAG = "___POT_ANSWER___"
MAX_OUTPUT_BYTES = 64_000

# Fixed runner: executes the program, then reports the first defined candidate
# variable. A clean exit()/sys.exit(0) in the program does not lose `answer`.
_RUNNER = f"""\
import sys
names = sys.argv[2:]
with open(sys.argv[1], encoding="utf-8") as f:
    source = f.read()
scope = {{"__name__": "__main__", "exit": sys.exit, "quit": sys.exit}}
try:
    exec(compile(source, "program.py", "exec"), scope)
except SystemExit as e:
    if e.code not in (None, 0):
        raise
for name in names:
    if name in scope:
        print()
        print({_ANS_TAG!r}, scope[name])
        break
"""


def last_assigned_name(code: str) -> Optional[str]:
    """Return the name of the last top-level assignment target in `code`.

    The model usually stores its result in a descriptively-named variable
    (e.g. `total_cost`) and doesn't always add `answer = ...`. Reading that
    final value is part of the PoT method; which variable holds it is a harness
    detail, so we recover it here as a fallback after `answer`.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    name = None
    for node in tree.body:  # top-level statements only
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) \
                and isinstance(node.target, ast.Name):
            name = node.target.id
    return name


def _child_env() -> dict[str, str]:
    """Minimal environment: no API keys, tokens or PATH reach generated code."""
    keep = ("SYSTEMROOT",) if os.name == "nt" else ()  # Windows needs SYSTEMROOT
    return {k: os.environ[k] for k in keep if k in os.environ}


def _run_capped(cmd: list[str], cwd: str, timeout: float) -> tuple[Optional[int], str]:
    """Run `cmd`; return (returncode, stdout). returncode None = timed out.

    stdout is read on a thread so the child can be killed as soon as it prints
    more than MAX_OUTPUT_BYTES (reported as returncode -1), instead of
    buffering unbounded output in memory.
    """
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=_child_env(), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    chunks: list[bytes] = []
    overflow = False

    def pump() -> None:
        nonlocal overflow
        size = 0
        while chunk := proc.stdout.read1(8192):
            size += len(chunk)
            if size > MAX_OUTPUT_BYTES:
                overflow = True
                proc.kill()
                return
            chunks.append(chunk)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return None, ""
    finally:
        reader.join(timeout=5)
        proc.stdout.close()
    if overflow:
        return -1, ""
    return proc.returncode, b"".join(chunks).decode("utf-8", errors="replace")


def execute_code(code: str, timeout: float = 10.0) -> tuple[Optional[str], str]:
    """Run `code` and return (answer_or_None, status).

    status is one of: "ok", "no_answer_var", "error", "timeout".
    The answer is, in order: `answer` if defined, else the last top-level
    assigned variable, else the last numeric line the program printed.
    """
    candidates = ["answer"]
    fallback = last_assigned_name(code)
    if fallback and fallback not in candidates:
        candidates.append(fallback)

    with tempfile.TemporaryDirectory(prefix="pot_", ignore_cleanup_errors=True) as workdir:
        with open(os.path.join(workdir, "program.py"), "w", encoding="utf-8") as f:
            f.write(code)
        with open(os.path.join(workdir, "runner.py"), "w", encoding="utf-8") as f:
            f.write(_RUNNER)
        # -I: ignore PYTHON* env vars and the user site dir, keep cwd off sys.path.
        # Installed packages stay importable: the paper's programs use SymPy.
        cmd = [sys.executable, "-I", "-X", "utf8",
               "runner.py", "program.py", *candidates]
        returncode, stdout = _run_capped(cmd, workdir, timeout)

    if returncode is None:
        return None, "timeout"
    if returncode != 0:
        return None, "error"

    tagged = None
    printed = None
    for line in stdout.splitlines():
        if line.startswith(_ANS_TAG):
            tagged = line[len(_ANS_TAG):].strip()
        elif to_number(line) is not None:
            printed = line.strip()
    if tagged is not None and (to_number(tagged) is not None or printed is None):
        return tagged, "ok"
    if printed is not None:
        return printed, "ok"
    return None, "no_answer_var"


# ----------------------------------------------------------------------------
# 4. Numeric answer parsing / comparison.
# ----------------------------------------------------------------------------

_NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def to_number(x: object) -> Optional[Fraction]:
    """Parse a complete finite numeric answer without extracting numbers from prose.

    Accept decimals, scientific notation, fractions, and correctly grouped commas.
    Currency and percent suffixes are presentation only (50% is graded as 50).
    Fractions avoid rounding away differences in large integer answers.
    """
    if x is None:
        return None
    s = str(x).strip()
    if s.startswith("$"):
        s = s[1:].strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    if not re.fullmatch(rf"{_NUMBER}(?:\s*/\s*{_NUMBER})?", s):
        return None
    try:
        parts = s.replace(",", "").split("/")
        value = Fraction(parts[0].strip())
        return value if len(parts) == 1 else value / Fraction(parts[1].strip())
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


# Programs compute in binary floating point (100 * 1.1 == 110.00000000000001),
# so answers are compared with a small absolute tolerance. It is far below the
# resolution of GSM8K answers (integers and cents) and the comparison itself is
# exact rational arithmetic, so large integers that differ by 1 stay different.
DEFAULT_TOL = 1e-6


def is_correct(pred: Optional[str], gold: str, tol: float = DEFAULT_TOL) -> bool:
    """Numeric equivalence within an absolute tolerance."""
    p, g = to_number(pred), to_number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= Fraction(str(tol))


def extract_cot_answer(text: str) -> Optional[str]:
    """Number after the last 'answer is', else the last number in the text."""
    number = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    tail = re.split(r"answer is", text, flags=re.IGNORECASE)
    if len(tail) > 1:
        m = re.search(number, tail[-1])
        if m:
            return m.group().replace(",", "")
    found = re.findall(rf"(?<![\d.]){number}", text)
    return found[-1].replace(",", "") if found else None


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K stores the gold answer after '####'."""
    return answer_field.split("####")[-1].strip()


# ----------------------------------------------------------------------------
# 5. Model wrapper.
# ----------------------------------------------------------------------------

class PoTModel:
    def __init__(self, model_name: str, temperature: float, max_new_tokens: int,
                 dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            self.device, default = "cuda", torch.float16
        elif torch.backends.mps.is_available():
            self.device, default = "mps", torch.float16
        else:
            self.device, default = "cpu", torch.float32
        torch_dtype = default if dtype == "auto" else getattr(torch, dtype)

        print(f"[setup] loading {model_name} on {self.device} ({torch_dtype}) ...",
              flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch_dtype
        ).to(self.device)
        self.model.eval()
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self._torch = torch

    def generate(self, messages: list[dict]) -> str:
        torch = self._torch
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tok.eos_token_id,
        )
        if self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True)


class OpenAIModel:
    """Same generate(messages) interface, backed by the OpenAI chat API.

    Needs the `openai` package and OPENAI_API_KEY; torch is not imported.
    """

    def __init__(self, model_name: str, temperature: float, max_new_tokens: int, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=5)
        self.client = client
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict]) -> str:
        r = self.client.chat.completions.create(
            model=self.model_name, messages=messages,
            temperature=self.temperature, max_tokens=self.max_new_tokens,
        )
        return r.choices[0].message.content or ""


DEFAULT_MODELS = {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "openai": "gpt-4o-mini"}


# ----------------------------------------------------------------------------
# 6. End-to-end: generate -> (extract -> execute) -> compare.
#    `model` is anything with generate(messages) -> str, so the whole pipeline
#    is testable offline with a fake.
# ----------------------------------------------------------------------------

@dataclass
class Result:
    method: str          # "pot" or "cot"
    question: str
    gold: str
    raw_output: str
    code: Optional[str]  # None for cot
    pred: Optional[str]
    exec_status: str     # pot: ok/no_code/error/timeout/no_answer_var; cot: ok/no_answer
    correct: bool
    gen_seconds: float


def solve(model, question: str, gold: str, exec_timeout: float = 10.0) -> Result:
    """Program of Thoughts: the model writes a program, the interpreter runs it."""
    t0 = time.time()
    raw = model.generate(build_messages(question, "pot"))
    gen_seconds = time.time() - t0
    code = extract_code(raw)
    if code is None:
        return Result("pot", question, gold, raw, None, None, "no_code", False, gen_seconds)
    pred, status = execute_code(code, timeout=exec_timeout)
    correct = status == "ok" and is_correct(pred, gold)
    return Result("pot", question, gold, raw, code, pred, status, correct, gen_seconds)


def solve_cot(model, question: str, gold: str) -> Result:
    """Chain of Thought baseline: the model reasons and computes in text."""
    t0 = time.time()
    raw = model.generate(build_messages(question, "cot"))
    gen_seconds = time.time() - t0
    pred = extract_cot_answer(raw)
    status = "ok" if pred is not None else "no_answer"
    return Result("cot", question, gold, raw, None, pred, status,
                  is_correct(pred, gold), gen_seconds)


def run_method(model, method: str, question: str, gold: str, exec_timeout: float) -> Result:
    if method == "pot":
        return solve(model, question, gold, exec_timeout)
    return solve_cot(model, question, gold)


def _map(fn, items, workers: int):
    """map() in input order; with workers > 1 the calls run on a thread pool.

    Used to send several API requests at once. Results are still consumed, and
    rows written, in item order.
    """
    if workers <= 1:
        yield from map(fn, items)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(fn, items)


def evaluate(model, data, methods: list[str], out_path: str, exec_timeout: float = 10.0,
             workers: int = 1):
    """Grade every method on every item; one JSONL row per (item, method), flushed.

    Returns (correct_by_method, status_counts_by_method).
    """
    correct = {m: 0 for m in methods}
    statuses: dict[str, dict[str, int]] = {m: {} for m in methods}

    def run_item(item):
        q, gold = item
        return [run_method(model, m, q, gold, exec_timeout) for m in methods]

    with open(out_path, "w", encoding="utf-8") as fout:
        for i, results in enumerate(_map(run_item, data, workers), 1):
            gold = data[i - 1][1]
            for r in results:
                m = r.method
                correct[m] += int(r.correct)
                statuses[m][r.exec_status] = statuses[m].get(r.exec_status, 0) + 1
                fout.write(json.dumps({"index": i - 1, **asdict(r)}) + "\n")
                fout.flush()
                mark = "OK" if r.correct else "XX"
                print(f"[{i:>3}/{len(data)}] {m} {mark}  pred={str(r.pred):>10} "
                      f"gold={gold:>8} status={r.exec_status:<13} "
                      f"({r.gen_seconds:4.1f}s)", flush=True)
    return correct, statuses


# Both files have the same 1319 questions in the same order. GSM-Hard (from the
# PAL paper) replaces one number per question with a large one, so the reasoning
# is unchanged and only the arithmetic gets harder.
DATASETS = {
    "gsm8k": ("GSM8K test",
              "https://raw.githubusercontent.com/openai/grade-school-math/master/"
              "grade_school_math/data/test.jsonl"),
    "gsm-hard": ("GSM-Hard",
                 "https://huggingface.co/datasets/reasoning-machines/gsm-hard/"
                 "resolve/main/gsmhardv2.jsonl"),
}


def parse_rows(name: str, lines) -> list[tuple[str, str]]:
    """Turn dataset JSONL lines into (question, gold answer) pairs."""
    rows = [json.loads(line) for line in lines if line.strip()]
    if name == "gsm8k":
        return [(r["question"], gsm8k_gold(r["answer"])) for r in rows]
    return [(r["input"], str(r["target"])) for r in rows]


def load_questions(name: str, n: int) -> list[tuple[str, str]]:
    import urllib.request
    request = urllib.request.Request(DATASETS[name][1], headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        lines = response.read().decode("utf-8").splitlines()
    return parse_rows(name, lines)[:n]


# Demo only, never counted in a reported accuracy. Adapted from a GSM8K-style
# question with a price and a discount step added, so the answer is not an
# integer: 2 blue bolts ($6) + 1 white bolt ($2) = $8, minus 10% = $7.20.
DEMO_QUESTION = (
    "A robe takes 2 bolts of blue fiber and half that much white fiber. "
    "If each bolt of blue fiber costs $3 and white fiber costs $2 per bolt, "
    "and there is a 10% discount on the total, what is the final cost in dollars?"
)
DEMO_GOLD = "7.2"


def _wrap(text: str, indent: str = "") -> str:
    """Wrap each non-empty line to the terminal width used for the demo."""
    lines = [textwrap.fill(line, 100, initial_indent=indent, subsequent_indent=indent)
             for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def run_demo(model, methods: list[str], exec_timeout: float) -> None:
    print("\n" + _wrap(f"Question: {DEMO_QUESTION}"))
    print(f"Expected: {DEMO_GOLD}")
    for m in methods:
        r = run_method(model, m, DEMO_QUESTION, DEMO_GOLD, exec_timeout)
        verdict = "CORRECT" if r.correct else "INCORRECT"
        if m == "cot":
            print("\n--- Chain of Thought (model does the arithmetic) ---")
            print(_wrap(r.raw_output, "  "))
            print(f"parsed answer -> {r.pred}   {verdict}")
        else:
            print("\n--- Program of Thoughts: generated program ---")
            print(r.code or "(no code extracted)")
            print("--- executed in a Python subprocess ---")
            print(f"answer -> {r.pred}   status={r.exec_status}   {verdict}")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Program of Thoughts - minimal end-to-end.")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf",
                    help="hf = local Hugging Face model; openai = OpenAI chat API.")
    ap.add_argument("--model", default=None,
                    help=f"Model id. Default: {DEFAULT_MODELS['hf']} (hf), "
                         f"{DEFAULT_MODELS['openai']} (openai).")
    ap.add_argument("--method", choices=["cot", "pot", "both"], default="both",
                    help="both = grade CoT and PoT on the same questions.")
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="gsm8k",
                    help="gsm-hard = the same questions with one number made large.")
    ap.add_argument("--num-samples", type=int, default=20,
                    help="Number of test questions to evaluate (the first N).")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0.0 = greedy decoding (deterministic).")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"],
                    default="auto", help="hf only. auto = float32 on CPU, float16 on GPU.")
    ap.add_argument("--exec-timeout", type=float, default=10.0,
                    help="Seconds before a generated program is killed.")
    ap.add_argument("--output", default="results.jsonl",
                    help="Per-example results are written here as JSONL.")
    ap.add_argument("--demo", action="store_true",
                    help="Run a single hard-coded demo question and exit.")
    ap.add_argument("--workers", type=int, default=1,
                    help="openai backend only: number of items processed in parallel.")
    args = ap.parse_args(argv)
    if args.num_samples < 1:
        ap.error("--num-samples must be at least 1")
    if args.workers < 1 or (args.workers > 1 and args.backend != "openai"):
        ap.error("--workers must be at least 1, and above 1 only with --backend openai")
    methods = ["cot", "pot"] if args.method == "both" else [args.method]

    args.model = args.model or DEFAULT_MODELS[args.backend]

    data = None
    if not args.demo:
        print(f"[eval] loading {args.num_samples} {DATASETS[args.dataset][0]} questions ...", flush=True)
        data = load_questions(args.dataset, args.num_samples)

    if args.backend == "openai":
        model = OpenAIModel(args.model, args.temperature, args.max_new_tokens)
    else:
        model = PoTModel(args.model, args.temperature, args.max_new_tokens, args.dtype)

    if args.demo:
        run_demo(model, methods, args.exec_timeout)
        return

    correct, statuses = evaluate(model, data, methods, args.output, args.exec_timeout,
                                 args.workers)

    n = len(data)
    print("\n" + "=" * 60)
    print(f"Model:      {args.model}")
    print(f"Dataset:    {DATASETS[args.dataset][0]}, first {n} questions")
    print(f"Decoding:   {'greedy' if args.temperature == 0 else f'sampled T={args.temperature}'}")
    for m in methods:
        print(f"{m.upper()} accuracy: {correct[m]}/{n} = {100.0 * correct[m] / n:.1f}%"
              f"   statuses: {statuses[m]}")
    if len(methods) == 2:
        print(f"PoT - CoT:  {100.0 * (correct['pot'] - correct['cot']) / n:+.1f} points")
    print(f"Per-example results written to: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
