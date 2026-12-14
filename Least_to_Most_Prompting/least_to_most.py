"""
Least-to-Most Prompting (Zhou et al., 2022; ICLR 2023) -- minimal end-to-end.
https://arxiv.org/abs/2205.10625

The idea, in two stages:

  1. DECOMPOSE -- break a problem into an ordered list of simpler subproblems
     that build toward the final answer.
  2. SOLVE     -- answer the subproblems one at a time. Each subproblem's
     prompt contains every previously solved subproblem and its answer, so
     partial solutions accumulate. The answer to the last subproblem is the
     final answer.

This differs from chain-of-thought: CoT solves in one shot, while
least-to-most first plans an explicit decomposition and then solves it
sequentially, feeding earlier answers forward.

Two tasks from the paper are included:

  * last_letter -- the paper's length-generalization showcase: given a list
    of words, output the last letter of each, concatenated. The list
    "w1, w2, ..., wn" is decomposed into its prefixes "w1, w2",
    "w1, w2, w3", ..., and each prefix is solved with the previous prefixes'
    Q/A in the prompt, so every step only has to append one letter. The
    few-shot demonstrations use lists of 2-3 words; test lists are longer.
    Synthetic, so it needs no dataset download.
  * gsm8k -- grade-school math word problems, with an LLM-generated
    decomposition (needs the `datasets` library and a network fetch).

Both methods (least_to_most and cot) run on the SAME items, SAME model, greedy
decoding, so any gap is attributable to the prompting strategy alone.

Usage:
    python least_to_most.py --demo
    python least_to_most.py --task last_letter --n-words 4 8 12 --num-samples 20
    python least_to_most.py --backend openai --task last_letter --n-words 4 8 12
"""

from __future__ import annotations

import argparse
import json
import random
import re
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Optional


# ----------------------------------------------------------------------------
# Model wrapper. torch / transformers are imported only when a model is built,
# so everything else in this file can be imported and tested without them.
# Anything with the same chat() signature can stand in for it.
# ----------------------------------------------------------------------------
def cut_at_stop(text: str, stop: Optional[list[str]]) -> str:
    """Drop everything from the first stop string on (the stop string included)."""
    ends = [i for s in stop or [] if (i := text.find(s)) != -1]
    return text[:min(ends)] if ends else text


class LLM:
    def __init__(self, model_name: str, dtype: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            self.device, auto = "cuda", torch.float16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device, auto = "mps", torch.float16
        else:
            self.device, auto = "cpu", torch.float32
        td = getattr(torch, dtype) if dtype else auto

        print(f"[setup] loading {model_name} on {self.device} ({td}) ...", flush=True)
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_name, dtype=td).to(self.device).eval()
        )

    def chat(self, system: str, user: str, max_new_tokens: int = 220,
             stop: Optional[list[str]] = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        inputs = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=self.tok.eos_token_id)
        if stop:
            kwargs.update(stop_strings=stop, tokenizer=self.tok)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        new = out[0, inputs["input_ids"].shape[1]:]
        # generate() keeps the stop string in its output; remove it here so it
        # never leaks into the next prompt or the parsed answer.
        return cut_at_stop(self.tok.decode(new, skip_special_tokens=True), stop).strip()


class OpenAILLM:
    """Same chat() interface over the OpenAI chat API (greedy: temperature 0).

    Needs the `openai` package and OPENAI_API_KEY; torch is not imported.
    """

    def __init__(self, model_name: str, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=5)
        self.client, self.model_name = client, model_name

    def chat(self, system: str, user: str, max_new_tokens: int = 220,
             stop: Optional[list[str]] = None) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        r = self.client.chat.completions.create(
            model=self.model_name, messages=messages, temperature=0.0,
            max_tokens=max_new_tokens, stop=stop or None,
        )
        return cut_at_stop(r.choices[0].message.content or "", stop).strip()


DEFAULT_MODELS = {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "openai": "gpt-4o-mini"}


def make_llm(backend: str, model_name: str, dtype: Optional[str] = None):
    return OpenAILLM(model_name) if backend == "openai" else LLM(model_name, dtype=dtype)


# ============================================================================
# Task: last-letter concatenation (the paper's length-generalization showcase)
# ============================================================================
_WORDS = (
    "apple brown crane drum eagle frost grape house input jolly koala lemon "
    "mango noble ocean panda queen river stone tiger under vivid wagon xenon "
    "yodel zebra amber blaze cloud"
).split()


def gen_last_letter(n_items: int, n_words: int, seed: int):
    if not 1 <= n_words <= len(_WORDS):
        raise ValueError(f"n_words must be between 1 and {len(_WORDS)}, got {n_words}")
    rng = random.Random(seed)
    items = []
    for _ in range(n_items):
        words = rng.sample(_WORDS, n_words)
        gold = "".join(w[-1] for w in words)
        items.append((", ".join(words), gold))
    return items


LL_SYSTEM = (
    "You concatenate the last letters of the words in a list. Answer in "
    "exactly the format of the examples, ending with: "
    'So, "<list>" outputs "<letters>".'
)
# The demonstrations follow the format of the paper's last-letter prompts and
# deliberately use short lists only (2-3 words): the test is whether the
# method generalizes to longer ones.
LL_COT_FEWSHOT = '''Q: "think, machine"
A: The last letter of "think" is "k". The last letter of "machine" is "e". Concatenating "k", "e" leads to "ke". So, "think, machine" outputs "ke".

Q: "learning, reasoning, generalization"
A: The last letter of "learning" is "g". The last letter of "reasoning" is "g". The last letter of "generalization" is "n". Concatenating "g", "g", "n" leads to "ggn". So, "learning, reasoning, generalization" outputs "ggn".

'''
LL_L2M_FEWSHOT = '''Q: "think, machine"
A: The last letter of "think" is "k". The last letter of "machine" is "e". Concatenating "k", "e" leads to "ke". So, "think, machine" outputs "ke".

Q: "think, machine, learning"
A: "think, machine" outputs "ke". The last letter of "learning" is "g". Concatenating "ke", "g" leads to "keg". So, "think, machine, learning" outputs "keg".

Q: "transformer, language"
A: The last letter of "transformer" is "r". The last letter of "language" is "e". Concatenating "r", "e" leads to "re". So, "transformer, language" outputs "re".

Q: "transformer, language, vision"
A: "transformer, language" outputs "re". The last letter of "vision" is "n". Concatenating "re", "n" leads to "ren". So, "transformer, language, vision" outputs "ren".

'''


def ll_decompose(question: str) -> list[str]:
    """Stage 1: "a, b, c, d" -> ["a, b", "a, b, c", "a, b, c, d"].

    The paper produces these prefix lists with a few-shot prompt; the mapping
    is deterministic, so it is computed directly here (no model call).
    """
    words = question.split(", ")
    return [", ".join(words[:k]) for k in range(2, len(words) + 1)] or [question]


def ll_extract(text: str) -> Optional[str]:
    """The letters in the final '... outputs "<letters>"', or None if absent."""
    found = re.findall(r'outputs\s*"([^"]*)"', text, re.I)
    return found[-1].strip() if found else None


def ll_solve_sequential(llm, subproblems: list[str]):
    """Stage 2: solve the prefixes in order, appending each solved Q/A to the prompt.

    Returns (final_answer_or_None, trace, parse_misses). trace holds
    (subproblem, raw_answer, parsed_or_None) for every step. A step whose
    answer cannot be parsed is counted as a miss and NOT added to the context,
    so the next step still sees the last good partial result instead of
    building on garbage.
    """
    context = ""
    trace = []
    misses = 0
    for sub in subproblems:
        user = LL_L2M_FEWSHOT + context + f'Q: "{sub}"\nA:'
        ans = " ".join(llm.chat(LL_SYSTEM, user, max_new_tokens=120, stop=["\nQ:"]).split())
        parsed = ll_extract(ans)
        trace.append((sub, ans, parsed))
        if parsed is None:
            misses += 1
        else:
            context += f'Q: "{sub}"\nA: {ans}\n\n'
    return (trace[-1][2] if trace else None), trace, misses


def ll_cot(llm, question: str) -> str:
    user = LL_COT_FEWSHOT + f'Q: "{question}"\nA:'
    n_words = question.count(",") + 1
    return llm.chat(LL_SYSTEM, user, max_new_tokens=60 + 25 * n_words, stop=["\nQ:"])


def ll_grade(pred: Optional[str], gold: str) -> bool:
    return (pred or "").strip().lower() == gold.strip().lower()


# ============================================================================
# Task: GSM8K (LLM-generated decomposition)
# All exemplars below are hand-written; none is a GSM8K item.
# ============================================================================
GSM_DECOMPOSE_SYSTEM = (
    "You break a math word problem into a short, ordered list of simpler "
    "subquestions. Each subquestion must be answerable using the answers to "
    "the previous ones, and the FINAL subquestion must ask for exactly the "
    "quantity the original problem asks for. Output ONLY the numbered "
    "subquestions -- no answers, no other text."
)
GSM_DECOMPOSE_FEWSHOT = """Problem: Ann has 5 apples. She then buys 3 bags with 4 apples in each bag. How many apples does she have now?
Subquestions:
1. How many apples are in the 3 bags?
2. How many apples does Ann have now?

Problem: A baker fills 4 trays with 6 muffins each and then sells 15 of the muffins. How many muffins are left?
Subquestions:
1. How many muffins does the baker make?
2. How many muffins are left?

Now decompose this problem the same way.
"""
GSM_SOLVE_SYSTEM = (
    "You are a careful math solver. Answer ONLY the current subquestion, using "
    "the original problem and the answers to the previous subquestions. Show "
    "brief reasoning, then end with a line: The answer is <number>."
)
GSM_SOLVE_FEWSHOT = """Example of the format:

Problem: Ann has 5 apples. She then buys 3 bags with 4 apples in each bag. How many apples does she have now?
Q1: How many apples are in the 3 bags?
A1: 3 bags x 4 apples = 12. The answer is 12.
Q2: How many apples does Ann have now?
A2: 5 + 12 = 17. The answer is 17.

Now solve the current subquestion.
"""
GSM_COT_SYSTEM = (
    "You are a careful math solver. Solve the problem step by step, then end "
    "with a line: The answer is <number>."
)
GSM_COT_FEWSHOT = """Problem: Ann has 5 apples. She then buys 3 bags with 4 apples in each bag. How many apples does she have now?
Solution: The 3 bags hold 3 x 4 = 12 apples. Ann had 5, so 5 + 12 = 17. The answer is 17.

Problem: A baker fills 4 trays with 6 muffins each and then sells 15 of the muffins. How many muffins are left?
Solution: The baker makes 4 x 6 = 24 muffins. After selling 15, 24 - 15 = 9 are left. The answer is 9.

Now solve this problem.
"""
GSM_STOP = ["\nProblem:"]

_NUM = r"\d[\d,]*(?:\.\d+)?"


def _last_number(text: str) -> Optional[str]:
    # A "-" directly after a digit is a subtraction sign ("5-3"), not a negative.
    nums = re.findall(rf"(?:(?<!\d)-)?{_NUM}", text)
    return nums[-1].replace(",", "") if nums else None


def gsm_number(text: str) -> Optional[str]:
    """Number after the last 'answer is' (through ':', '$', '**'), else the last number."""
    found = re.findall(rf"answer is[\s:*$]*(-?{_NUM})", text, re.I)
    return found[-1].replace(",", "") if found else _last_number(text)


def gsm_decompose(llm, question: str) -> tuple[list[str], bool]:
    """Stage 1. Returns (subquestions, fell_back).

    fell_back is True when no list could be parsed and the original question
    is used as the only subproblem (the method then degenerates to one call).
    """
    user = GSM_DECOMPOSE_FEWSHOT + f"Problem: {question}\nSubquestions:\n"
    raw = llm.chat(GSM_DECOMPOSE_SYSTEM, user, max_new_tokens=200, stop=GSM_STOP)
    # Cut here as well: a model without stop-string support would otherwise
    # contribute the subquestions of a problem it invented.
    raw = cut_at_stop(raw, GSM_STOP)
    subs = [m.group(1).strip() for line in raw.splitlines()
            if (m := re.match(r"^\s*(?:\d+[.)]|[-*])\s*(.+)$", line))]
    return (subs, False) if subs else ([question], True)


def gsm_solve_sequential(llm, question: str, subs: list[str]):
    solved = []
    for i, sq in enumerate(subs, 1):
        prev = "".join(f"Q{j}: {q}\nA{j}: {a}\n" for j, (q, a, _n) in enumerate(solved, 1))
        user = GSM_SOLVE_FEWSHOT + f"Problem: {question}\n{prev}Q{i}: {sq}\nA{i}:"
        ans = cut_at_stop(llm.chat(GSM_SOLVE_SYSTEM, user, max_new_tokens=400, stop=GSM_STOP),
                          GSM_STOP).strip()
        solved.append((sq, ans, gsm_number(ans)))
    return (solved[-1][2] if solved else None), solved


def gsm_cot(llm, question: str) -> str:
    user = GSM_COT_FEWSHOT + f"Problem: {question}\nSolution:"
    return cut_at_stop(llm.chat(GSM_COT_SYSTEM, user, max_new_tokens=600, stop=GSM_STOP), GSM_STOP)


def gsm_grade(pred: Optional[str], gold: str) -> bool:
    try:
        return abs(float(pred) - float(gold)) < 1e-3
    except (TypeError, ValueError):
        return False


def load_gsm8k(n: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed)
    n = min(n, len(ds))
    return [(ds[i]["question"], ds[i]["answer"].split("####")[-1].strip().replace(",", ""))
            for i in range(n)]


# ============================================================================
# Evaluation harness
# ============================================================================
@dataclass
class Row:
    task: str
    item: str
    gold: str
    method: str
    pred: Optional[str]
    correct: bool
    detail: str = ""
    parse_misses: int = 0             # answers (last_letter L2M: steps) with no parsable result
    decompose_fallback: bool = False  # gsm8k: no subquestions parsed, original question used
    seconds: float = 0.0


def run_item(llm, task: str, method: str, item: str, gold: str) -> Row:
    t0 = time.time()
    misses, fell_back = 0, False
    if task == "last_letter":
        if method == "cot":
            out = ll_cot(llm, item)
            pred, detail = ll_extract(out), out
            misses = int(pred is None)
        else:
            pred, trace, misses = ll_solve_sequential(llm, ll_decompose(item))
            detail = " | ".join(f"{sub} -> {parsed}" for sub, _ans, parsed in trace)
        correct = ll_grade(pred, gold)
    else:
        if method == "cot":
            out = gsm_cot(llm, item)
            pred, detail = gsm_number(out), out
        else:
            subs, fell_back = gsm_decompose(llm, item)
            pred, solved = gsm_solve_sequential(llm, item, subs)
            detail = " | ".join(f"{q} -> {n}" for q, _a, n in solved)
        misses = int(pred is None)
        correct = gsm_grade(pred, gold)
    return Row(task, item, gold, method, pred, correct, detail, misses, fell_back,
               round(time.time() - t0, 2))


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


def evaluate(llm, task: str, data, methods: list[str], fout,
             workers: int = 1) -> dict[str, dict[str, int]]:
    """Run every method on every item; write one JSONL row each, flushed.

    Returns per-method counters: correct, parse_misses, decompose_fallbacks.
    """
    stats = {m: {"correct": 0, "parse_misses": 0, "decompose_fallbacks": 0} for m in methods}

    def run_methods(pair):
        return [run_item(llm, task, m, *pair) for m in methods]

    for idx, rows in enumerate(_map(run_methods, data, workers), 1):
        for row in rows:
            m = row.method
            stats[m]["correct"] += int(row.correct)
            stats[m]["parse_misses"] += row.parse_misses
            stats[m]["decompose_fallbacks"] += int(row.decompose_fallback)
            fout.write(json.dumps(asdict(row)) + "\n")
            fout.flush()
        print(f"[{idx}/{len(data)}] "
              + "  ".join(f"{m}={stats[m]['correct']}/{idx}" for m in methods), flush=True)
    return stats


# Hand-written demo problem for `--demo --task gsm8k` (not a dataset item).
GSM_DEMO = ("A library has 5 shelves with 24 books on each shelf. 37 books are checked out "
            "and 12 of them are returned. How many books are in the library now?", "95")


def _wrapped(label: str, text: str) -> str:
    return textwrap.fill(" ".join(text.split()), width=100, initial_indent=label,
                         subsequent_indent=" " * len(label))


def run_demo(llm, task: str, n_words: int, seed: int) -> None:
    """One example: the decomposition, each subproblem with its answer, and the
    final answer next to the chain-of-thought baseline."""
    if task == "last_letter":
        item, gold = gen_last_letter(1, n_words, seed)[0]
        subs = ll_decompose(item)
        print(_wrapped("\nTask: ", f'concatenate the last letters of "{item}"') + f'\nGold: "{gold}"')
        print("\nStage 1 - decompose into subproblems (prefix lists)")
        for i, sub in enumerate(subs, 1):
            print(f'  {i}. "{sub}"')
        print("\nStage 2 - solve subproblems 1..n in order; each prompt contains the earlier Q/A")
        pred, trace, _misses = ll_solve_sequential(llm, subs)
        for i, (_sub, ans, parsed) in enumerate(trace, 1):   # each answer restates its subproblem
            print(_wrapped(f"  A{i}: ", ans) + ("" if parsed is not None else "   [no parsable result]"))
        cot_out = ll_cot(llm, item)
        cot_pred = ll_extract(cot_out)
        grade, quote = ll_grade, '"'
    else:
        item, gold = GSM_DEMO
        print(_wrapped("\nProblem: ", item) + f"   (gold: {gold})")
        subs, fell_back = gsm_decompose(llm, item)
        print("\nStage 1 - decompose into subquestions"
              + ("  [none parsed; using the original question]" if fell_back else ""))
        for i, sub in enumerate(subs, 1):
            print(f"  {i}. {sub}")
        print("\nStage 2 - solve in order; each prompt contains the earlier Q/A")
        pred, solved = gsm_solve_sequential(llm, item, subs)
        for i, (q, ans, _n) in enumerate(solved, 1):
            print(f"  Q{i}: {q}")
            print(_wrapped(f"  A{i}: ", ans))
        cot_out = gsm_cot(llm, item)
        cot_pred = gsm_number(cot_out)
        grade, quote = gsm_grade, ""

    def verdict(p):
        return "CORRECT" if grade(p, gold) else "INCORRECT"

    print("\nChain-of-thought baseline (one call)")
    print(_wrapped("  ", cot_out))
    print(f"\nLeast-to-most answer: {quote}{pred}{quote}   {verdict(pred)}")
    print(f"CoT baseline answer:  {quote}{cot_pred}{quote}   {verdict(cot_pred)}")


def main(argv: Optional[list[str]] = None, make_llm=make_llm) -> None:
    ap = argparse.ArgumentParser(description="Least-to-Most prompting -- minimal end-to-end.")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf",
                    help="hf = local Hugging Face model; openai = OpenAI chat API")
    ap.add_argument("--model", default=None,
                    help=f"default: {DEFAULT_MODELS['hf']} (hf), {DEFAULT_MODELS['openai']} (openai)")
    ap.add_argument("--task", choices=["last_letter", "gsm8k"], default="last_letter")
    ap.add_argument("--num-samples", type=int, default=30)
    ap.add_argument("--n-words", type=int, nargs="+", default=[4],
                    help="last_letter: words per item; several values run a length sweep")
    ap.add_argument("--method", choices=["least_to_most", "cot", "both"], default="both")
    ap.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"],
                    help="hf only; default: float32 on CPU, float16 on GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="results.jsonl")
    ap.add_argument("--demo", action="store_true",
                    help="solve one example and print every stage instead of evaluating")
    ap.add_argument("--workers", type=int, default=1,
                    help="openai backend only: number of items processed in parallel")
    args = ap.parse_args(argv)
    if args.num_samples < 1:
        ap.error("--num-samples must be at least 1")
    if args.workers < 1 or (args.workers > 1 and args.backend != "openai"):
        ap.error("--workers must be at least 1, and above 1 only with --backend openai")
    if any(not 1 <= n <= len(_WORDS) for n in args.n_words):
        ap.error(f"--n-words values must be between 1 and {len(_WORDS)}")

    methods = ["cot", "least_to_most"] if args.method == "both" else [args.method]
    if args.task == "last_letter":
        runs = [(f"n_words={n}", gen_last_letter(args.num_samples, n, args.seed))
                for n in args.n_words]
    elif not args.demo:
        runs = [("GSM8K", load_gsm8k(args.num_samples, args.seed))]

    args.model = args.model or DEFAULT_MODELS[args.backend]
    llm = make_llm(args.backend, args.model, args.dtype)
    if args.demo:
        run_demo(llm, args.task, args.n_words[0], args.seed)
        return

    results = []
    with open(args.output, "w", encoding="utf-8") as fout:
        for label, data in runs:
            print(f"\n--- {args.task} {label} ---", flush=True)
            results.append((label, len(data), evaluate(llm, args.task, data, methods, fout,
                                                       args.workers)))

    print("\n" + "=" * 72)
    print(f"{args.task}  model={args.model}  greedy  seed={args.seed}")
    print("-" * 72)
    for label, n, stats in results:
        cells = [f"{m} {stats[m]['correct']}/{n} = {stats[m]['correct'] / n:.1%}" for m in methods]
        if len(methods) == 2:
            diff = (stats["least_to_most"]["correct"] - stats["cot"]["correct"]) / n
            cells.append(f"diff {diff:+.1%}")
        print(f"  {label:<12} " + "   ".join(cells))
    print("-" * 72)
    for m in methods:
        misses = sum(stats[m]["parse_misses"] for _l, _n, stats in results)
        print(f"  {m}: unparsable answers = {misses}"
              + (f", decomposition fallbacks = "
                 f"{sum(stats[m]['decompose_fallbacks'] for _l, _n, stats in results)}"
                 if m == "least_to_most" and args.task == "gsm8k" else ""))
    print("=" * 72)
    print(f"per-example results written to {args.output}")


if __name__ == "__main__":
    main()
