"""
Self-consistency decoding (Wang et al., 2022) with a local Hugging Face model.
https://arxiv.org/abs/2203.11171

Sample m chain-of-thought reasoning paths for one few-shot prompt, parse the
final answer of each path, and return the majority answer. The baseline is a
single greedy chain-of-thought path from the same prompt and the same model.

Usage:
    # One question: greedy answer, every sampled path, the vote, the final answer
    python self_consistency.py

    # Greedy CoT vs self-consistency accuracy on the first N GSM8K test questions
    python self_consistency.py --eval gsm8k --limit 30 --output results.jsonl

    # Same, through the OpenAI API instead of a local model
    python self_consistency.py --backend openai --eval gsm8k --limit 100

Everything except the two generator classes is model-free: the functions take
any object with greedy(prompt, max_new_tokens) -> str and
sample(prompt, cfg) -> list[str].
"""
from __future__ import annotations

import argparse
import json
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional

from answer_parsing import (
    majority_vote,
    parse_arithmetic,
    parse_commonsense,
    trim_after_first_answer,
)

DEFAULT_MODELS = {"hf": "Qwen/Qwen2.5-1.5B-Instruct", "openai": "gpt-4o-mini"}
DEFAULT_QUESTION = "How many minutes are in 3.75 hours?"
STOP = "\nQ:"  # the model starts inventing the next few-shot question here


@dataclass(frozen=True)
class CoTExample:
    q: str
    r: str
    a: str


@dataclass(frozen=True)
class GenCfg:
    m: int = 10                 # number of sampled reasoning paths (the paper uses 40)
    batch_size: int = 5
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 1.0
    max_new_tokens: int = 512
    seed: Optional[int] = None


ARITH_EX = [
    CoTExample(
        q="There are 3 cars in the lot. 2 more arrive. How many cars are there now?",
        r="3 + 2 = 5.",
        a="5",
    ),
    CoTExample(
        q="A shop sells pens for £2 each. You buy 4 pens and pay with £10. How much change do you get?",
        r="4 * 2 = 8. 10 - 8 = 2.",
        a="2",
    ),
]

COMMON_EX = [
    CoTExample(
        q="If it is raining outside, what should you take to stay dry?",
        r="An umbrella keeps rain off you.",
        a="umbrella",
    ),
    CoTExample(
        q="Why do people wear sunscreen at the beach?",
        r="Sunscreen protects skin from UV rays.",
        a="to protect their skin from uv rays",
    ),
]

EXAMPLES_BY_TASK = {"arithmetic": ARITH_EX, "commonsense": COMMON_EX}
PARSER_BY_TASK = {"arithmetic": parse_arithmetic, "commonsense": parse_commonsense}


def build_prompt(examples: list[CoTExample], question: str) -> str:
    parts = ['Solve step-by-step and end with exactly: "The answer is <final answer>."', ""]
    for e in examples:
        parts += [f"Q: {e.q}", f"A: {e.r} The answer is {e.a}.", ""]
    parts += [f"Q: {question}", "A:"]
    return "\n".join(parts)


# ----------------------------------------------------------------------------
# Model wrappers. HFGenerator is the only part that needs torch / transformers;
# OpenAIGenerator is the only part that needs the openai package.
# ----------------------------------------------------------------------------
class HFGenerator:
    def __init__(self, model_id: str = DEFAULT_MODELS["hf"], dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        default = torch.float16 if self.device == "cuda" else torch.float32
        torch_dtype = default if dtype == "auto" else getattr(torch, dtype)
        print(f"[setup] loading {model_id} on {self.device} ({torch_dtype}) ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype).to(self.device).eval()

    def _generate(self, prompt: str, **kwargs) -> list[str]:
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,
                stop_strings=[STOP],
                tokenizer=self.tok,
                **kwargs,
            )
        new_tokens = out[:, inputs.input_ids.shape[1]:]
        return [t.strip() for t in self.tok.batch_decode(new_tokens, skip_special_tokens=True)]

    def greedy(self, prompt: str, max_new_tokens: int = 256) -> str:
        return self._generate(prompt, do_sample=False, max_new_tokens=max_new_tokens)[0]

    def sample(self, prompt: str, cfg: GenCfg) -> list[str]:
        if cfg.seed is not None:
            self.torch.manual_seed(cfg.seed)
        texts: list[str] = []
        while len(texts) < cfg.m:
            texts += self._generate(
                prompt,
                do_sample=True,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                num_return_sequences=min(cfg.batch_size, cfg.m - len(texts)),
                max_new_tokens=cfg.max_new_tokens,
            )
        return texts


class OpenAIGenerator:
    """Same interface over the OpenAI chat API.

    The m sampled paths come from one request (n=m). The API has no top-k
    setting, so cfg.top_k is not applied on this backend.
    """

    def __init__(self, model_id: str = DEFAULT_MODELS["openai"], client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=5)
        self.client, self.model_id = client, model_id

    def _complete(self, prompt: str, **kwargs) -> list[str]:
        r = self.client.chat.completions.create(
            model=self.model_id, messages=[{"role": "user", "content": prompt}], stop=[STOP], **kwargs)
        return [(choice.message.content or "").strip() for choice in r.choices]

    def greedy(self, prompt: str, max_new_tokens: int = 256) -> str:
        return self._complete(prompt, temperature=0.0, max_tokens=max_new_tokens)[0]

    def sample(self, prompt: str, cfg: GenCfg) -> list[str]:
        return self._complete(prompt, n=cfg.m, temperature=cfg.temperature, top_p=cfg.top_p,
                              max_tokens=cfg.max_new_tokens, seed=cfg.seed)


def make_generator(backend: str, model_id: str, dtype: str = "auto"):
    return OpenAIGenerator(model_id) if backend == "openai" else HFGenerator(model_id, dtype)


# ----------------------------------------------------------------------------
# Method
# ----------------------------------------------------------------------------
def greedy_cot(gen, question: str, *, examples: list[CoTExample], parser: Callable,
               max_new_tokens: int = 256) -> tuple[Optional[str], str]:
    """Baseline: one greedy chain-of-thought path. Returns (answer, completion)."""
    comp = trim_after_first_answer(gen.greedy(build_prompt(examples, question), max_new_tokens))
    return parser(comp), comp


def self_consistency(gen, question: str, *, examples: list[CoTExample], parser: Callable,
                     cfg: GenCfg) -> tuple[Optional[str], dict[str, int], list[str], list[Optional[str]]]:
    """Sample cfg.m paths, parse each, majority-vote. Unparsed paths abstain.

    Returns (final_answer, vote_counts, completions, parsed_answers).
    """
    comps = [trim_after_first_answer(c) for c in gen.sample(build_prompt(examples, question), cfg)]
    parsed = [parser(c) for c in comps]
    final, counts = majority_vote(parsed)
    return final, counts, comps, parsed


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def show(answer: Optional[str]) -> str:
    """Human-readable answer: canonical fractions such as '15/4' print as 3.75."""
    if answer is None:
        return "(none)"
    try:
        value = Fraction(answer)
    except (ValueError, ZeroDivisionError):
        return answer
    return answer if value.denominator == 1 else f"{float(value):g}"


def _one_line(text: str, width: int) -> str:
    """The end of the reasoning on one line (the end is where paths differ)."""
    text = " ".join(text.split())
    return text if len(text) <= width else "..." + text[-(width - 3):]


def run_question(gen, question: str, task: str, cfg: GenCfg) -> Optional[str]:
    examples, parser = EXAMPLES_BY_TASK[task], PARSER_BY_TASK[task]
    print("\n" + textwrap.fill(f"Q: {question}", 100, subsequent_indent="   "))

    greedy_answer, greedy_text = greedy_cot(gen, question, examples=examples, parser=parser,
                                            max_new_tokens=cfg.max_new_tokens)
    print("\nGreedy CoT (one path)")
    print(f"  {show(greedy_answer):<10} {_one_line(greedy_text, 90)}")

    final, counts, comps, parsed = self_consistency(gen, question, examples=examples, parser=parser, cfg=cfg)
    print(f"\nSampled paths (m={cfg.m}, temperature={cfg.temperature}, seed={cfg.seed})")
    for i, (answer, text) in enumerate(zip(parsed, comps), 1):
        print(f"  [{i:>2}] {show(answer):<10} {_one_line(text, 85)}")

    print(f"\nVotes ({sum(p is not None for p in parsed)}/{len(parsed)} paths parsed)")
    for answer, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {show(answer):<10} {'#' * n} {n}")
    print(f"\nSelf-consistency answer: {show(final)}   (greedy CoT: {show(greedy_answer)})")
    return final


def load_gsm8k(n: int) -> list[tuple[str, str]]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [(ds[i]["question"], ds[i]["answer"].split("####")[-1].strip()) for i in range(min(n, len(ds)))]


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


def evaluate(gen, data: list[tuple[str, str]], cfg: GenCfg, out_path: str,
             workers: int = 1) -> dict[str, int]:
    """Grade greedy CoT and self-consistency on the same items.

    One JSONL row per item, flushed as it is written. Gold answers go through
    the same normalization as predictions, so "1,000" and "1000.0" compare equal.
    """
    tally = {"greedy": 0, "self_consistency": 0}

    def run_item(item):
        question, gold_text = item
        t0 = time.time()
        gold = parse_arithmetic(f"The answer is {gold_text}")
        greedy_answer, greedy_text = greedy_cot(gen, question, examples=ARITH_EX, parser=parse_arithmetic,
                                                max_new_tokens=cfg.max_new_tokens)
        final, counts, comps, parsed = self_consistency(gen, question, examples=ARITH_EX,
                                                        parser=parse_arithmetic, cfg=cfg)
        return {
            "question": question, "gold": gold,
            "greedy_pred": greedy_answer, "greedy_correct": gold is not None and greedy_answer == gold,
            "sc_pred": final, "sc_correct": gold is not None and final == gold,
            "votes": counts, "parsed": sum(p is not None for p in parsed), "m": len(parsed),
            "greedy_output": greedy_text, "sampled_outputs": comps,
            "seconds": round(time.time() - t0, 1),
        }

    with open(out_path, "w", encoding="utf-8") as fout:
        for i, result in enumerate(_map(run_item, data, workers), 1):
            row = {"index": i - 1, **result}
            gold, greedy_answer, final = row["gold"], row["greedy_pred"], row["sc_pred"]
            tally["greedy"] += int(row["greedy_correct"])
            tally["self_consistency"] += int(row["sc_correct"])
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            print(f"[{i:>3}/{len(data)}] gold={show(gold):>8}  greedy={show(greedy_answer):>8}  "
                  f"sc={show(final):>8}  running: greedy {tally['greedy']}/{i}  "
                  f"sc {tally['self_consistency']}/{i}  ({row['seconds']}s)", flush=True)
    return tally


def main(argv: Optional[list[str]] = None, make_generator: Callable = make_generator) -> None:
    ap = argparse.ArgumentParser(description="Self-consistency decoding vs greedy chain of thought.")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf",
                    help="hf = local Hugging Face model; openai = OpenAI chat API.")
    ap.add_argument("--model", default=None,
                    help=f"Default: {DEFAULT_MODELS['hf']} (hf), {DEFAULT_MODELS['openai']} (openai).")
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--task", choices=sorted(EXAMPLES_BY_TASK), default="arithmetic",
                    help="Selects the few-shot examples and the answer parser for --question.")
    ap.add_argument("--num-samples", type=int, default=GenCfg.m, help="m, sampled reasoning paths per question.")
    ap.add_argument("--temperature", type=float, default=GenCfg.temperature)
    ap.add_argument("--top-k", type=int, default=GenCfg.top_k, help="hf only; the OpenAI API has no top-k.")
    ap.add_argument("--max-new-tokens", type=int, default=GenCfg.max_new_tokens)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto",
                    help="hf only. auto = float32 on CPU, float16 on GPU.")
    ap.add_argument("--eval", choices=["gsm8k"], help="Run a dataset comparison instead of one question.")
    ap.add_argument("--limit", type=int, default=30, help="--eval: number of test questions.")
    ap.add_argument("--output", default="results.jsonl", help="--eval: per-example JSONL.")
    ap.add_argument("--workers", type=int, default=1,
                    help="openai backend only: number of items processed in parallel.")
    args = ap.parse_args(argv)
    if args.num_samples < 1:
        ap.error("--num-samples must be at least 1")
    if args.temperature <= 0:
        ap.error("--temperature must be > 0 (self-consistency needs diverse samples)")
    if args.limit < 1:
        ap.error("--limit must be at least 1")
    if args.workers < 1 or (args.workers > 1 and args.backend != "openai"):
        ap.error("--workers must be at least 1, and above 1 only with --backend openai")

    args.model = args.model or DEFAULT_MODELS[args.backend]

    cfg = GenCfg(m=args.num_samples, temperature=args.temperature, top_k=args.top_k,
                 max_new_tokens=args.max_new_tokens, seed=args.seed)
    data = load_gsm8k(args.limit) if args.eval else None
    gen = make_generator(args.backend, args.model, args.dtype)

    if not args.eval:
        run_question(gen, args.question, args.task, cfg)
        return

    tally = evaluate(gen, data, cfg, args.output, args.workers)
    n = len(data)
    print("\n" + "=" * 64)
    print(f"GSM8K test, first {n} questions | {args.model}")
    print(f"m={cfg.m} temperature={cfg.temperature} seed={cfg.seed}"
          + (f" top_k={cfg.top_k}" if args.backend == "hf" else ""))
    print(f"  greedy CoT:        {tally['greedy']}/{n} = {tally['greedy'] / n:.1%}")
    print(f"  self-consistency:  {tally['self_consistency']}/{n} = {tally['self_consistency'] / n:.1%}")
    print(f"per-example results written to {args.output}")
    print("=" * 64)


if __name__ == "__main__":
    main()
