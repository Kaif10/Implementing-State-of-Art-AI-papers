"""
demo.py — the money shot: hold the question fixed and scale up test-time compute.

We ask the same question while injecting more and more "Wait"s (num_ignore).
The paper's central claim is that letting the model think longer at inference
time tends to improve its answers — without changing a single weight.

    python demo.py
    python demo.py --question "How many r's are in 'strawberry'?"
    python demo.py --show-thinking --output results/demo.json
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from budget_forcing import BudgetForcer

DEFAULT_Q = (
    "I have 6 cups of flour. A loaf needs 2 cups and a cake needs 3 cups. "
    "I want to bake at least one of each and use as much flour as possible. "
    "How many loaves and cakes should I bake, and how much flour is left over?"
)


def last_line(text, width=64):
    """The line that carries an answer's conclusion, shortened to fit a summary row.

    Reasoning models usually box the final answer, so the last boxed line wins;
    otherwise the last line that contains a letter or digit is used.
    """
    lines = [line.strip() for line in (text or "").splitlines()]
    boxed = [line for line in lines if "\\boxed" in line]
    worded = [line for line in lines if any(ch.isalnum() for ch in line)]
    line = (boxed or worded or ["(empty)"])[-1]
    return line if len(line) <= width else line[: width - 3] + "..."


def summary(runs):
    """One row per budget: how much thinking was forced and where the answer ended."""
    rows = [f"{'waits':>5}  {'thinking tokens':>15}  {'capped':>6}  answer ends with"]
    for run in runs:
        rows.append(f"{run['waits_injected']:>5}  {run['thinking_tokens']:>15}  "
                    f"{str(run['capped']):>6}  {last_line(run['answer'])}")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--question", default=DEFAULT_Q)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto-detect)")
    p.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"],
                   help="model dtype (default: bfloat16 on cuda, float16 on mps, float32 on cpu)")
    p.add_argument("--think-open", default="<think>", help="start-of-thinking delimiter")
    p.add_argument("--think-close", default="</think>", help="end-of-thinking delimiter")
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 2, 4],
                   help="num_ignore values (how many 'Wait's) to compare")
    p.add_argument("--max-thinking-tokens", type=int, default=4096)
    p.add_argument("--answer-max-tokens", type=int, default=512)
    p.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--show-thinking", action="store_true", help="print each chain of thought")
    p.add_argument("--output", default=None, help="optional JSON file for the raw results")
    args = p.parse_args()

    forcer = BudgetForcer(model_name=args.model, device=args.device, dtype=args.dtype,
                          think_open=args.think_open, think_close=args.think_close)

    print(f"\nQUESTION:\n{args.question}\n")
    print("Scaling test-time compute by forcing the model to think longer:\n")

    runs = []
    for n in args.budgets:
        res = forcer.generate(
            args.question,
            num_ignore=n,
            max_thinking_tokens=args.max_thinking_tokens,
            answer_max_tokens=args.answer_max_tokens,
            system_prompt=args.system_prompt,
            sample=args.sample,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        runs.append({"num_ignore": n, **asdict(res)})
        print("=" * 70)
        print(f"num_ignore={n}  ->  thinking_tokens={res.thinking_tokens}  "
              f"waits_injected={res.waits_injected}  capped={res.capped}")
        if args.show_thinking:
            print(f"THINKING: {res.thinking}")
        print(f"ANSWER: {res.answer}")
    print("=" * 70)
    print("\nSummary:\n" + summary(runs))
    print("\nMore forced thinking == more test-time compute. That's budget forcing.")

    if args.output:
        report = {"model": args.model, "device": forcer.device, "dtype": str(forcer.dtype),
                  "config": vars(args), "runs": runs}
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Raw results saved to {args.output}")


if __name__ == "__main__":
    main()
