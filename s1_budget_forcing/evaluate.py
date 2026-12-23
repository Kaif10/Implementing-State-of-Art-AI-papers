"""
evaluate.py - accuracy as a function of test-time compute.

The s1 paper's claim is a scaling curve: the same model, with the same weights,
answers more questions correctly when it is made to think longer. This script
measures that curve on GSM8K with the two budget-forcing controls:

    --thinking-caps   cut thinking off after N tokens and force the answer
    --waits           suppress the end of thinking N times by appending "Wait"

Every setting is run on the same questions. Per-question rows go to --output.

    python evaluate.py --num-samples 100 --thinking-caps 32 128 512 --waits 0 1 2 --output results/gsm8k_scaling.jsonl
"""

import argparse
import json
import re
import urllib.request
from fractions import Fraction
from pathlib import Path

GSM8K_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
             "grade_school_math/data/test.jsonl")
SYSTEM_PROMPT = "Solve the problem. End with the final numeric answer on its own line."
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def to_number(text):
    """Parse the answer in text as an exact fraction, or return None.

    Reasoning models usually mark the final answer as \\boxed{...}; when one is
    present the last box is used, otherwise the last number in the text.
    """
    text = text or ""
    boxes = _BOXED.findall(text)
    found = _NUMBER.findall(boxes[-1] if boxes else text)
    if not found:
        return None
    return Fraction(found[-1].replace(",", "").rstrip("."))


def is_complete(answer):
    """True when the answer reached a final marker instead of being cut off."""
    return bool(_BOXED.search(answer or ""))


def is_correct(answer, gold):
    predicted = to_number(answer)
    return predicted is not None and predicted == to_number(gold)


def parse_gsm8k(lines):
    """GSM8K stores the gold answer after '####'."""
    rows = [json.loads(line) for line in lines if line.strip()]
    return [(row["question"], row["answer"].split("####")[-1].strip()) for row in rows]


def load_gsm8k(n, start=0):
    request = urllib.request.Request(GSM8K_URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return parse_gsm8k(response.read().decode("utf-8").splitlines())[start:start + n]


def build_settings(thinking_caps, waits, max_thinking_tokens):
    """One setting per cap (no waits), then one per wait count (full budget)."""
    settings = [{"name": f"cap={cap}", "num_ignore": 0, "max_thinking_tokens": cap}
                for cap in thinking_caps]
    settings += [{"name": f"waits={n}", "num_ignore": n, "max_thinking_tokens": max_thinking_tokens}
                 for n in waits]
    return settings


def evaluate(forcer, data, settings, out_path, answer_max_tokens=1024, system_prompt=SYSTEM_PROMPT,
             start=0):
    """Run every setting on every question; return one summary dict per setting."""
    summaries = []
    with open(out_path, "w", encoding="utf-8") as out:
        for setting in settings:
            correct = thinking = waits = capped = complete = 0
            for index, (question, gold) in enumerate(data, start=start):
                result = forcer.generate(
                    question,
                    num_ignore=setting["num_ignore"],
                    max_thinking_tokens=setting["max_thinking_tokens"],
                    answer_max_tokens=answer_max_tokens,
                    system_prompt=system_prompt,
                )
                ok = is_correct(result.answer, gold)
                correct += ok
                thinking += result.thinking_tokens
                waits += result.waits_injected
                capped += result.capped
                complete += is_complete(result.answer)
                out.write(json.dumps({"setting": setting["name"], "index": index, "gold": gold,
                                      "answer": result.answer, "correct": ok,
                                      "complete": is_complete(result.answer),
                                      "thinking_tokens": result.thinking_tokens,
                                      "waits_injected": result.waits_injected,
                                      "capped": result.capped}) + "\n")
                out.flush()
            n = len(data)
            summaries.append({**setting, "n": n, "correct": correct, "accuracy": correct / n,
                              "mean_thinking_tokens": thinking / n,
                              "mean_waits_injected": waits / n, "capped": capped,
                              "complete_answers": complete})
            print(f"{setting['name']:>10}  accuracy {correct}/{n} = {100 * correct / n:5.1f}%  "
                  f"mean thinking tokens {thinking / n:7.1f}  capped {capped}  "
                  f"complete answers {complete}", flush=True)
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto-detect)")
    p.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    p.add_argument("--num-samples", type=int, default=100, help="number of GSM8K test questions")
    p.add_argument("--start", type=int, default=0,
                   help="index of the first question, to split a run across machines")
    p.add_argument("--thinking-caps", type=int, nargs="*", default=[32, 128, 512],
                   help="thinking-token limits to compare, with no waits")
    p.add_argument("--waits", type=int, nargs="*", default=[0, 1, 2],
                   help="num_ignore values to compare, at the full thinking budget")
    p.add_argument("--max-thinking-tokens", type=int, default=2048,
                   help="thinking budget used for the --waits settings")
    p.add_argument("--answer-max-tokens", type=int, default=1024,
                   help="large enough that a worked answer reaches its final line")
    p.add_argument("--output", default="results/gsm8k_scaling.jsonl")
    args = p.parse_args()
    if args.num_samples < 1 or args.start < 0:
        p.error("--num-samples must be at least 1 and --start at least 0")

    from budget_forcing import BudgetForcer

    data = load_gsm8k(args.num_samples, args.start)
    settings = build_settings(args.thinking_caps, args.waits, args.max_thinking_tokens)
    forcer = BudgetForcer(model_name=args.model, device=args.device, dtype=args.dtype)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print(f"\nGSM8K test, questions {args.start} to {args.start + len(data) - 1}, "
          f"greedy decoding, {args.model}\n")
    summaries = evaluate(forcer, data, settings, args.output, args.answer_max_tokens, start=args.start)

    summary_path = Path(args.output).with_suffix(".summary.json")
    report = {"model": args.model, "device": forcer.device, "dtype": str(forcer.dtype),
              "config": vars(args), "settings": summaries}
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nPer-question rows: {args.output}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
