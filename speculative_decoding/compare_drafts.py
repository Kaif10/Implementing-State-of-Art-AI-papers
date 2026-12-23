"""Compare draft models against one target on held-out prompts.

For every prompt this runs plain cached decoding with the target and
speculative decoding with each draft, from the same seed, and records the
acceptance rate, the number of target forward passes and the wall-clock time.
Results are reported with bootstrap intervals over prompts, and each draft is
compared with the first one on the same prompts (a paired difference).

Example:
    python compare_drafts.py --target gpt2-large --drafts base=distilgpt2 distilled=distilled_draft
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

from benchmark import timed, validate_tokenizers
from speculative_decoding import autoregressive_generate_cached, speculative_generate_cached

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")


def bootstrap_ci(rows, statistic, n_boot=2000, seed=0, level=0.95):
    """Percentile interval for `statistic(list_of_rows)`, resampling rows."""
    rng = random.Random(seed)
    n = len(rows)
    values = sorted(statistic([rows[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = values[int((1 - level) / 2 * n_boot)]
    hi = values[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return lo, hi


def pooled_acceptance(rows, name):
    """Accepted over proposed tokens, pooled across prompts."""
    proposed = sum(r[name]["proposed"] for r in rows)
    return sum(r[name]["accepted"] for r in rows) / proposed if proposed else 0.0


def tokens_per_target_forward(rows, name):
    return sum(r["new_tokens"] for r in rows) / sum(r[name]["target_forwards"] for r in rows)


def speedup(rows, name):
    return sum(r["baseline_seconds"] for r in rows) / sum(r[name]["seconds"] for r in rows)


def summarise(rows, names, n_boot=2000):
    """Point estimates and intervals per draft, plus paired differences vs names[0]."""
    out = {}
    for name in names:
        entry = {}
        for label, fn in (("acceptance", pooled_acceptance),
                          ("tokens_per_target_forward", tokens_per_target_forward),
                          ("speedup", speedup)):
            lo, hi = bootstrap_ci(rows, lambda rs, fn=fn: fn(rs, name), n_boot)
            entry[label] = {"value": fn(rows, name), "ci95": [lo, hi]}
        out[name] = entry
    base = names[0]
    for name in names[1:]:
        for label, fn in (("acceptance", pooled_acceptance), ("speedup", speedup)):
            diff = lambda rs, fn=fn: fn(rs, name) - fn(rs, base)
            lo, hi = bootstrap_ci(rows, diff, n_boot)
            out[name][f"{label}_minus_{base}"] = {"value": diff(rows), "ci95": [lo, hi]}
    return out


def run_prompt(target, drafts, ids, index, *, max_new_tokens, K, temperature, seed, device):
    """One prompt: baseline and every draft, in an order that rotates with `index`."""
    row = {"index": index, "new_tokens": max_new_tokens}
    jobs = ["baseline"] + list(drafts)
    shift = index % len(jobs)
    for job in jobs[shift:] + jobs[:shift]:
        torch.manual_seed(seed + index)
        if job == "baseline":
            (out, _), seconds = timed(lambda: autoregressive_generate_cached(
                target, ids, max_new_tokens, temperature), device)
            row["baseline_seconds"] = seconds
            row["baseline_tokens"] = out[0].tolist()
        else:
            (out, stats), seconds = timed(lambda: speculative_generate_cached(
                target, drafts[job], ids, max_new_tokens, K, temperature), device)
            row[job] = {"seconds": seconds, "proposed": stats["proposed"],
                        "accepted": stats["accepted"], "target_forwards": stats["target_forwards"],
                        "tokens": out[0].tolist()}
    if temperature == 0:
        for job in drafts:
            row[job]["identical_to_baseline"] = row[job]["tokens"] == row["baseline_tokens"]
    return row


def format_summary(summary, names):
    lines = [f"{'draft':<12} {'acceptance':<22} {'tokens / target fwd':<22} speedup"]
    cell = lambda e: f"{e['value']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]"
    for name in names:
        s = summary[name]
        lines.append(f"{name:<12} {cell(s['acceptance']):<22} {cell(s['tokens_per_target_forward']):<22} "
                     f"{s['speedup']['value']:.2f}x [{s['speedup']['ci95'][0]:.2f}, {s['speedup']['ci95'][1]:.2f}]")
    for name in names[1:]:
        for label in ("acceptance", "speedup"):
            d = summary[name][f"{label}_minus_{names[0]}"]
            lines.append(f"{name} minus {names[0]}, {label}: {d['value']:+.3f} "
                         f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    return "\n".join(lines)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from distill_data import encode_prompts, wikitext_prompts
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="gpt2-large")
    ap.add_argument("--drafts", nargs="+", required=True, metavar="NAME=MODEL",
                    help="The first one is the reference for paired differences")
    ap.add_argument("--prompts-file", help="One prompt per line; default is WikiText-103 test")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--prompt-tokens", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output", default="compare_drafts.json")
    args = ap.parse_args()

    pairs = [d.split("=", 1) for d in args.drafts]
    if any(len(p) != 2 for p in pairs) or len({n for n, _ in pairs}) != len(pairs):
        ap.error("--drafts takes distinct NAME=MODEL entries")
    names = [n for n, _ in pairs]
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target).to(args.device).eval()
    drafts = {}
    for name, path in pairs:
        validate_tokenizers(tok, AutoTokenizer.from_pretrained(path))
        drafts[name] = AutoModelForCausalLM.from_pretrained(path).to(args.device).eval()
    if args.prompts_file:
        texts = Path(args.prompts_file).read_text(encoding="utf-8").splitlines()[:args.count]
    else:
        texts = wikitext_prompts("test", args.count)
    prompts = encode_prompts(tok, texts, args.prompt_tokens).to(args.device)
    print(f"target: {args.target}  drafts: {dict(pairs)}  prompts: {prompts.shape[0]}  "
          f"K: {args.K}  temperature: {args.temperature}  threads: {torch.get_num_threads()}")

    settings = dict(max_new_tokens=args.max_new_tokens, K=args.K, temperature=args.temperature,
                    seed=args.seed, device=args.device)
    run_prompt(target, drafts, prompts[:1], 0, **{**settings, "max_new_tokens": 8})   # warm-up
    rows = []
    for i in range(prompts.shape[0]):
        rows.append(run_prompt(target, drafts, prompts[i:i + 1], i, **settings))
        print(f"prompt {i + 1}/{prompts.shape[0]}  " + "  ".join(
            f"{n}: {rows[-1][n]['accepted']}/{rows[-1][n]['proposed']}" for n in names), flush=True)
    summary = summarise(rows, names)
    print("\n" + format_summary(summary, names))
    if args.temperature == 0:
        same = all(r[n]["identical_to_baseline"] for r in rows for n in names)
        print(f"greedy outputs identical to the target's own: {same}")
    Path(args.output).write_text(json.dumps({"config": vars(args), "summary": summary, "prompts": rows}, indent=2),
                                 encoding="utf-8")
    print(f"per-prompt results saved to {args.output}")


if __name__ == "__main__":
    main()
