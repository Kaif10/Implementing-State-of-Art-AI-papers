"""
Reproduction experiment: do our measurements obey the paper's analysis?

Leviathan et al. (2023) give a closed form for the expected speedup of
speculative decoding (their Eq. for the "expected improvement factor"):

        speedup(K, alpha, c) =        1 - alpha^(K+1)
                               ------------------------------
                               (1 - alpha) * (c * K + 1)

  alpha = per-token acceptance rate (how often the target accepts a draft token)
  K     = draft length (the paper's gamma)
  c     = cost of one draft forward / one target forward (wall-clock)

This script measures alpha and the wall-clock speedup across a sweep of K,
independently measures c, and compares the measured speedup with the formula.
Our cached implementation runs K+1 draft forwards per round (one extra to keep
the draft cache complete), so the "predicted" column uses c * (K + 1) + 1 in
the denominator; the paper's own c * K + 1 value is saved alongside it.

The estimate is idealized: it assumes the target verifies K+1 positions for the
price of one single-token forward. That holds when the hardware has parallel
headroom (a GPU at batch size 1) and fails on a busy CPU, where the measured
speedup can fall well below the prediction, and below 1.

Default pair: distilgpt2 (draft) + gpt2 (target), small enough for a laptop
CPU. Pass --draft / --target for any two checkpoints that share a tokenizer.
"""

import json
import statistics
from pathlib import Path

import argparse
import platform
import sys

import torch

# Windows consoles default to cp1252, which cannot print the Greek letters below.
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
from transformers import AutoModelForCausalLM, AutoTokenizer

from speculative_decoding import (autoregressive_generate_cached,
                                  speculative_generate_cached, _prime)
from benchmark import pick_device, timed, validate_tokenizers


def predicted_speedup(K, alpha, c, extra_draft_steps=0):
    """Idealized estimate; optionally account for our extra draft cache update."""
    if K < 1 or not 0 <= alpha <= 1 or c < 0:
        raise ValueError("expected K >= 1, alpha in [0, 1], c >= 0")
    # Geometric sum also handles perfect acceptance without 0/0.
    return sum(alpha ** i for i in range(K + 1)) / (c * (K + extra_draft_steps) + 1)


def measure_cost_ratio(target, draft, input_ids, reps=20, warmup=3):
    """Cost ratio c from single-token decode latency at the prompt length.

    Prefill is excluded. The two models are timed alternately, swapping which
    goes first, so warm-up and machine drift hit both equally; the minimum of
    the repeats is used because timing noise only ever adds time.
    """
    def time_fwd(model):
        cache, anchor = _prime(model, input_ids)
        _, elapsed = timed(
            lambda: model(anchor, past_key_values=cache, use_cache=True),
            input_ids.device,
        )
        return elapsed

    durations = {"draft": [], "target": []}
    models = [("draft", draft), ("target", target)]
    with torch.no_grad():
        for i in range(warmup + reps):
            for name, model in (models if i % 2 == 0 else reversed(models)):
                elapsed = time_fwd(model)
                if i >= warmup:
                    durations[name].append(elapsed)
    t_draft, t_target = min(durations["draft"]), min(durations["target"])
    return t_draft / t_target, t_draft, t_target


def measure_verify_cost(target, input_ids, Ks, reps=10, warmup=2):
    """Seconds for one cached target forward over K+1 new positions, per K.

    This is what a verification step costs. The paper's formula prices it at
    one single-token forward; here it is timed directly, the same way as the
    single-token forward in measure_cost_ratio (minimum of the repeats).
    """
    costs = {}
    with torch.no_grad():
        for K in Ks:
            times = []
            for i in range(warmup + reps):
                cache, anchor = _prime(target, input_ids)
                verify_in = anchor.repeat(1, K + 1)
                _, elapsed = timed(
                    lambda: target(verify_in, past_key_values=cache, use_cache=True),
                    input_ids.device,
                )
                if i >= warmup:
                    times.append(elapsed)
            costs[K] = min(times)
    return costs


def speedup_from_measured_costs(K, alpha, t_draft, t_target, t_verify):
    """Expected speedup when a round costs K+1 draft forwards plus one timed verification."""
    tokens_per_round = sum(alpha ** i for i in range(K + 1))
    return tokens_per_round * t_target / ((K + 1) * t_draft + t_verify)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--target", default="gpt2")
    ap.add_argument("--prompt", default="The key idea behind speculative decoding is")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--Ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None,
                    help="float16 / bfloat16 / float32 (default: float16 on mps/cuda, float32 on cpu)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", default="experiment_results.json",
                    help="Save configuration and individual timings for audit")
    args = ap.parse_args()
    if args.repeats < 1 or args.max_new_tokens < 1 or any(k < 1 for k in args.Ks):
        ap.error("repeats, max-new-tokens and Ks must be positive")

    device = args.device or pick_device()
    dtype_name = args.dtype or ("float16" if device in ("mps", "cuda") else "float32")
    dtype = getattr(torch, dtype_name)
    print(f"device: {device}  dtype: {dtype_name}  threads: {torch.get_num_threads()}")
    print(f"target: {args.target}   draft: {args.draft}\n")

    tok = AutoTokenizer.from_pretrained(args.target)
    validate_tokenizers(tok, AutoTokenizer.from_pretrained(args.draft))
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=dtype).to(device).eval()
    draft = AutoModelForCausalLM.from_pretrained(args.draft, dtype=dtype).to(device).eval()
    ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)
    n = args.max_new_tokens

    # --- measure the cost ratio c ----------------------------------------- #
    c, td, tt = measure_cost_ratio(target, draft, ids)
    print(f"per-forward latency  draft={td*1e3:.1f} ms  target={tt*1e3:.1f} ms"
          f"  ->  c = {c:.3f}")
    verify = measure_verify_cost(target, ids, args.Ks)
    print("verification forward over K+1 positions, relative to one single-token forward:")
    print("  " + "  ".join(f"K={K}: {verify[K] / tt:.2f}x" for K in args.Ks) + "\n")

    # Warm up each path, then retain every synchronized timing.
    def measure(fn):
        fn()
        runs = []
        for repeat in range(args.repeats):
            torch.manual_seed(args.seed + repeat)
            (_, stats), seconds = timed(fn, device)
            runs.append({"seconds": seconds, **stats})
        return runs

    gen_kwargs = dict(temperature=args.temperature, top_k=args.top_k)
    baseline = measure(lambda: autoregressive_generate_cached(target, ids, n, **gen_kwargs))
    base_t = statistics.median(r["seconds"] for r in baseline)
    results = []
    print(f"baseline median: {base_t:.2f}s ({n / base_t:.2f} tok/s)")
    print(" K  acceptance  tgt fwd   tok/s  speedup  formula (c*(K+1)+1)  with measured verify cost")
    for K in args.Ks:
        runs = measure(lambda: speculative_generate_cached(
            target, draft, ids, n, K=K, **gen_kwargs))
        spec_t = statistics.median(r["seconds"] for r in runs)
        alpha = statistics.mean(r["acceptance_rate"] for r in runs)
        forwards = statistics.mean(r["target_forwards"] for r in runs)
        estimate = predicted_speedup(K, alpha, c, extra_draft_steps=1)
        costed = speedup_from_measured_costs(K, alpha, td, tt, verify[K])
        row = {"K": K, "runs": runs, "median_seconds": spec_t,
               "acceptance_rate": alpha, "mean_target_forwards": forwards,
               "tokens_per_second": n / spec_t, "speedup": base_t / spec_t,
               "speedup_min": base_t / max(r["seconds"] for r in runs),
               "speedup_max": base_t / min(r["seconds"] for r in runs),
               "predicted_speedup": estimate,
               "verify_seconds": verify[K], "verify_cost_ratio": verify[K] / tt,
               "predicted_with_measured_verify": costed,
               "paper_formula_speedup": predicted_speedup(K, alpha, c)}
        results.append(row)
        print(f"{K:2d} {alpha:11.3f} {forwards:8.1f} {n / spec_t:7.2f} "
              f"{base_t / spec_t:7.2f}x {estimate:12.2f}x {costed:20.2f}x")

    report = {"config": vars(args), "device": device, "dtype": dtype_name,
              "torch_version": torch.__version__, "threads": torch.get_num_threads(),
              "platform": platform.platform(), "processor": platform.processor(),
              "cost_ratio": c,
              "draft_decode_seconds": td, "target_decode_seconds": tt,
              "baseline": baseline, "baseline_median_seconds": base_t,
              "baseline_tokens_per_second": n / base_t, "results": results}
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Raw timings saved to {args.output}")
    print("The formula assumes constant acceptance and that verifying K+1 positions")
    print("costs one single-token target forward. The last column replaces that")
    print("assumption with the verification cost timed above; what remains between it")
    print("and the measured speedup is sampling, cache bookkeeping and Python overhead.")


if __name__ == "__main__":
    main()
