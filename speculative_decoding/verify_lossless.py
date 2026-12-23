"""
Correctness check: speculative decoding is *lossless*.

The paper's central claim is that speculative decoding samples from EXACTLY the
target model's distribution. Two empirical checks on real checkpoints:

1. Greedy (temperature = 0): the output must be token-for-token identical to
   greedy autoregressive decoding from the target model.

2. Sampling (temperature > 0): over many runs, the empirical distribution of
   the first generated token under speculative decoding must match the target
   model's true distribution (compared by total variation distance). Both the
   uncached and the KV-cached path are checked.

The multi-token (joint) distribution is checked offline on small
prefix-dependent toy models in tests/test_decoding.py.

    python verify_lossless.py
    python verify_lossless.py --draft gpt2 --target gpt2-large --samples 1000
"""

import argparse
import math
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import pick_device, validate_tokenizers
from speculative_decoding import (autoregressive_generate, logits_to_probs,
                                  speculative_generate, speculative_generate_cached,
                                  autoregressive_generate_cached)

PROMPT = "The capital of France is"


def main():
    ap = argparse.ArgumentParser(description="Empirical losslessness checks")
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--target", default="gpt2")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--device", default=None)
    ap.add_argument("--samples", type=int, default=4000,
                    help="samples per distribution in the sampling check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.samples < 1:
        ap.error("samples must be positive")

    device = args.device or pick_device()
    try:
        tok = AutoTokenizer.from_pretrained(args.target)
        validate_tokenizers(tok, AutoTokenizer.from_pretrained(args.draft))
        target = AutoModelForCausalLM.from_pretrained(args.target).to(device).eval()
        draft = AutoModelForCausalLM.from_pretrained(args.draft).to(device).eval()
    except OSError as error:
        # Not cached and no network (or a wrong name): say so instead of a traceback.
        print(f"could not load {args.draft!r} / {args.target!r}: {error}", file=sys.stderr)
        print("Run once with network access to download them, or pass --draft/--target "
              "for a cached pair. The offline checks are in tests/ (python -m pytest tests -q).",
              file=sys.stderr)
        return 2
    print(f"device: {device}   draft: {args.draft}   target: {args.target}")
    torch.manual_seed(args.seed)
    ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)

    # --- Test 1: greedy decoding must be identical -------------------------- #
    base, _ = autoregressive_generate(target, ids, 20, temperature=0.0)
    cached_base, _ = autoregressive_generate_cached(target, ids, 20, temperature=0.0)
    assert torch.equal(base, cached_base), "cached baseline differs from reference"
    print(f"[greedy] target: {tok.decode(base[0], skip_special_tokens=True)!r}")
    for generate in (speculative_generate, speculative_generate_cached):
        spec, _ = generate(target, draft, ids, 20, K=4, temperature=0.0)
        identical = torch.equal(base, spec)
        print(f"[greedy] {generate.__name__} identical to target argmax decoding: {identical}")
        assert identical, f"{generate.__name__} differs from reference"

    # --- Test 2: sampling distribution must match the target ---------------- #
    # A single empirical TV number is meaningless without a yardstick: with a
    # 50k-token vocab and a finite sample, even sampling DIRECTLY from the target
    # has a large TV to its own analytic distribution. So we compare several
    # empirical distributions against the target's true p(.):
    #   - speculative samples   -> should match the target's sampling noise
    #   - direct target samples -> the sampling-noise yardstick
    #   - draft samples         -> a different distribution; should be far off
    # Losslessness means: TV(spec) ~= TV(target_direct)  <<  TV(draft).
    with torch.no_grad():
        true_p = logits_to_probs(target(ids).logits[:, -1, :], temperature=1.0)[0]
        draft_p = logits_to_probs(draft(ids).logits[:, -1, :], temperature=1.0)[0]

    N = args.samples

    def tv_of(sampler):
        counts = torch.zeros_like(true_p)
        for _ in range(N):
            counts[sampler()] += 1
        emp = counts / counts.sum()
        return 0.5 * (emp - true_p).abs().sum().item()

    tv_spec = tv_of(lambda: speculative_generate(target, draft, ids, 1, K=4, temperature=1.0)[0][0, -1])
    tv_cached = tv_of(lambda: speculative_generate_cached(target, draft, ids, 1, K=4, temperature=1.0)[0][0, -1])
    tv_direct = tv_of(lambda: torch.multinomial(true_p, 1).item())
    tv_draft = tv_of(lambda: torch.multinomial(draft_p, 1).item())

    print(f"\n[sampling] TV distance to the target's true distribution, {N} samples each:")
    print(f"  speculative (uncached) : {tv_spec:.4f}   <- should match the yardstick")
    print(f"  speculative (KV-cached): {tv_cached:.4f}   <- should match the yardstick")
    print(f"  direct target sample   : {tv_direct:.4f}   <- sampling-noise yardstick")
    print(f"  draft model            : {tv_draft:.4f}   <- a DIFFERENT distribution")
    # Bounded-difference concentration: each TV statistic changes by at most
    # 1/N when one sample changes. Under the null, both have equal expectation.
    # A union bound gives this conservative two-sided comparison tolerance.
    tolerance = 2 * math.sqrt(math.log(4 / 0.01) / (2 * N))
    for name, tv in (("uncached", tv_spec), ("KV-cached", tv_cached)):
        assert abs(tv - tv_direct) <= tolerance, f"{name} TV differs beyond sampling tolerance"
    print(f"  TV yardstick agreement within tolerance {tolerance:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
