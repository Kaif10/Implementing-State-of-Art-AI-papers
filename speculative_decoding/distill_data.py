"""Build distillation data for a draft model: sampled text plus the target's distributions.

Speculative decoding accepts a drafted token with probability min(1, p/q), so
the expected acceptance at a position is 1 - TV(p, q), where p and q are the
target's and the draft's next-token distributions at the sampling temperature.
During decoding the committed text is distributed exactly as the target's own
samples, so the contexts that matter are continuations sampled from the target.

This script samples such continuations and keeps, for every position, the
target's top-k next-token probabilities at the sampling temperature. With
`--sample-from DRAFT` the text is sampled from the draft instead and the target
only scores it, which is the data source DistillSpec recommends: it covers the
contexts the draft itself wanders into inside a block of drafted tokens. The mass
outside the top-k is kept as one "rest" bucket by `distill_draft.py`, so the
student can be trained later without running the target again.

Output (.npz): tokens [N, L] uint16, topk_idx [N, L-1, k] uint16,
topk_p [N, L-1, k] float16. Row t of the distributions predicts tokens[:, t+1].
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch


def wikitext_prompts(split, count, offset=0, seed=0, min_words=40):
    """Paragraphs from WikiText-103, shuffled with a fixed seed, as prompts.

    Train and test splits are disjoint, so prompts used for distillation data
    (train) never overlap the prompts used to compare drafts (test).
    """
    from datasets import load_dataset
    rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]
    paragraphs = [r.strip() for r in rows
                  if len(r.split()) >= min_words and not r.lstrip().startswith("=")]
    random.Random(seed).shuffle(paragraphs)
    picked = paragraphs[offset:offset + count]
    if len(picked) < count:
        raise ValueError(f"asked for {count} prompts at offset {offset}, only {len(picked)} available")
    return picked


def encode_prompts(tokenizer, texts, prompt_tokens):
    """First `prompt_tokens` token ids of each text; shorter texts are dropped."""
    rows = []
    for text in texts:
        ids = tokenizer(text).input_ids[:prompt_tokens]
        if len(ids) == prompt_tokens:
            rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def sample_batch(model, prompt_ids, new_tokens, temperature, k):
    """Sample continuations for a batch with a KV cache.

    Every token is sampled from the target's full distribution; only the stored
    record of that distribution is cut to the top k.
    Returns (tokens [B, P+new], topk_p [B, P+new-1, k], topk_idx [same]).
    """
    out = model(prompt_ids, use_cache=True)
    cache = out.past_key_values
    probs = torch.softmax(out.logits.float() / temperature, dim=-1)      # [B, P, V]
    p, idx = torch.topk(probs, k, dim=-1)
    all_p, all_idx = [p], [idx]
    next_probs = probs[:, -1]
    tokens = prompt_ids
    for step in range(new_tokens):
        nxt = torch.multinomial(next_probs, 1)
        tokens = torch.cat([tokens, nxt], dim=-1)
        if step == new_tokens - 1:
            break
        out = model(nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_probs = torch.softmax(out.logits[:, -1].float() / temperature, dim=-1)
        p, idx = torch.topk(next_probs, k, dim=-1)
        all_p.append(p[:, None])
        all_idx.append(idx[:, None])
    return tokens, torch.cat(all_p, dim=1), torch.cat(all_idx, dim=1)


@torch.no_grad()
def sample_batch_from_draft(target, draft, prompt_ids, new_tokens, temperature, k):
    """Sample continuations from the draft, then score them with the target.

    The draft samples every token from its own full distribution with a KV
    cache; the target runs once over the finished sequences and its top-k
    next-token probabilities are recorded for every position.
    Returns the same shapes as `sample_batch`.
    """
    out = draft(prompt_ids, use_cache=True)
    cache = out.past_key_values
    tokens = prompt_ids
    for step in range(new_tokens):
        probs = torch.softmax(out.logits[:, -1].float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1)
        tokens = torch.cat([tokens, nxt], dim=-1)
        if step == new_tokens - 1:
            break
        out = draft(nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    logits = target(tokens[:, :-1]).logits.float()
    p, idx = torch.topk(torch.softmax(logits / temperature, dim=-1), k, dim=-1)
    return tokens, p, idx


def generate_dataset(model, prompt_ids, new_tokens, temperature, k, batch_size,
                     max_minutes=None, log=print, draft=None):
    """Sample all prompts in batches, stopping early at `max_minutes`.

    Text comes from `model` (the target) unless `draft` is given, in which
    case the draft samples it and the target scores it.
    """
    start = time.time()
    toks, ps, idxs = [], [], []
    for i in range(0, prompt_ids.shape[0], batch_size):
        if max_minutes is not None and (time.time() - start) / 60 >= max_minutes:
            log(f"time limit reached after {i} prompts")
            break
        batch = prompt_ids[i:i + batch_size]
        if draft is None:
            t, p, idx = sample_batch(model, batch, new_tokens, temperature, k)
        else:
            t, p, idx = sample_batch_from_draft(model, draft, batch, new_tokens, temperature, k)
        toks.append(t.cpu()); ps.append(p.cpu()); idxs.append(idx.cpu())
        done = sum(x.shape[0] for x in toks)
        rate = done * new_tokens / (time.time() - start)
        log(f"{done}/{prompt_ids.shape[0]} sequences  {rate:.1f} new tokens/s")
    if not toks:
        raise RuntimeError("no batch finished inside the time limit")
    return torch.cat(toks), torch.cat(ps), torch.cat(idxs), time.time() - start


def save_dataset(path, tokens, topk_p, topk_idx, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tokens=tokens.numpy().astype(np.uint16),
                        topk_idx=topk_idx.numpy().astype(np.uint16),
                        topk_p=topk_p.numpy().astype(np.float16))
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="gpt2-large")
    ap.add_argument("--sample-from", default=None, metavar="DRAFT",
                    help="Sample the text from this draft model instead of the target; the target only scores it")
    ap.add_argument("--prompts-file", help="One prompt per line; default is WikiText-103 train")
    ap.add_argument("--count", type=int, default=512, help="Number of prompts")
    ap.add_argument("--offset", type=int, default=0, help="Offset into the shuffled WikiText paragraphs")
    ap.add_argument("--prompt-tokens", type=int, default=16)
    ap.add_argument("--new-tokens", type=int, default=112)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k-kept", type=int, default=64, help="Target probabilities kept per position")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output", default="distill_data/shard0.npz")
    args = ap.parse_args()
    if args.temperature <= 0:
        ap.error("temperature must be positive: greedy decoding has nothing to distil")

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.target)
    if args.prompts_file:
        texts = Path(args.prompts_file).read_text(encoding="utf-8").splitlines()[args.offset:args.offset + args.count]
    else:
        texts = wikitext_prompts("train", args.count, args.offset)
    prompt_ids = encode_prompts(tok, texts, args.prompt_tokens).to(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.target).to(args.device).eval()
    draft = None
    if args.sample_from:
        draft = AutoModelForCausalLM.from_pretrained(args.sample_from).to(args.device).eval()
    print(f"target: {args.target}  text sampled from: {args.sample_from or args.target}  "
          f"prompts: {prompt_ids.shape[0]}  threads: {torch.get_num_threads()}")
    tokens, topk_p, topk_idx, seconds = generate_dataset(
        model, prompt_ids, args.new_tokens, args.temperature, args.top_k_kept,
        args.batch_size, args.max_minutes, draft=draft)
    kept_mass = float(topk_p.float().sum(-1).mean())
    meta = {**vars(args), "sequences": tokens.shape[0], "sequence_length": tokens.shape[1],
            "seconds": round(seconds, 1), "mean_mass_in_top_k": round(kept_mass, 4)}
    save_dataset(args.output, tokens, topk_p, topk_idx, meta)
    print(f"saved {tokens.shape[0]} sequences of {tokens.shape[1]} tokens to {args.output}")
    print(f"mean target probability mass inside the top {args.top_k_kept}: {kept_mass:.4f}")


if __name__ == "__main__":
    main()
