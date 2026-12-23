"""Distil a draft model towards a target so more drafted tokens are accepted.

The data comes from `distill_data.py`: sequences sampled from the target with
the target's top-k next-token probabilities at every position. The student is
trained to match those distributions at the same temperature. Nothing here
runs the target.

Two losses, both computed on the target's top-k tokens plus one "rest" bucket
holding all remaining probability mass:

  kl   KL(p || q), the usual distillation loss.
  tv   total variation, 0.5 * sum |p - q|. Expected acceptance in speculative
       decoding is 1 - TV(p, q), so this optimises the acceptance rate itself.

Merging the tail into one bucket can only make two distributions look closer,
so `1 - TV` reported here is an upper estimate of the acceptance rate. The
real rate is measured by `compare_drafts.py`, which runs the decoder.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch


def load_shards(paths):
    """Concatenate .npz shards -> (tokens long [N, L], topk_idx long, topk_p float)."""
    toks, idxs, ps = [], [], []
    for path in paths:
        with np.load(path) as z:
            toks.append(z["tokens"].astype(np.int64))
            idxs.append(z["topk_idx"].astype(np.int64))
            ps.append(z["topk_p"].astype(np.float32))
    lengths = {t.shape[1] for t in toks}
    if len(lengths) != 1:
        raise ValueError(f"shards have different sequence lengths: {sorted(lengths)}")
    return (torch.from_numpy(np.concatenate(toks)), torch.from_numpy(np.concatenate(idxs)),
            torch.from_numpy(np.concatenate(ps)))


def bucketed(student_logits, topk_idx, topk_p, temperature):
    """Target p and student q over the target's top-k tokens plus a rest bucket.

    Returns (p [.., k+1], log_q [.., k+1]); both sum to 1 along the last axis.
    """
    log_q_full = torch.log_softmax(student_logits.float() / temperature, dim=-1)
    log_q_top = log_q_full.gather(-1, topk_idx)
    q_rest = (1.0 - log_q_top.exp().sum(-1, keepdim=True)).clamp_min(1e-8)
    p_rest = (1.0 - topk_p.sum(-1, keepdim=True)).clamp_min(0.0)
    p = torch.cat([topk_p, p_rest], dim=-1)
    p = p / p.sum(-1, keepdim=True)
    return p, torch.cat([log_q_top, q_rest.log()], dim=-1)


def distill_loss(student_logits, topk_idx, topk_p, temperature, kind):
    """Mean loss over positions, and the mean of 1 - TV (estimated acceptance)."""
    p, log_q = bucketed(student_logits, topk_idx, topk_p, temperature)
    tv = 0.5 * (p - log_q.exp()).abs().sum(-1)
    if kind == "tv":
        loss = tv.mean()
    elif kind == "kl":
        loss = (p * (p.clamp_min(1e-12).log() - log_q)).sum(-1).mean()
    else:
        raise ValueError(f"unknown loss {kind!r}")
    return loss, 1.0 - tv.mean().item()


@torch.no_grad()
def estimated_acceptance(student, tokens, topk_idx, topk_p, temperature, batch_size=8):
    """Mean 1 - TV over a held-out set (teacher-forced, bucketed)."""
    student.eval()
    total, batches = 0.0, 0
    for i in range(0, tokens.shape[0], batch_size):
        logits = student(tokens[i:i + batch_size, :-1]).logits
        _, acc = distill_loss(logits, topk_idx[i:i + batch_size], topk_p[i:i + batch_size], temperature, "tv")
        total += acc; batches += 1
    student.train()
    return total / batches


def lr_at(step, total_steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train(student, data, heldout, *, loss_kind, temperature, steps, batch_size, lr,
          warmup, eval_every, seed, max_minutes=None, log=print):
    """Train in place. Returns the log: one row per evaluation."""
    tokens, topk_idx, topk_p = data
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    student.train()
    start = time.time()
    rows = [{"step": 0, "seconds": 0.0, "heldout_acceptance_estimate":
             estimated_acceptance(student, *heldout, temperature)}]
    log(f"step 0  held-out 1-TV {rows[0]['heldout_acceptance_estimate']:.4f}")
    order, cursor, running = torch.randperm(tokens.shape[0], generator=gen), 0, []
    for step in range(steps):
        if cursor + batch_size > order.shape[0]:
            order, cursor = torch.randperm(tokens.shape[0], generator=gen), 0
        pick = order[cursor:cursor + batch_size]; cursor += batch_size
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, lr, warmup)
        logits = student(tokens[pick, :-1]).logits
        loss, _ = distill_loss(logits, topk_idx[pick], topk_p[pick], temperature, loss_kind)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        out_of_time = max_minutes is not None and (time.time() - start) / 60 >= max_minutes
        if (step + 1) % eval_every == 0 or step + 1 == steps or out_of_time:
            acc = estimated_acceptance(student, *heldout, temperature)
            rows.append({"step": step + 1, "seconds": round(time.time() - start, 1),
                         "train_loss": sum(running) / len(running),
                         "heldout_acceptance_estimate": acc})
            log(f"step {step + 1}  loss {rows[-1]['train_loss']:.4f}  held-out 1-TV {acc:.4f}"
                f"  {rows[-1]['seconds'] / (step + 1):.1f}s/step")
            running = []
        if out_of_time:
            log(f"time limit reached at step {step + 1}")
            break
    student.eval()
    return rows


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help=".npz shards from distill_data.py")
    ap.add_argument("--student", default="distilgpt2")
    ap.add_argument("--loss", choices=["kl", "tv"], default="tv")
    ap.add_argument("--temperature", type=float, default=0.7, help="Must match the data's temperature")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--heldout", type=int, default=64, help="Sequences kept out of training")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="distilled_draft")
    args = ap.parse_args()

    for path in args.data:
        meta = Path(path).with_suffix(".json")
        if meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["temperature"] != args.temperature:
            ap.error(f"{path} was sampled at a different temperature")
    torch.manual_seed(args.seed)
    tokens, topk_idx, topk_p = load_shards(args.data)
    if tokens.shape[0] < 8:
        ap.error("not enough sequences to hold any out")
    args.heldout = min(args.heldout, tokens.shape[0] // 4)
    held = slice(tokens.shape[0] - args.heldout, None)
    seen = slice(0, tokens.shape[0] - args.heldout)
    student = AutoModelForCausalLM.from_pretrained(args.student)
    print(f"student: {args.student}  loss: {args.loss}  train sequences: {tokens[seen].shape[0]}"
          f"  held out: {args.heldout}  threads: {torch.get_num_threads()}")
    rows = train(student, (tokens[seen], topk_idx[seen], topk_p[seen]),
                 (tokens[held], topk_idx[held], topk_p[held]),
                 loss_kind=args.loss, temperature=args.temperature, steps=args.steps,
                 batch_size=args.batch_size, lr=args.lr, warmup=args.warmup,
                 eval_every=args.eval_every, seed=args.seed, max_minutes=args.max_minutes)
    out = Path(args.output)
    student.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.student).save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"config": vars(args), "log": rows}, indent=2), encoding="utf-8")
    print(f"held-out 1-TV: {rows[0]['heldout_acceptance_estimate']:.4f} -> "
          f"{rows[-1]['heldout_acceptance_estimate']:.4f}; saved to {out}")


if __name__ == "__main__":
    main()
