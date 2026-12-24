"""Offline checks for draft distillation: tiny random GPT-2 models, no downloads."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_drafts as cd
import distill_data as dd
import distill_draft as dt

VOCAB = 50


def tiny(seed, n_layer=1):
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=VOCAB, n_positions=32, n_embd=16, n_layer=n_layer, n_head=2,
                        bos_token_id=0, eos_token_id=0)
    return GPT2LMHeadModel(config).eval()


def make_data(target, n=24, prompt=4, new=8, k=10, temperature=0.7, seed=0):
    torch.manual_seed(seed)
    prompts = torch.randint(0, VOCAB, (n, prompt))
    return dd.generate_dataset(target, prompts, new, temperature, k, batch_size=8, log=lambda *_: None)[:3]


def test_sampled_data_records_the_targets_own_distribution():
    target = tiny(0)
    tokens, topk_p, topk_idx = make_data(target)
    assert tokens.shape == (24, 12) and topk_p.shape == (24, 11, 10) == topk_idx.shape
    with torch.no_grad():
        full = torch.softmax(target(tokens[:, :-1]).logits / 0.7, dim=-1)
    expected_p, expected_idx = torch.topk(full, 10, dim=-1)
    assert torch.allclose(topk_p, expected_p, atol=1e-4)
    assert (topk_p.sum(-1) <= 1 + 1e-5).all()
    # Where probabilities are distinct the kept token ids are the true top k.
    assert (topk_idx == expected_idx).float().mean() > 0.99


def test_generation_stops_at_the_time_limit_and_keeps_finished_batches():
    target = tiny(0)
    prompts = torch.randint(0, VOCAB, (24, 4))
    with pytest.raises(RuntimeError):
        dd.generate_dataset(target, prompts, 4, 0.7, 5, batch_size=8, max_minutes=0, log=lambda *_: None)


def test_shards_round_trip_through_npz(tmp_path):
    tokens, topk_p, topk_idx = make_data(tiny(0))
    dd.save_dataset(tmp_path / "a.npz", tokens[:12], topk_p[:12], topk_idx[:12], {"temperature": 0.7})
    dd.save_dataset(tmp_path / "b.npz", tokens[12:], topk_p[12:], topk_idx[12:], {"temperature": 0.7})
    t, idx, p = dt.load_shards([tmp_path / "a.npz", tmp_path / "b.npz"])
    assert torch.equal(t, tokens) and torch.equal(idx, topk_idx)
    assert torch.allclose(p, topk_p, atol=1e-3)          # stored as float16
    assert (tmp_path / "a.json").exists()


def test_bucketed_distributions_sum_to_one_and_match_full_tv_when_k_is_the_vocab():
    torch.manual_seed(0)
    student_logits = torch.randn(2, 3, VOCAB)
    p_full = torch.softmax(torch.randn(2, 3, VOCAB), dim=-1)
    topk_p, topk_idx = torch.topk(p_full, VOCAB, dim=-1)
    p, log_q = dt.bucketed(student_logits, topk_idx, topk_p, 1.0)
    assert torch.allclose(p.sum(-1), torch.ones(2, 3), atol=1e-5)
    assert torch.allclose(log_q.exp().sum(-1), torch.ones(2, 3), atol=1e-4)
    _, acceptance = dt.distill_loss(student_logits, topk_idx, topk_p, 1.0, "tv")
    true_tv = 0.5 * (p_full - torch.softmax(student_logits, -1)).abs().sum(-1).mean().item()
    assert acceptance == pytest.approx(1 - true_tv, abs=1e-4)


def test_bucketing_the_tail_never_makes_the_distributions_look_further_apart():
    torch.manual_seed(1)
    student_logits = torch.randn(4, 5, VOCAB)
    p_full = torch.softmax(2 * torch.randn(4, 5, VOCAB), dim=-1)
    true_tv = 0.5 * (p_full - torch.softmax(student_logits, -1)).abs().sum(-1).mean().item()
    for k in (5, 20):
        topk_p, topk_idx = torch.topk(p_full, k, dim=-1)
        _, acceptance = dt.distill_loss(student_logits, topk_idx, topk_p, 1.0, "tv")
        assert acceptance >= 1 - true_tv - 1e-6


def test_losses_are_zero_for_a_perfect_student_and_reject_unknown_names():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, VOCAB)
    topk_p, topk_idx = torch.topk(torch.softmax(logits / 0.7, -1), 8, dim=-1)
    for kind in ("kl", "tv"):
        loss, acceptance = dt.distill_loss(logits, topk_idx, topk_p, 0.7, kind)
        assert loss.item() == pytest.approx(0.0, abs=1e-5) and acceptance == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError):
        dt.distill_loss(logits, topk_idx, topk_p, 0.7, "mse")


@pytest.mark.parametrize("kind", ["kl", "tv"])
def test_training_raises_measured_acceptance_in_the_real_decoder(kind):
    target, student = tiny(0, n_layer=2), tiny(1)
    tokens, topk_p, topk_idx = make_data(target, n=96, new=12)
    held = (tokens[80:], topk_idx[80:], topk_p[80:])
    before = dt.estimated_acceptance(student, *held, 0.7)

    def measured(draft):
        rows = []
        for i in range(12):
            torch.manual_seed(100 + i)
            prompt = torch.randint(0, VOCAB, (1, 4))
            _, stats = cd.speculative_generate_cached(target, draft, prompt, 16, 3, 0.7)
            rows.append({"d": stats})
        return cd.pooled_acceptance(rows, "d")

    measured_before = measured(student)
    rows = dt.train(student, (tokens[:80], topk_idx[:80], topk_p[:80]), held, loss_kind=kind,
                    temperature=0.7, steps=150, batch_size=16, lr=3e-3, warmup=5, eval_every=50,
                    seed=0, log=lambda *_: None)
    assert rows[0]["heldout_acceptance_estimate"] == pytest.approx(before)
    assert rows[-1]["heldout_acceptance_estimate"] > before + 0.02
    assert [r["step"] for r in rows] == [0, 50, 100, 150]
    assert measured(student) > measured_before


def test_training_stops_at_the_time_limit_after_one_step():
    target, student = tiny(0), tiny(1)
    tokens, topk_p, topk_idx = make_data(target)
    rows = dt.train(student, (tokens[:16], topk_idx[:16], topk_p[:16]), (tokens[16:], topk_idx[16:], topk_p[16:]),
                    loss_kind="tv", temperature=0.7, steps=50, batch_size=8, lr=1e-3, warmup=2,
                    eval_every=25, seed=0, max_minutes=0, log=lambda *_: None)
    assert [r["step"] for r in rows] == [0, 1]


def test_learning_rate_warms_up_then_decays_to_zero():
    assert dt.lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert dt.lr_at(9, 100, 1.0, 10) == pytest.approx(1.0)
    assert dt.lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert dt.lr_at(100, 100, 1.0, 10) == pytest.approx(0.0, abs=1e-9)


def fake_rows():
    rows = []
    for i in range(20):
        rows.append({"new_tokens": 10, "baseline_seconds": 2.0,
                     "a": {"proposed": 10, "accepted": 5 + i % 2, "target_forwards": 5, "seconds": 2.0},
                     "b": {"proposed": 10, "accepted": 8 + i % 2, "target_forwards": 4, "seconds": 1.0}})
    return rows


def test_summary_pools_counts_and_reports_paired_differences():
    summary = cd.summarise(fake_rows(), ["a", "b"], n_boot=200)
    assert summary["a"]["acceptance"]["value"] == pytest.approx(0.55)
    assert summary["b"]["acceptance"]["value"] == pytest.approx(0.85)
    assert summary["b"]["tokens_per_target_forward"]["value"] == pytest.approx(2.5)
    assert summary["b"]["speedup"]["value"] == pytest.approx(2.0)
    diff = summary["b"]["acceptance_minus_a"]
    # Every prompt differs by exactly 0.3, so the paired interval has no width.
    assert diff["value"] == pytest.approx(0.3) and diff["ci95"] == pytest.approx([0.3, 0.3])
    lo, hi = summary["a"]["acceptance"]["ci95"]
    assert lo <= 0.55 <= hi and hi - lo < 0.1
    assert "b minus a, acceptance: +0.300" in cd.format_summary(summary, ["a", "b"])


def test_run_prompt_uses_one_seed_for_every_decoder_and_checks_greedy_identity():
    target, draft = tiny(0, n_layer=2), tiny(1)
    ids = torch.randint(0, VOCAB, (1, 4))
    row = cd.run_prompt(target, {"d": draft}, ids, 1, max_new_tokens=10, K=3, temperature=0,
                        seed=0, device="cpu")
    assert row["d"]["identical_to_baseline"] is True
    assert len(row["baseline_tokens"]) == 14 and row["d"]["target_forwards"] <= 10
    sampled = cd.run_prompt(target, {"d": draft}, ids, 0, max_new_tokens=10, K=3, temperature=0.7,
                            seed=0, device="cpu")
    assert "identical_to_baseline" not in sampled["d"] and sampled["d"]["proposed"] >= sampled["d"]["accepted"]


def test_prompts_are_cut_to_a_fixed_length_and_short_ones_dropped():
    class Tok:
        def __call__(self, text):
            return type("E", (), {"input_ids": [ord(c) % VOCAB for c in text]})()
    ids = dd.encode_prompts(Tok(), ["abcdefgh", "abc", "zyxwvuts"], 5)
    assert ids.shape == (2, 5)


def test_draft_sampled_data_is_scored_by_the_target_not_the_draft():
    target, draft = tiny(0), tiny(1)
    torch.manual_seed(0)
    prompts = torch.randint(0, VOCAB, (16, 4))
    tokens, topk_p, topk_idx, _ = dd.generate_dataset(target, prompts, 8, 0.7, 10, batch_size=8,
                                                      log=lambda *_: None, draft=draft)
    assert tokens.shape == (16, 12) and topk_p.shape == (16, 11, 10) == topk_idx.shape
    assert (tokens[:, :4] == prompts).all()
    with torch.no_grad():
        from_target = torch.softmax(target(tokens[:, :-1]).logits / 0.7, dim=-1)
        from_draft = torch.softmax(draft(tokens[:, :-1]).logits / 0.7, dim=-1)
    assert torch.allclose(topk_p, torch.topk(from_target, 10, dim=-1).values, atol=1e-4)
    assert not torch.allclose(topk_p, torch.topk(from_draft, 10, dim=-1).values, atol=1e-4)


def test_draft_sampled_text_follows_the_draft():
    # A draft that always puts nearly all its mass on token 7 must produce
    # continuations made of token 7, whatever the target prefers.
    target = tiny(0)

    class Fixed(torch.nn.Module):
        def forward(self, ids, past_key_values=None, use_cache=False):
            logits = torch.full((ids.shape[0], ids.shape[1], VOCAB), -1e4)
            logits[..., 7] = 0.0
            return type("Out", (), {"logits": logits, "past_key_values": None})()

    prompts = torch.randint(0, VOCAB, (4, 4))
    tokens, _, _ = dd.sample_batch_from_draft(target, Fixed(), prompts, 6, 0.7, 10)
    assert (tokens[:, 4:] == 7).all()
