"""Offline algorithm checks: real tensors/caches, no model downloads."""
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speculative_decoding as sd
from experiment import measure_cost_ratio, predicted_speedup, speedup_from_measured_costs


class TinyCausalModel:
    """Prefix-dependent logits; rejected tokens left in cache change predictions."""
    def __init__(self, mode="target", probabilities=None, table=None):
        self.mode = mode
        self.probabilities = probabilities
        self.table = table      # next-token probabilities indexed by prefix sum

    def __call__(self, ids, past_key_values=None, use_cache=False):
        keys = ids.float()[:, None, :, None]
        if past_key_values is not None:
            keys, _ = past_key_values.update(keys, keys, 0)
        sums = keys[:, 0, :, 0].long().cumsum(-1)[:, -ids.shape[1]:]
        if self.table is not None:
            logits = torch.tensor(self.table).log()[sums % len(self.table)]
        elif self.probabilities is not None:
            logits = torch.tensor(self.probabilities).log().expand(1, ids.shape[1], -1)
        else:
            preferred = (sums + 1) % 5
            if self.mode == "reject":
                preferred = (preferred + 1) % 5
            elif self.mode == "partial":
                preferred = (preferred + (sums % 3 == 0).long()) % 5
            logits = torch.full((*preferred.shape, 5), -20.0)
            logits.scatter_(-1, preferred.unsqueeze(-1), 20.0)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


@pytest.mark.parametrize("prompt", [[[1]], [[2, 1, 3]]])
@pytest.mark.parametrize("K", [1, 3, 5])
@pytest.mark.parametrize("mode", ["target", "reject", "partial"])
def test_cached_and_reference_greedy_equivalence(prompt, K, mode):
    ids = torch.tensor(prompt)
    target, draft = TinyCausalModel(), TinyCausalModel(mode)
    reference, _ = sd.autoregressive_generate(target, ids, 11, temperature=0)
    cached, _ = sd.autoregressive_generate_cached(target, ids, 11, temperature=0)
    assert torch.equal(reference, cached)
    for generate in (sd.speculative_generate, sd.speculative_generate_cached):
        actual, stats = generate(target, draft, ids, 11, K=K, temperature=0)
        assert torch.equal(actual, reference)
        if mode == "target":
            assert stats["acceptance_rate"] == 1
        elif mode == "reject":
            assert stats["accepted"] == 0
        else:
            assert 0 < stats["accepted"] < stats["proposed"]


@pytest.mark.parametrize("generate", [sd.speculative_generate, sd.speculative_generate_cached])
def test_sampling_matches_known_target(generate):
    torch.manual_seed(42)
    target = TinyCausalModel(probabilities=[0.2, 0.8])
    draft = TinyCausalModel(probabilities=[0.85, 0.15])
    hits = 0
    n = 1600
    for _ in range(n):
        ids, _ = generate(target, draft, torch.tensor([[0]]), 1, K=2)
        hits += ids[0, -1].item()
    # More than five standard deviations at p=.8; catches missing residual correction.
    assert abs(hits / n - 0.8) < 0.055


# Prefix-dependent toy distributions: the row is picked by (sum of prefix) % 3.
TARGET_TABLE = [[0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.3, 0.5, 0.2]]
DRAFT_TABLE = [[0.2, 0.5, 0.3], [0.6, 0.2, 0.2], [0.25, 0.25, 0.5]]


def exact_joint(table, prompt_sum, length):
    """Exact probability of every `length`-token continuation."""
    joint = {}
    for tokens in itertools.product(range(3), repeat=length):
        prob, total = 1.0, prompt_sum
        for token in tokens:
            prob *= table[total % len(table)][token]
            total += token
        joint[tokens] = prob
    return joint


@pytest.mark.parametrize("generate,K", [(sd.speculative_generate, 2),
                                        (sd.speculative_generate_cached, 2),
                                        (sd.speculative_generate_cached, 4)])
def test_multi_token_joint_distribution_matches_target(generate, K):
    """Losslessness beyond the first token: 3-token sequences (several rounds,
    rejections and cache crops included) follow the target's exact joint."""
    torch.manual_seed(1234)
    target, draft = TinyCausalModel(table=TARGET_TABLE), TinyCausalModel(table=DRAFT_TABLE)
    prompt = torch.tensor([[1, 2]])
    expected = exact_joint(TARGET_TABLE, 3, 3)
    n = 2000
    counts = dict.fromkeys(expected, 0)
    for _ in range(n):
        ids, _ = generate(target, draft, prompt, 3, K=K)
        counts[tuple(ids[0, 2:].tolist())] += 1
    chi2 = sum((counts[seq] - n * p) ** 2 / (n * p) for seq, p in expected.items())
    # 26 degrees of freedom: mean 26, and P(chi2 > 60) is about 1e-4.
    assert chi2 < 60
    # The check has teeth: sequences drawn from the draft alone would give a
    # chi2 in the hundreds against the target's joint.
    draft_joint = exact_joint(DRAFT_TABLE, 3, 3)
    assert sum(n * (draft_joint[seq] - p) ** 2 / p for seq, p in expected.items()) > 500


@pytest.mark.parametrize("generate", [sd.speculative_generate, sd.speculative_generate_cached])
def test_boundaries(generate):
    model = TinyCausalModel()
    ids = torch.tensor([[1]])
    result, stats = generate(model, model, ids, 0)
    assert torch.equal(result, ids) and stats["target_forwards"] == 0
    result, _ = generate(model, model, ids, 1, K=5, temperature=0)
    assert result.shape == (1, 2)
    for invalid_k in [0, -1]:
        with pytest.raises(ValueError):
            generate(model, model, ids, 1, K=invalid_k)
    with pytest.raises(ValueError):
        generate(model, model, torch.empty((1, 0), dtype=torch.long), 1)
    with pytest.raises(ValueError):
        generate(model, model, ids.repeat(2, 1), 1)
    with pytest.raises(ValueError):
        generate(model, model, ids, -1)


def test_probability_precision_and_configuration():
    logits = torch.tensor([[0., 1., 2.]], dtype=torch.float16)
    p = sd.logits_to_probs(logits, 1, top_k=1)
    assert p.dtype == torch.float32
    assert p.tolist() == [[0., 0., 1.]]
    for temperature in [-1, float("nan")]:
        with pytest.raises(ValueError):
            sd.logits_to_probs(logits, temperature)
    with pytest.raises(ValueError):
        sd.logits_to_probs(logits, 1, top_k=4)


def test_speedup_estimate_handles_perfect_acceptance():
    assert predicted_speedup(3, 1, 0) == 4
    assert predicted_speedup(3, 1, 0.25, extra_draft_steps=1) == 2


def test_speedup_estimate_matches_the_paper_formula():
    K, alpha, c = 4, 0.7, 0.2
    paper = (1 - alpha ** (K + 1)) / ((1 - alpha) * (c * K + 1))
    assert predicted_speedup(K, alpha, c) == pytest.approx(paper)
    # Our cached loop pays for K+1 draft forwards per round.
    assert predicted_speedup(K, alpha, c, extra_draft_steps=1) == pytest.approx(
        paper * (c * K + 1) / (c * (K + 1) + 1))


def test_cost_ratio_is_unbiased_by_measurement_order(monkeypatch):
    """Identical models must give c == 1 even if the machine speeds up midway."""
    import experiment
    model = TinyCausalModel()
    clock = {"calls": 0}

    def drifting_timed(fn, device):
        clock["calls"] += 1
        # Everything is 3x slower for the first 26 timed calls (warm-up/drift),
        # which used to land entirely on whichever model was measured first.
        return fn(), 0.003 if clock["calls"] <= 26 else 0.001

    monkeypatch.setattr(experiment, "timed", drifting_timed)
    c, t_draft, t_target = measure_cost_ratio(model, model, torch.tensor([[1, 2, 3]]))
    assert c == 1 and t_draft == t_target == 0.001


def test_timing_synchronizes_before_and_after(monkeypatch):
    import benchmark
    calls = []
    monkeypatch.setattr(benchmark, "synchronize", lambda device: calls.append("sync"))
    result, elapsed = benchmark.timed(lambda: calls.append("forward") or 42, "cpu")
    assert calls == ["sync", "forward", "sync"]
    assert result == 42 and elapsed >= 0


def test_equal_vocab_sizes_are_not_sufficient():
    from benchmark import validate_tokenizers
    target = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1})
    other = SimpleNamespace(get_vocab=lambda: {"a": 1, "b": 0})
    validate_tokenizers(target, target)
    with pytest.raises(ValueError, match="mappings"):
        validate_tokenizers(target, other)


class _FakeTokenizer:
    pad_token = eos_token = "<eos>"

    def get_vocab(self):
        return {"a": 0}

    def __call__(self, text, return_tensors):
        return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens):
        return " ".join(str(i) for i in ids.tolist())


def _tiny_gpt2(seed):
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=17, n_positions=64, n_embd=16, n_layer=1, n_head=2)
    return GPT2LMHeadModel(config).eval()


def test_benchmark_reports_measured_equality(monkeypatch, capsys):
    import benchmark
    models = {"draft": _tiny_gpt2(1), "target": _tiny_gpt2(2)}
    monkeypatch.setattr(benchmark.AutoTokenizer, "from_pretrained", lambda name: _FakeTokenizer())
    monkeypatch.setattr(benchmark.AutoModelForCausalLM, "from_pretrained",
                        lambda name, dtype: models[name])
    argv = ["benchmark.py", "--draft", "draft", "--target", "target", "--device", "cpu",
            "--max-new-tokens", "12", "--K", "3"]
    monkeypatch.setattr(sys, "argv", argv + ["--temperature", "0"])
    benchmark.main()
    out = capsys.readouterr().out
    assert "outputs identical:      True" in out and "saved)" in out
    # With sampling the line is whatever torch.equal measured, and no
    # unconditional "identical" claim is printed.
    monkeypatch.setattr(sys, "argv", argv + ["--temperature", "1.0"])
    benchmark.main()
    out = capsys.readouterr().out
    baseline, speculative = (out.split("--- baseline output ---")[1]
                             .split("=" * 64)[0].split("--- speculative output ---"))
    measured = baseline.strip() == speculative.strip()
    assert f"outputs identical:      {measured}" in out
    assert "normally differ" in out


def test_verify_lossless_explains_missing_models(monkeypatch, capsys):
    import verify_lossless

    def missing(name, **kwargs):
        raise OSError(f"{name} is not cached")

    monkeypatch.setattr(verify_lossless.AutoTokenizer, "from_pretrained", missing)
    monkeypatch.setattr(sys, "argv", ["verify_lossless.py", "--draft", "d", "--target", "t",
                                      "--device", "cpu"])
    assert verify_lossless.main() == 2
    err = capsys.readouterr().err
    assert "could not load 'd' / 't'" in err and "--draft/--target" in err


def test_random_transformer_cache_matches_reference():
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(7)
    config = GPT2Config(vocab_size=17, n_positions=32, n_embd=16, n_layer=1, n_head=2)
    target = GPT2LMHeadModel(config).eval()
    draft = GPT2LMHeadModel(config).eval()
    for prompt in ([[1]], [[1, 2, 3]]):
        ids = torch.tensor(prompt)
        reference, _ = sd.autoregressive_generate(target, ids, 8, temperature=0)
        cached, _ = sd.autoregressive_generate_cached(target, ids, 8, temperature=0)
        speculative, _ = sd.speculative_generate_cached(target, draft, ids, 8, K=3, temperature=0)
        assert torch.equal(reference, cached)
        assert torch.equal(reference, speculative)


def test_measured_cost_prediction_reduces_to_the_formula_when_verification_is_one_forward():
    K, alpha, c = 4, 0.7, 0.1
    assert speedup_from_measured_costs(K, alpha, c * 2.0, 2.0, 2.0) == pytest.approx(
        predicted_speedup(K, alpha, c, extra_draft_steps=1))
    # Verification that costs three single forwards cuts the expected speedup.
    assert speedup_from_measured_costs(K, alpha, c * 2.0, 2.0, 6.0) < 1.0
