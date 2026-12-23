"""Checks for the interval arithmetic behind the README accuracy tables."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import intervals as iv  # noqa: E402


def test_wilson_matches_known_values():
    lo, hi = iv.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4)
    assert hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = iv.wilson(0, 20)
    assert lo == 0.0
    assert hi == pytest.approx(0.1611, abs=1e-4)


def test_wilson_stays_inside_unit_interval_and_contains_the_estimate():
    for k, n in [(0, 5), (5, 5), (1, 3), (38, 40), (234, 300)]:
        lo, hi = iv.wilson(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_rejects_empty_sample():
    with pytest.raises(ValueError):
        iv.wilson(0, 0)


def test_mcnemar_exact_values():
    assert iv.mcnemar_exact(0, 0) == 1.0
    assert iv.mcnemar_exact(0, 3) == pytest.approx(0.25)
    assert iv.mcnemar_exact(3, 0) == pytest.approx(0.25)
    assert iv.mcnemar_exact(5, 5) == 1.0
    assert iv.mcnemar_exact(12, 10) == pytest.approx(0.8318, abs=1e-4)


def test_paired_bootstrap_is_deterministic_and_brackets_the_difference():
    a = [True] * 30 + [False] * 20
    b = [True] * 25 + [False] * 5 + [True] * 15 + [False] * 5
    first = iv.paired_bootstrap(a, b)
    assert first == iv.paired_bootstrap(a, b)
    diff = (sum(b) - sum(a)) / len(a)
    assert first[0] <= diff <= first[1]


def test_paired_bootstrap_of_identical_arms_is_zero():
    a = [True, False, True, True]
    assert iv.paired_bootstrap(a, a) == (0.0, 0.0)


def test_paired_bootstrap_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        iv.paired_bootstrap([True], [True, False])


def test_compare_counts_discordant_pairs():
    a = [True, True, False, False, True]
    b = [True, False, True, True, True]
    c = iv.compare(a, b)
    assert (c["only_a"], c["only_b"]) == (1, 2)
    assert c["diff"] == pytest.approx(0.2)
    assert c["a"][0] == 3 and c["b"][0] == 4


def test_by_method_pairs_only_shared_examples():
    rows = [
        {"index": 0, "method": "cot", "correct": True},
        {"index": 0, "method": "pot", "correct": False},
        {"index": 1, "method": "cot", "correct": False},
    ]
    assert iv.by_method(rows, "index", "cot", "pot") == ([True], [False])


def test_repository_result_files_give_the_reported_counts():
    rows = iv.read_jsonl(iv.ROOT / "program_of_thoughts" / "results" / "gsm_hard_cot_vs_pot_gpt-4o-mini.jsonl")
    cot, pot = iv.by_method(rows, "index", "cot", "pot")
    assert (sum(cot), sum(pot), len(cot)) == (110, 169, 200)
    rows = iv.read_jsonl(iv.ROOT / "self_consistency" / "results" / "gsm8k_greedy_vs_sc_gpt-4o-mini.jsonl")
    assert (sum(r["greedy_correct"] for r in rows), sum(r["sc_correct"] for r in rows)) == (91, 94)


def test_main_runs_on_the_repository_files(capsys):
    iv.main()
    out = capsys.readouterr().out
    assert "234/300 = 78.0% [73, 82]" in out
    assert "232/300 = 77.3% [72, 82]" in out
