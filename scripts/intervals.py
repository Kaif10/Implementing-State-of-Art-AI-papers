"""Confidence intervals for the accuracy tables in the project READMEs.

Reads the per-example result files already in the repository and prints, for
each comparison, the accuracy of both arms with a Wilson 95% interval, the
paired difference with a bootstrap 95% interval, how many examples each arm
alone got right, and an exact McNemar p-value. Standard library only, fixed
seed, no model or API calls.

    python scripts/intervals.py
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[bool], b: list[bool], n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Percentile 95% interval for mean(b) - mean(a), resampling examples."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be the same non-zero length")
    diffs = [int(y) - int(x) for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def compare(a: list[bool], b: list[bool]) -> dict:
    """Summary of baseline a against method b on the same examples."""
    n = len(a)
    ka, kb = sum(a), sum(b)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return {
        "n": n,
        "a": (ka, wilson(ka, n)),
        "b": (kb, wilson(kb, n)),
        "diff": (kb - ka) / n,
        "diff_ci": paired_bootstrap(a, b),
        "only_a": only_a,
        "only_b": only_b,
        "p": mcnemar_exact(only_a, only_b),
    }


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def show(label: str, name_a: str, name_b: str, a: list[bool], b: list[bool]) -> None:
    c = compare(a, b)
    lo, hi = c["diff_ci"]
    verdict = "interval excludes zero" if lo > 0 or hi < 0 else "interval includes zero"
    print(f"{label}")
    print(f"  {name_a}: {pct(c['a'][0], c['n'])}")
    print(f"  {name_b}: {pct(c['b'][0], c['n'])}")
    print(
        f"  difference: {100 * c['diff']:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] ({verdict}); "
        f"only {name_a} right: {c['only_a']}, only {name_b} right: {c['only_b']}; McNemar p = {c['p']:.3g}"
    )


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def by_method(rows: list[dict], key: str, a: str, b: str) -> tuple[list[bool], list[bool]]:
    """Pair rows of two methods on `key`, keeping only examples both ran on."""
    left = {r[key]: bool(r["correct"]) for r in rows if r["method"] == a}
    right = {r[key]: bool(r["correct"]) for r in rows if r["method"] == b}
    keys = [k for k in left if k in right]
    return [left[k] for k in keys], [right[k] for k in keys]


def main() -> None:
    print("== program_of_thoughts")
    for name, file in [("GSM-Hard", "gsm_hard_cot_vs_pot_gpt-4o-mini.jsonl"), ("GSM8K", "gsm8k_cot_vs_pot_gpt-4o-mini.jsonl")]:
        rows = read_jsonl(ROOT / "program_of_thoughts" / "results" / file)
        show(name, "CoT", "PoT", *by_method(rows, "index", "cot", "pot"))

    print("\n== self_consistency")
    rows = read_jsonl(ROOT / "self_consistency" / "results" / "gsm8k_greedy_vs_sc_gpt-4o-mini.jsonl")
    show("GSM8K", "greedy", "self-consistency", [bool(r["greedy_correct"]) for r in rows], [bool(r["sc_correct"]) for r in rows])

    print("\n== least_to_most")
    rows = read_jsonl(ROOT / "least_to_most" / "results" / "last_letter_gpt-4o-mini.jsonl")
    for words in sorted({len(r["item"].split(",")) for r in rows}):
        sub = [r for r in rows if len(r["item"].split(",")) == words]
        show(f"last letter, {words} words", "CoT", "least-to-most", *by_method(sub, "item", "cot", "least_to_most"))
    rows = read_jsonl(ROOT / "least_to_most" / "results" / "gsm8k_gpt-4o-mini.jsonl")
    show("GSM8K", "CoT", "least-to-most", *by_method(rows, "item", "cot", "least_to_most"))

    print("\n== s1_budget_forcing")
    base = ROOT / "s1_budget_forcing" / "results" / "gsm8k_r1-distill-1.5b"
    free = {r["index"]: bool(r["correct"]) for r in read_jsonl(base / "gsm8k_waits0.jsonl")}
    for setting in ["cap32", "cap64", "cap128", "cap256", "waits1", "waits2", "waits4"]:
        other = {r["index"]: bool(r["correct"]) for r in read_jsonl(base / f"gsm8k_{setting}.jsonl")}
        keys = [k for k in free if k in other]
        show(f"{setting} against unforced, first 50 questions", "unforced", setting, [free[k] for k in keys], [other[k] for k in keys])
    w0, w1 = dict(free), {r["index"]: bool(r["correct"]) for r in read_jsonl(base / "gsm8k_waits1.jsonl")}
    for f in sorted((base / "paired").glob("gsm8k_waits0_from*.jsonl")):
        w0.update({r["index"]: bool(r["correct"]) for r in read_jsonl(f)})
    for f in sorted((base / "paired").glob("gsm8k_waits1_from*.jsonl")):
        w1.update({r["index"]: bool(r["correct"]) for r in read_jsonl(f)})
    keys = sorted(k for k in w0 if k in w1)
    show("one Wait against unforced, all paired questions", "unforced", "one Wait", [w0[k] for k in keys], [w1[k] for k in keys])

    print("\n== skillopt (counts only; per-question results were not saved)")
    for label, k, n in [("no skill, 40 test questions", 0, 40), ("trained skill, 40 test questions", 38, 40),
                        ("no skill, 100 fresh questions", 0, 100), ("loaded skill, 100 fresh questions", 98, 100)]:
        print(f"  {label}: {pct(k, n)}")


if __name__ == "__main__":
    main()
