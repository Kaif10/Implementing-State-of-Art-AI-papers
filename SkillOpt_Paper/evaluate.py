"""Evaluate a saved skill on a fresh held-out test set.

    python evaluate.py best_skill.md
    python evaluate.py best_skill.md --backend openai

The evaluation questions are generated as one more split after the training
run's train/validation/test splits, so they are disjoint from everything the
skill was trained or selected on. Pass the same --seed and split sizes that
were given to train.py (the defaults match train.py's defaults).
"""

from __future__ import annotations

import argparse

from skillopt import (
    HuggingFaceBackend,
    NumberFormattingTask,
    OpenAIBackend,
    SkillDocument,
    SkillOpt,
    SkillOptConfig,
)
from skillopt.task import generate_disjoint_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved SkillOpt skill.")
    parser.add_argument("skill_path")
    parser.add_argument("--backend", choices=["hf", "openai"], default="hf")
    parser.add_argument(
        "--model",
        default=None,
        help="model name (default: Qwen/Qwen2.5-1.5B-Instruct for hf, gpt-4.1-mini for openai)",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "bfloat16", "float16"],
        help="hf only: model dtype (bfloat16 halves memory on low-RAM machines)",
    )
    parser.add_argument("--eval-size", type=int, default=100,
                        help="number of fresh evaluation questions")
    parser.add_argument("--seed", type=int, default=SkillOptConfig.seed,
                        help="seed of the training run")
    parser.add_argument("--train-size", type=int, default=SkillOptConfig.train_size)
    parser.add_argument("--val-size", type=int, default=SkillOptConfig.val_size)
    parser.add_argument("--test-size", type=int, default=SkillOptConfig.test_size,
                        help="test split size of the training run")
    args = parser.parse_args()

    if args.backend == "hf":
        kwargs = {"model": args.model} if args.model else {}
        backend = HuggingFaceBackend(dtype=args.dtype, **kwargs)
    else:
        backend = OpenAIBackend(seed=args.seed, **({"model": args.model} if args.model else {}))
    task = NumberFormattingTask()
    # Rebuild the training run's splits and take one more split after them:
    # disjoint from train, validation and test by construction.
    test = generate_disjoint_splits(
        task, (args.train_size, args.val_size, args.test_size, args.eval_size), args.seed
    )[-1]

    optimizer = SkillOpt(backend, task, SkillOptConfig())
    skill = SkillDocument.load(args.skill_path)

    no_skill = optimizer.score(SkillDocument(), test)
    with_skill = optimizer.score(skill, test)

    print(f"evaluated on {args.eval_size} fresh held-out questions")
    print(f"no skill:      {no_skill:.3f}")
    print(f"loaded skill:  {with_skill:.3f}")
    print(f"improvement:   {with_skill - no_skill:+.3f}")


if __name__ == "__main__":
    main()
