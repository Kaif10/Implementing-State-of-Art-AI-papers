# Implementing SOTA AI Papers

[![Offline regression tests](https://github.com/Kaif10/Implementing-State-of-Art-AI-papers/actions/workflows/tests.yml/badge.svg)](https://github.com/Kaif10/Implementing-State-of-Art-AI-papers/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Readable Python implementations of 13 research papers in LLM inference, reasoning,
retrieval, and agent coordination. Each project makes its core algorithm explicit,
states where it departs from the paper, ships offline tests, and includes a screen
recording of the real command running.

![Speculative decoding: draft and verify, with output identical to the target model](speculative_decoding/media/terminal-demo.gif)

## Start here

The two projects that run open models directly and control the decoding loop, and
where the measurements say something the papers do not:

- **[Speculative decoding](speculative_decoding)**: draft/verify sampling with
  KV-cache management and a statistical test that the output distribution matches
  the target model. The paper's speedup formula overshoots on every machine tested;
  timing the verification pass directly and feeding that into the formula predicts
  the measured speedup to within 0.09x on CPUs and 0.15x on a GPU. The draft
  model is then fine-tuned to match the target's distributions: acceptance on
  100 held-out prompts rises from 0.623 to 0.665 when sampling (paired
  difference +0.042, 95% interval +0.025 to +0.061), with output unchanged.
  Training on text sampled from the draft, as the DistillSpec paper recommends,
  did no better (+0.034).
- **[s1 budget forcing](s1_budget_forcing)**: suppress a reasoning model's
  end-of-thinking token and inject "Wait". Capping the thinking budget costs
  accuracy at every step (20% at 32 tokens up to 72% uncapped), but forcing extra
  thinking gave no gain over 300 paired GSM8K questions (10 answers fixed, 12
  broken).

Then, for prompting, retrieval and agent loops over an API:

- **[SkillOpt](skillopt)**: optimize a skill document for a frozen model
  with bounded edits and validation-gated acceptance.
- **[Least-to-Most prompting](least_to_most)**: problem decomposition
  with a length-generalisation sweep against chain of thought.
- **[Self-RAG](self_rag)** and **[IRCoT](ircot)**: retrieval loops with a
  `--trace` flag that prints every retrieval decision, critique, and reasoning step.

## Implemented papers

### Decoding and test-time compute (open models, local inference)

| Folder | Paper | What the demo shows |
|--------|-------|---------------------|
| [speculative_decoding](speculative_decoding) | [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | Identical greedy output with fewer target forward passes |
| [s1_budget_forcing](s1_budget_forcing) | [s1: Simple Test-Time Scaling (budget forcing)](https://arxiv.org/abs/2501.19393) | A reasoning model re-checking its work each time "Wait" is injected |

### Reasoning and prompting

| Folder | Paper | What the demo shows |
|--------|-------|---------------------|
| [self_consistency](self_consistency) | [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) | Ten sampled reasoning paths outvoting a wrong greedy answer |
| [least_to_most](least_to_most) | [Least-to-Most Prompting Enables Complex Reasoning in LLMs](https://arxiv.org/abs/2205.10625) | Sequential subproblem solving next to a chain-of-thought baseline |
| [program_of_thoughts](program_of_thoughts) | [Program of Thoughts Prompting](https://arxiv.org/abs/2211.12588) | Generated program, isolated execution, graded answer |
| [reflexion](reflexion) | [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) | A failed trial, the reflection it produced, and the retry |
| [skillopt](skillopt) | [SkillOpt: Executive Strategy for Self-Evolving Agent Skills](https://arxiv.org/abs/2605.23904) | Proposed skill edits accepted or rejected on validation accuracy |

### Retrieval

| Folder | Paper | What the demo shows |
|--------|-------|---------------------|
| [self_rag](self_rag) | [Self-RAG: Learning to Retrieve, Generate, and Critique](https://arxiv.org/abs/2310.11511) | Per-passage relevance, support, and usefulness scores |
| [flare](flare) | [Active Retrieval Augmented Generation (FLARE)](https://arxiv.org/abs/2305.06983) | Retrieval triggered only when token confidence drops below a threshold |
| [ircot](ircot) | [Interleaving Retrieval with Chain-of-Thought for Multi-Step QA (IRCoT)](https://arxiv.org/abs/2212.10509) | A second-hop document retrieved from the first reasoning step |

### Multi-agent

| Folder | Paper | What the demo shows |
|--------|-------|---------------------|
| [multiagent_debate](multiagent_debate) | [Improving Factuality and Reasoning through Multiagent Debate](https://arxiv.org/abs/2305.14325) | Three agents disagreeing in round 1 and converging in round 2 |
| [chain_of_agents](chain_of_agents) | [Chain of Agents: LLMs Collaborating on Long-Context Tasks](https://arxiv.org/abs/2406.02818) | Worker agents passing evidence across chunks to a manager |
| [camel](camel) | [CAMEL: Communicative Agents for "Mind" Exploration of LLM Society](https://arxiv.org/abs/2303.17760) | Role-playing user and assistant agents, with the termination rule that fired |

## Measured results

Small-scale runs, reported as measured, including where a method does not beat its
baseline. Each project README gives the command, model, seed, and the per-example
output file behind every number. Brackets are 95% intervals: Wilson intervals on
each accuracy and a paired bootstrap on each difference, recomputed from the
per-example files by `python scripts/intervals.py`.

| Project | Setup | Baseline | Method |
|---------|-------|----------|--------|
| [Speculative decoding](speculative_decoding) | GPT-2 pairs, hosted CPU runners, 9 runs | 1.00x | 0.76x to 1.40x by machine; identical greedy output in all 9 |
| [Speculative decoding](speculative_decoding) | GPT-2 pairs, Colab GPU, 3 pairs | 1.00x | 1.09x to 1.29x at the best draft length |
| [Speculative decoding](speculative_decoding) | Draft fine-tuned on the target's distributions, 100 held-out prompts, sampling | Acceptance 0.623, 0.91x | Acceptance 0.665, 0.97x (+0.042 [+0.025, +0.061]) |
| [Speculative decoding](speculative_decoding) | Same drafts, greedy decoding | Acceptance 0.749, 1.10x | Acceptance 0.792, 1.19x (+0.043 [+0.035, +0.050]) |
| [s1 budget forcing](s1_budget_forcing) | GSM8K, n=50, R1-Distill 1.5B, thinking capped at 32 / 64 / 128 / 256 tokens | 20% / 40% / 56% / 68% | Uncapped 72% [58, 83]; loss outside the noise at 32, 64 and 128 |
| [s1 budget forcing](s1_budget_forcing) | GSM8K, n=300, end of thinking suppressed once with "Wait" | Unforced 78.0% [73, 82] | 77.3% [72, 82]; difference -0.7 points [-3.7, +2.3] (no gain) |
| [Least-to-Most](least_to_most) | Last-letter concatenation, 12 words, n=50, gpt-4o-mini | CoT 32% [21, 46] | Least-to-most 66% [52, 78]; +34 points [+14, +54] |
| [Least-to-Most](least_to_most) | Last-letter concatenation, 8 words, n=50 | CoT 70% [56, 81] | Least-to-most 76% [63, 86]; +6 points [-12, +24] (within noise) |
| [Self-Consistency](self_consistency) | GSM8K, n=100, 10 samples, gpt-4o-mini | Greedy CoT 91% [84, 95] | Self-consistency 94% [88, 97]; +3 points [0, +7], McNemar p = 0.25 (within noise) |
| [SkillOpt](skillopt) | Bundled formatting task, 40 held-out questions, gpt-4o-mini | No skill 0% [0, 9] | Trained skill 95% [83, 99] |
| [Program of Thoughts](program_of_thoughts) | GSM-Hard (large numbers), n=200, gpt-4o-mini | CoT 55.0% [48, 62] | PoT 84.5% [79, 89]; +29.5 points [+23.0, +36.0] |
| [Program of Thoughts](program_of_thoughts) | GSM8K, n=200, gpt-4o-mini | CoT 94.0% [90, 97] | PoT 92.0% [87, 95]; -2.0 points [-5.5, +1.5] (within noise) |

Program of Thoughts shows where the method pays off: on plain GSM8K a strong model
rarely slips on the arithmetic, so the two are level, but when the same questions
get large numbers chain of thought drops 39 points and PoT drops 7.5.

For s1, the thinking budget controls accuracy on the way down: every cut to the
budget costs accuracy. Forcing extra thinking with "Wait" did not help this 1.5B
model on GSM8K: over 300 questions it fixed 10 answers and broke 12. The paper shows
that gain for its own fine-tuned 32B model on harder benchmarks, which are not run here.

Speculative decoding always returns the target model's exact greedy output, but on
CPUs its speed depends on the machine: the four runs on Intel Xeon runners had a
draft length faster than plain decoding (best 1.07x to 1.40x) and the five on AMD
EPYC runners were slower (best 0.76x to 0.85x). The paper's formula assumes checking
several drafted tokens costs one target forward; measured here it costs 1.6x to 3.5x,
and with that measured cost the formula predicts the observed speedup to within
0.09x. On a Colab GPU that cost drops to 1.1x to 1.6x and all three pairs beat plain
decoding at their best draft length (1.09x to 1.29x), still short of the paper's 2x
to 3x because these GPT-2 drafts are only 4x to 7x cheaper than their targets.

## Setup and tests

Use **Python 3.12**. Install a project's `requirements.txt` in a virtual environment.
API-backed examples read `OPENAI_API_KEY` from the environment; local-model examples
document their model and hardware requirements.

Run the offline regression suite from the repository root:

```bash
python -m pip install -r requirements-test.txt
python scripts/run_tests.py
```

Include the decoding tests with CPU PyTorch and Transformers installed:

```bash
python -m pip install -r requirements-test-models.txt
python scripts/run_tests.py --include-models
```

The tests cover scoring and answer parsing, data separation between few-shot
demonstrations and evaluation sets, prompt budgets, agent state and termination,
retrieval decisions, and decoding mechanics, using fake clients and small synthetic
models. They need no API keys or model downloads. GitHub Actions runs the full
offline suite on every push.

## Demos

Every project README opens with a recording of its demo command. Eleven are
real-time screen captures made by `scripts/record_terminal_demos.py`. Speculative
decoding and s1 load models too large for the development laptop, so their demos
are terminal sessions captured on a GitHub-hosted runner by
`.github/workflows/demo-recordings.yml`, with pauses longer than three seconds
shortened. The command, source commit, backend, and terminal transcript for each one
are saved in the project's `media/` folder.

## Project layout

Each folder is self-contained: paper link, the algorithm as implemented, an
"Exceptions" or "Differences from the paper" section, an entry point, and tests.
API-based adaptations and inference-only implementations are identified in their
project documentation.

## License

[MIT](LICENSE)
