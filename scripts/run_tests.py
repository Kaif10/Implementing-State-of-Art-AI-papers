"""Run each paper's offline tests in an isolated process, with no API credentials."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = [
    ("camel", "tests"),
    ("chain_of_agents", "tests"),
    ("multiagent_debate", "tests"),
    ("program_of_thoughts", "tests"),
    ("reflexion", "tests"),
    ("skillopt", "tests"),
    ("self_consistency", "tests"),
    ("least_to_most", "tests"),
    ("ircot", "tests"),
    ("flare", "tests"),
    ("self_rag", "tests"),
    ("scripts", "tests"),
]
MODELS = [("speculative_decoding", "tests"), ("s1_budget_forcing", "tests")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-models", action="store_true", help="Include synthetic decoding tests (requires torch and transformers)")
    args = parser.parse_args()
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "RUN_MODEL_TESTS"):
        env.pop(key, None)
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    failures = []
    for project, tests in CORE + (MODELS if args.include_models else []):
        print(f"\nTesting {project}", flush=True)
        try:
            result = subprocess.run([sys.executable, "-m", "pytest", *tests.split(), "-q", "-p", "no:cacheprovider"], cwd=ROOT / project, env=env, timeout=180)
            if result.returncode:
                failures.append(project)
        except subprocess.TimeoutExpired:
            print(f"Timed out: {project}", flush=True)
            failures.append(project)
    if failures:
        print("Failed projects: " + ", ".join(failures))
        return 1
    print("All selected project suites passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
