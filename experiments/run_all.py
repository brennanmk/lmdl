"""
One-command driver reproducing the full LMDL vs PDDL study.

This is the standard, reproducible configuration -- the models, endpoints,
and stage order are fixed here as data (see STANDARD_*) rather than taken
from flags, so a bare ``run_all.py`` reruns the whole study. Use the
individual runners for ad-hoc single runs with other models or endpoints.

Stages, in order:

  1. sizes         representation size comparison (deterministic, no LLM)
  2. plan          the planning experiment on the frontier model
                   (openai/gpt-4o via OpenRouter -- APB's own protocol
                   model), preceded by APB's NL preprocessing when the
                   apb_nl pipeline is requested and encodings are missing
  3. generation    the action/predicate generation experiment on the
                   frontier model plus single-GPU open models served by
                   NVIDIA's free endpoints

followed by a summary table per results file. Each stage runs as a
subprocess: the preprocessing stage chdirs into the APB submodule and
monkeypatches the OpenAI client, so it must not share a process with the
experiments.

Usage:
  OPENROUTER_API_KEY=... NVIDIA_API_KEY=... python experiments/run_all.py
  # smaller validation slice:
  python experiments/run_all.py --domains blocksworld --n-instances 2 --n-trials 1
  # skip stages:
  python experiments/run_all.py --stages sizes plan
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).parent.parent
EXPERIMENTS = ROOT / "experiments"
APB_ENCODINGS = ROOT / "results" / "apb_preprocessing"

PIPELINE_CHOICES = ["lmdl", "pddl", "apb_nl"]
STAGE_CHOICES = ["sizes", "plan", "generation"]

_OPENROUTER = {
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
}
_NVIDIA = {
    "base_url": "https://integrate.api.nvidia.com/v1",
    "api_key_env": "NVIDIA_API_KEY",
}

# The frontier model for the APB-comparable planning experiment; gpt-4o is
# what AutoPlanBench's own protocol uses.
STANDARD_PLAN_MODEL = {"model": "openai/gpt-4o", **_OPENROUTER}

# The generation experiment additionally covers single-GPU open models on
# NVIDIA's free endpoints (~40 requests/min each). The frontier model also
# runs the lmdl_structured pipeline (constrained decoding); the free
# endpoints don't reliably support JSON-schema response formats.
STANDARD_GENERATION_MODELS = [
    {
        "model": "openai/gpt-4o",
        **_OPENROUTER,
        "pipelines": ["lmdl", "pddl", "apb_nl", "lmdl_structured"],
    },
    {
        "model": "google/gemma-4-31b-it",
        **_NVIDIA,
        "pipelines": ["lmdl", "pddl", "apb_nl"],
    },
    {
        "model": "mistralai/ministral-14b-instruct-2512",
        **_NVIDIA,
        "pipelines": ["lmdl", "pddl", "apb_nl"],
    },
]


def run_stage(name: str, cmd: list) -> None:
    """Run one pipeline stage as a subprocess, echoing a banner.

    :param name: The stage name to print.
    :param cmd: The command to run, without the Python executable.
    :raises subprocess.CalledProcessError: If the stage exits non-zero.
    """
    print(f"\n{'=' * 60}\n== {name}\n{'=' * 60}", flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


def missing_seeds(domain: str, seeds: list) -> list:
    """Find seeds without a regenerated encoding for this domain.

    :param domain: The domain to check.
    :param seeds: The candidate seeds.
    :returns: The seeds whose encoding file is missing.
    """
    return [
        s
        for s in seeds
        if not (APB_ENCODINGS / domain / f"domain_encoding_seed{s}.txt").exists()
    ]


def _slug(model: str) -> str:
    """Turn a model ID into a filename-safe results suffix.

    :param model: The model ID (may contain slashes).
    :returns: The ID with path separators replaced.
    """
    return model.replace("/", "_")


def _check_keys(stages: List[str], pipelines: List[str]) -> None:
    """Verify every API key the selected stages will need is set.

    :param stages: The stages that will run.
    :param pipelines: The plan-stage pipelines (apb_nl needs preprocessing).
    :raises SystemExit: Naming every missing environment variable.
    """
    needed = set()
    if "plan" in stages:
        needed.add(STANDARD_PLAN_MODEL["api_key_env"])
        if "apb_nl" in pipelines:
            needed.add("OPENROUTER_API_KEY")  # preprocessing runs there
    if "generation" in stages:
        needed.update(m["api_key_env"] for m in STANDARD_GENERATION_MODELS)
    missing = sorted(v for v in needed if not os.environ.get(v))
    if missing:
        sys.exit(f"missing API key env var(s): {', '.join(missing)}")


def _run_preprocessing(args: argparse.Namespace) -> None:
    """Regenerate any missing APB encodings for the requested domains/seeds.

    :param args: The parsed command-line arguments.
    """
    todo = {
        domain: (
            args.seeds if args.force_preprocess else missing_seeds(domain, args.seeds)
        )
        for domain in args.domains
    }
    todo = {d: s for d, s in todo.items() if s}
    if not todo:
        print(
            "APB encodings already present for all domains; skipping "
            "preprocessing (use --force-preprocess to regenerate)."
        )
        return
    for domain, seeds in todo.items():
        run_stage(
            f"APB preprocessing: {domain} (seeds {seeds})",
            [
                str(EXPERIMENTS / "run_apb_preprocessing.py"),
                "--model",
                STANDARD_PLAN_MODEL["model"],
                "--domains",
                domain,
                "--seeds",
                *map(str, seeds),
            ],
        )


def _endpoint_flags(spec: Dict[str, str]) -> List[str]:
    """Turn a standard-model spec into runner command-line flags.

    :param spec: A dict with ``model``, ``base_url``, and ``api_key_env``.
    :returns: The corresponding ``--model/--base-url/--api-key-env`` flags.
    """
    return [
        "--model",
        spec["model"],
        "--base-url",
        spec["base_url"],
        "--api-key-env",
        spec["api_key_env"],
    ]


def main() -> None:
    """Parse command-line arguments and run the standard study."""
    parser = argparse.ArgumentParser(
        description="Reproduce the full LMDL vs PDDL study (standard config)"
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=STAGE_CHOICES,
        choices=STAGE_CHOICES,
        help="Stages to run (default: all)",
    )
    parser.add_argument(
        "--domains", nargs="+", default=["blocksworld", "gripper", "logistics"]
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=PIPELINE_CHOICES,
        choices=PIPELINE_CHOICES,
        help="Plan-stage pipelines (default: all three)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="APB preprocessing seeds (default: 1-5)",
    )
    parser.add_argument("--n-instances", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--force-preprocess",
        action="store_true",
        help="Regenerate APB encodings even if present",
    )
    args = parser.parse_args()

    _check_keys(args.stages, args.pipelines)
    outputs: List[str] = []

    if "sizes" in args.stages:
        run_stage(
            "Representation sizes",
            [str(EXPERIMENTS / "compare_sizes.py"), "--domains", *args.domains],
        )

    if "plan" in args.stages:
        if "apb_nl" in args.pipelines:
            _run_preprocessing(args)
        output = f"results/experiment_{_slug(STANDARD_PLAN_MODEL['model'])}.jsonl"
        outputs.append(output)
        run_stage(
            f"Plan experiment: {STANDARD_PLAN_MODEL['model']}",
            [
                str(EXPERIMENTS / "run_experiment.py"),
                *_endpoint_flags(STANDARD_PLAN_MODEL),
                "--domains",
                *args.domains,
                "--pipelines",
                *args.pipelines,
                "--n-instances",
                str(args.n_instances),
                "--n-trials",
                str(args.n_trials),
                "--max-retries",
                str(args.max_retries),
                "--output",
                output,
            ],
        )

    if "generation" in args.stages:
        for spec in STANDARD_GENERATION_MODELS:
            output = f"results/generation_{_slug(spec['model'])}.jsonl"
            outputs.append(output)
            run_stage(
                f"Generation experiment: {spec['model']}",
                [
                    str(EXPERIMENTS / "run_generation.py"),
                    *_endpoint_flags(spec),
                    "--pipelines",
                    *spec["pipelines"],
                    "--domains",
                    *args.domains,
                    "--n-trials",
                    str(args.n_trials),
                    "--max-retries",
                    str(args.max_retries),
                    "--output",
                    output,
                ],
            )

    for output in outputs:
        run_stage(
            f"Summary: {output}",
            [str(EXPERIMENTS / "summarize_results.py"), output],
        )
    usage = APB_ENCODINGS / "token_usage.json"
    if usage.exists():
        print(f"\nAPB preprocessing token usage: {usage}")


if __name__ == "__main__":
    main()
