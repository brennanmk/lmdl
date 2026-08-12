"""
One-command driver reproducing the full LMDL vs PDDL study.

This is the standard, reproducible configuration -- the models, endpoints,
and stage order are fixed here as data (see STANDARD_*) rather than taken
from flags, so a bare ``run_all.py`` reruns the whole study. Use the
individual runners for ad-hoc single runs with other models or endpoints.

Stages, in order:

  1. sizes         representation size comparison (deterministic, no LLM)
  2. generate      write generated instance banks at easy/medium/hard
                   (deterministic, no LLM); the repair stage and any
                   difficulty sweep draw from these
  3. plan          the planning experiment across the model ladder; its
                   apb_nl arm generates the APB NL encoding in process, so
                   there is no separate preprocessing step
  4. generation    the action/predicate generation experiment across the
                   model ladder (apb_nl encodings also generated in process)
  5. repair        the domain-model repair experiment across the model ladder
                   over a short distractor (domain-size) ladder and both edit
                   granularities, scored on generated medium problems

followed by a summary table per results file (plan/generation and repair
results get format-appropriate tables). Each stage runs as a subprocess.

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

PIPELINE_CHOICES = ["lmdl", "pddl", "apb_nl"]
STAGE_CHOICES = ["sizes", "generate", "plan", "generation", "repair"]

_OPENROUTER = {
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
}
_NVIDIA = {
    "base_url": "https://integrate.api.nvidia.com/v1",
    "api_key_env": "NVIDIA_API_KEY",
}

# One assortment of models, run across *every* LLM stage (plan, generation,
# repair), so the model-capability axis is consistent throughout rather than a
# single model for some experiments and a spread for others. Each carries its
# endpoint; ``structured`` flags whether the endpoint supports JSON-schema
# constrained decoding (the lmdl_structured generation pipeline; NVIDIA's free
# endpoints don't reliably). gpt-4o is first as the AutoPlanBench-comparable
# reference point.
STANDARD_MODELS = [
    {"model": "openai/gpt-4o", **_OPENROUTER, "structured": True},
    {"model": "google/gemma-4-31b-it", **_NVIDIA, "structured": False},
    {"model": "mistralai/ministral-14b-instruct-2512", **_NVIDIA, "structured": False},
]

# The domain-repair experiment's standard config: a short distractor ladder
# (the domain-size axis), both edit granularities (so the size penalty
# decomposes), scored on generated medium problems. The full decomposition
# grid is an explicit opt-in via experiments/run_repair.py.
STANDARD_REPAIR = {
    "n_defects": ["1", "2"],
    "distractors": ["0", "8", "16"],
    "granularity": ["full", "targeted"],
    "problem_difficulty": "medium",
    "n_instances": "10",
}


def _generation_pipelines(spec: dict) -> List[str]:
    """The generation pipelines a model can run.

    :param spec: A model spec from :data:`STANDARD_MODELS`.
    :returns: ``lmdl``/``pddl``/``apb_nl`` plus ``lmdl_structured`` when the
        endpoint supports constrained decoding.
    """
    pipelines = ["lmdl", "pddl", "apb_nl"]
    if spec.get("structured"):
        pipelines.append("lmdl_structured")
    return pipelines


def run_stage(name: str, cmd: list) -> None:
    """Run one pipeline stage as a subprocess, echoing a banner.

    :param name: The stage name to print.
    :param cmd: The command to run, without the Python executable.
    :raises subprocess.CalledProcessError: If the stage exits non-zero.
    """
    print(f"\n{'=' * 60}\n== {name}\n{'=' * 60}", flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


def _slug(model: str) -> str:
    """Turn a model ID into a filename-safe results suffix.

    :param model: The model ID (may contain slashes).
    :returns: The ID with path separators replaced.
    """
    return model.replace("/", "_")


def _check_keys(stages: List[str]) -> None:
    """Verify every API key the selected stages will need is set.

    :param stages: The stages that will run.
    :raises SystemExit: Naming every missing environment variable.
    """
    needed = set()
    llm_stages = {"plan", "generation", "repair"}
    if llm_stages & set(stages):
        needed.update(m["api_key_env"] for m in STANDARD_MODELS)
    missing = sorted(v for v in needed if not os.environ.get(v))
    if missing:
        sys.exit(f"missing API key env var(s): {', '.join(missing)}")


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
    parser.add_argument("--n-instances", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--n-bank",
        type=int,
        default=20,
        help="Instances per (domain, difficulty) in the generate stage",
    )
    args = parser.parse_args()

    _check_keys(args.stages)
    outputs: List[str] = []

    if "sizes" in args.stages:
        run_stage(
            "Representation sizes",
            [str(EXPERIMENTS / "compare_sizes.py"), "--domains", *args.domains],
        )

    if "generate" in args.stages:
        run_stage(
            "Generate instance banks (easy/medium/hard)",
            [
                str(EXPERIMENTS / "generate_instances.py"),
                "--domains",
                *args.domains,
                "--n",
                str(args.n_bank),
            ],
        )

    if "plan" in args.stages:
        # The plan stage's apb_nl pipeline generates its NL encoding in process
        # (no preprocessing files); only the generation stage still needs them.
        for spec in STANDARD_MODELS:
            output = f"results/experiment_{_slug(spec['model'])}.jsonl"
            outputs.append(output)
            run_stage(
                f"Plan experiment: {spec['model']}",
                [
                    str(EXPERIMENTS / "run_experiment.py"),
                    *_endpoint_flags(spec),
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
        for spec in STANDARD_MODELS:
            output = f"results/generation_{_slug(spec['model'])}.jsonl"
            outputs.append(output)
            run_stage(
                f"Generation experiment: {spec['model']}",
                [
                    str(EXPERIMENTS / "run_generation.py"),
                    *_endpoint_flags(spec),
                    "--pipelines",
                    *_generation_pipelines(spec),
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

    if "repair" in args.stages:
        for spec in STANDARD_MODELS:
            output = f"results/repair_{_slug(spec['model'])}.jsonl"
            outputs.append(output)
            run_stage(
                f"Repair experiment: {spec['model']}",
                [
                    str(EXPERIMENTS / "run_repair.py"),
                    *_endpoint_flags(spec),
                    "--domains",
                    *args.domains,
                    "--n-defects",
                    *STANDARD_REPAIR["n_defects"],
                    "--distractors",
                    *STANDARD_REPAIR["distractors"],
                    "--granularity",
                    *STANDARD_REPAIR["granularity"],
                    "--problem-difficulty",
                    STANDARD_REPAIR["problem_difficulty"],
                    "--n-instances",
                    str(args.n_instances),
                    "--output",
                    output,
                ],
            )

    for output in outputs:
        run_stage(
            f"Summary: {output}",
            [str(EXPERIMENTS / "summarize_results.py"), output],
        )


if __name__ == "__main__":
    main()
