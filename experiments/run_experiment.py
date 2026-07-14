"""
Experiment runner: LMDL vs PDDL LLM planning comparison.

Compares three end-to-end pipelines, each a (context, output format) pair
kept internally consistent:

  lmdl     -- LMDL all the way: NL context derived from the schema (no LLM
              preprocessing), plan as a JSON action sequence
  pddl     -- PDDL all the way: raw domain.pddl as context, plan as a PDDL
              action sequence
  apb_nl   -- APB's pipeline: their LLM-generated NL domain encoding as
              context, plan as a PDDL action sequence (APB's NL plan output
              is ultimately translated to PDDL for validation; we skip the
              translation step and ask for PDDL directly)

For each (domain, problem instance, pipeline), prompts the LLM to generate a
plan and records structural validity, type validity, plan validity (forward
simulation), and token counts. The apb_nl pipeline additionally requires the
one-time preprocessing measured by experiments/run_apb_preprocessing.py; lmdl and
pddl need none.

Usage:
  python experiments/run_experiment.py \\
    --model openai/gpt-4o \\
    --domains blocksworld gripper \\
    --n-instances 5 \\
    --output results/experiment.jsonl

Any OpenAI-compatible /v1 endpoint works via --base-url / --api-key-env
(default: OpenRouter with OPENROUTER_API_KEY). Requires: pip install openai
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lmdl.pddl import load_problem
from lmdl.schema import DomainSchema, load_domain_schema
from experiments.harness.context import (
    ContextResult,
    lmdl_domain_context,
    apb_nl_context,
    pddl_raw_context,
)
from experiments.harness.evaluate import evaluate_lmdl_plan, evaluate_pddl_plan
from experiments.harness.metrics import TrialResult

APB_DATA = ROOT / "experiments" / "autoplanbench" / "data"
APB_ENCODINGS = ROOT / "results" / "apb_preprocessing"
DOMAINS_DIR = ROOT / "experiments" / "domains"

# pipeline name -> (context_source, output_format)
PIPELINES = {
    "lmdl": ("lmdl", "lmdl"),
    "pddl": ("pddl_raw", "pddl"),
    "apb_nl": ("apb_nl", "pddl"),
}

DOMAIN_CONFIG = {
    "blocksworld": {
        "schema": DOMAINS_DIR / "blocksworld" / "domain.lmdl.json",
        "pddl": APB_DATA / "blocksworld" / "domain.pddl",
        "instances": APB_DATA / "blocksworld" / "adapted_instances",
    },
    "gripper": {
        "schema": DOMAINS_DIR / "gripper" / "domain.lmdl.json",
        "pddl": APB_DATA / "gripper" / "domain.pddl",
        "instances": APB_DATA / "gripper" / "adapted_instances",
    },
    "logistics": {
        "schema": DOMAINS_DIR / "logistics" / "domain.lmdl.json",
        "pddl": APB_DATA / "logistics" / "domain.pddl",
        "instances": APB_DATA / "logistics" / "adapted_instances",
    },
}


def apb_encoding_files(domain_name: str) -> list:
    """Locate our regenerated APB domain encodings (one per seed), so the
    apb_nl pipeline reproduces APB's preprocessing rather than reusing their
    shipped (potentially favorable) encoding.

    :param domain_name: The domain whose encodings to find.
    :returns: The encoding files, sorted by seed; exits with a hint to run
        the preprocessing script when none exist.
    """
    files = sorted((APB_ENCODINGS / domain_name).glob("domain_encoding_seed*.txt"))
    if not files:
        sys.exit(
            f"No regenerated APB encodings for {domain_name!r} under {APB_ENCODINGS}.\n"
            "Run: python experiments/run_apb_preprocessing.py first."
        )
    return files


# Any OpenAI-compatible /v1 endpoint works; OpenRouter is the default
# (APB's protocol uses openai/gpt-4o there). E.g. NVIDIA's free single-GPU
# model endpoints: --base-url https://integrate.api.nvidia.com/v1
# --api-key-env NVIDIA_API_KEY --model google/gemma-4-31b-it.
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"


def make_llm_call(
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_attempts: int = 5,
) -> Callable[[str], str]:
    """Build a stateless prompt -> completion function for one model.

    :param model: The endpoint's model ID to call.
    :param base_url: Any OpenAI-compatible /v1 endpoint.
    :param api_key_env: Name of the environment variable holding the
        endpoint's API key (the key itself never rides the command line).
    :param max_attempts: API attempts per prompt; transient errors (rate
        limits, timeouts) back off exponentially between attempts.
    :returns: A function taking one prompt and returning the completion text;
        exits when the openai package or the API key is missing.
    """
    try:
        import openai
    except ImportError:
        sys.exit("openai package not installed — run: pip install openai")

    api_key = os.environ.get(api_key_env)
    if not api_key:
        sys.exit(f"{api_key_env} not set (see --api-key-env)")

    client = openai.OpenAI(base_url=base_url, api_key=api_key)

    def llm_call(prompt: str) -> str:
        """Send one prompt and return the completion text.

        :param prompt: The full task prompt.
        :returns: The model's response text (empty string when absent).
        :raises openai.OpenAIError: If the API still fails after backoff.
        """
        delay = 2.0
        for attempt in range(max_attempts):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.choices[0].message.content or ""
            except openai.OpenAIError as e:
                if attempt == max_attempts - 1:
                    raise
                print(
                    f"  [llm] {type(e).__name__}; retrying in {delay:.0f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    return llm_call


def build_context(
    ctx_src: str,
    schema: DomainSchema,
    encoding_file: Path,
    pddl_path: Path,
) -> ContextResult:
    """Build the domain context for one pipeline's context source.

    :param ctx_src: The context source (``"lmdl"`` | ``"apb_nl"`` | ``"pddl_raw"``).
    :param schema: The domain schema, for the lmdl source.
    :param encoding_file: The APB encoding, for the apb_nl source.
    :param pddl_path: The PDDL domain file, for the pddl_raw source.
    :returns: The assembled context.
    :raises ValueError: If the context source is unknown.
    """
    if ctx_src == "lmdl":
        return lmdl_domain_context(schema)
    elif ctx_src == "apb_nl":
        return apb_nl_context(encoding_file)
    elif ctx_src == "pddl_raw":
        return pddl_raw_context(pddl_path)
    raise ValueError(f"unknown context_source: {ctx_src!r}")


def record(
    result: TrialResult,
    domain: str,
    problem_name: str,
    instance: str,
    pipeline: str,
    model: str,
    base_url: str,
    apb_encoding: Optional[str] = None,
) -> dict:
    """Flatten a trial result into one JSONL record.

    :param result: The trial's outcome.
    :param domain: The domain the trial ran on.
    :param problem_name: The problem's declared name.
    :param instance: The instance filename stem.
    :param pipeline: The pipeline that produced the trial.
    :param model: The model that ran the trial.
    :param base_url: The API endpoint that served the model.
    :param apb_encoding: Which regenerated encoding seed served this apb_nl
        trial, if any.
    :returns: The record ready for JSON serialization.
    """
    ctx_src, out_fmt = PIPELINES[pipeline]
    d = dataclasses.asdict(result)
    d.update(
        {
            "domain": domain,
            # APB instances reuse one problem name (e.g. every blocksworld instance
            # is "bw-rand-4"), so the filename stem is what identifies an instance.
            "problem": problem_name,
            "instance": instance,
            "pipeline": pipeline,
            "output_format": out_fmt,
            "context_source": ctx_src,
            "model": model,
            "base_url": base_url,
            # which regenerated encoding seed served this apb_nl trial
            "apb_encoding": apb_encoding,
        }
    )
    return d


def run(args: argparse.Namespace) -> None:
    """Run the planning experiment and append records to the output file.

    :param args: The parsed command-line arguments.
    """
    llm_call = make_llm_call(args.model, args.base_url, args.api_key_env)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for domain_name in args.domains:
        cfg = DOMAIN_CONFIG[domain_name]
        schema = load_domain_schema(cfg["schema"])
        instance_files = sorted(cfg["instances"].glob("*.pddl"))[: args.n_instances]
        encodings = (
            apb_encoding_files(domain_name) if "apb_nl" in args.pipelines else []
        )
        apb_trial_counter = 0  # rotates apb_nl trials over the encoding seeds

        for inst_path in instance_files:
            problem = load_problem(inst_path)
            print(f"\n=== {domain_name} / {problem.name} ({inst_path.stem}) ===")

            for pipeline in args.pipelines:
                ctx_src, out_fmt = PIPELINES[pipeline]

                for trial in range(args.n_trials):
                    encoding_file = None
                    if ctx_src == "apb_nl":
                        encoding_file = encodings[apb_trial_counter % len(encodings)]
                        apb_trial_counter += 1
                    ctx = build_context(ctx_src, schema, encoding_file, cfg["pddl"])

                    if out_fmt == "lmdl":
                        result = evaluate_lmdl_plan(
                            schema=schema,
                            problem=problem,
                            context=ctx,
                            llm_call=llm_call,
                            max_retries=args.max_retries,
                        )
                    else:
                        result = evaluate_pddl_plan(
                            pddl_problem_path=inst_path,
                            schema=schema,
                            problem=problem,
                            context=ctx,
                            llm_call=llm_call,
                            max_retries=args.max_retries,
                        )

                    rec = record(
                        result,
                        domain_name,
                        problem.name,
                        inst_path.stem,
                        pipeline,
                        args.model,
                        args.base_url,
                        apb_encoding=encoding_file.stem if encoding_file else None,
                    )
                    with open(out_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")

                    sv = "✓" if result.structural_valid else "✗"
                    tv = "✓" if result.type_valid else "✗"
                    pv = "✓" if result.plan_valid else "✗"
                    print(
                        f"  pipeline={pipeline:<8} "
                        f"trial={trial + 1}/{args.n_trials}  "
                        f"struct={sv} type={tv} plan={pv}  "
                        f"retries={result.n_retries}  "
                        f"ctx_tok={result.context_tokens}  out_tok={result.output_tokens}"
                    )


def main() -> None:
    """Parse command-line arguments and run the experiment."""
    parser = argparse.ArgumentParser(description="LMDL vs PDDL LLM planning experiment")
    parser.add_argument(
        "--model",
        default="openai/gpt-4o",
        help="Model ID at the endpoint (default: openai/gpt-4o)",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Any OpenAI-compatible /v1 endpoint (default: OpenRouter)",
    )
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="Env var holding the endpoint's API key "
        f"(default: {DEFAULT_API_KEY_ENV})",
    )
    parser.add_argument(
        "--domains", nargs="+", default=list(DOMAIN_CONFIG), choices=list(DOMAIN_CONFIG)
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=list(PIPELINES),
        choices=list(PIPELINES),
        help="End-to-end pipelines to compare (default: all three)",
    )
    parser.add_argument(
        "--n-instances",
        type=int,
        default=5,
        help="Problem instances per domain (default: 5)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=3,
        help="Trials per (instance, format, context) cell (default: 3)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Feedback-loop retries on invalid output (default: 3)",
    )
    parser.add_argument("--output", default="results/experiment.jsonl")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
