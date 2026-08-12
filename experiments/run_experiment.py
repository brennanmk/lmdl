"""
Experiment runner: LMDL vs PDDL LLM planning comparison.

Compares three end-to-end pipelines, each a (context, output format) pair
kept internally consistent:

  lmdl     -- LMDL all the way: NL context derived from the schema (no LLM
              preprocessing), plan as a JSON action sequence
  pddl     -- PDDL all the way: raw domain.pddl as context, plan as a PDDL
              action sequence
  apb_nl   -- APB's "basic" pipeline, run faithfully: an LLM-generated NL
              domain encoding (produced *in process* via the same llm_call, so
              no model gets a preprocessing crutch), then two LLM steps -- the
              model writes an NL plan, then translates it to a PDDL action
              sequence. Several NL encodings (``--apb-seeds``) are generated
              per domain to capture NL-generation variance, and n-trials solves
              run against each.

For each (domain, problem instance, pipeline), prompts the LLM to generate a
plan and records structural validity, type validity, plan validity (forward
simulation), and token counts. All three pipelines are self-contained: apb_nl
generates its NL encoding in process, so none needs a separate preprocessing
step.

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
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lmdl.pddl import load_problem
from lmdl.schema import DomainSchema, load_domain_schema
from experiments.harness.context import (
    ContextResult,
    lmdl_domain_context,
    pddl_raw_context,
)
from experiments.harness.apb import evaluate_apb_basic_plan, generate_nl_domain
from experiments.harness.evaluate import evaluate_lmdl_plan, evaluate_pddl_plan
from experiments.harness.metrics import TrialResult
from experiments.harness.runner import (
    DOMAIN_CONFIG,
    add_endpoint_args,
    append_jsonl,
    make_llm_call,
    select_instance_files,
)

# pipeline name -> (context_source, output_format)
PIPELINES = {
    "lmdl": ("lmdl", "lmdl"),
    "pddl": ("pddl_raw", "pddl"),
    "apb_nl": ("apb_nl", "pddl"),
}


def build_context(
    ctx_src: str,
    schema: DomainSchema,
    pddl_path: Path,
) -> ContextResult:
    """Build the domain context for the lmdl or pddl pipeline.

    The apb_nl pipeline is handled separately (its NL encoding is generated in
    process; see the run loop), so only these two sources flow through here.

    :param ctx_src: The context source (``"lmdl"`` | ``"pddl_raw"``).
    :param schema: The domain schema, for the lmdl source.
    :param pddl_path: The PDDL domain file, for the pddl_raw source.
    :returns: The assembled context.
    :raises ValueError: If the context source is unknown.
    """
    if ctx_src == "lmdl":
        return lmdl_domain_context(schema)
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


def _print_result(pipeline: str, result: TrialResult, tag: str) -> None:
    """Print one trial's progress line.

    :param pipeline: The pipeline that produced the result.
    :param result: The trial outcome.
    :param tag: A short per-run label (trial or seed/solve).
    """
    sv = "✓" if result.structural_valid else "✗"
    tv = "✓" if result.type_valid else "✗"
    pv = "✓" if result.plan_valid else "✗"
    print(
        f"  pipeline={pipeline:<8} {tag:<18} "
        f"struct={sv} type={tv} plan={pv}  retries={result.n_retries}  "
        f"ctx_tok={result.context_tokens}  out_tok={result.output_tokens}"
    )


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
        # APB adapted instances by default; with --difficulty, a generated bank
        # (the APB set is too narrow to reach the failure threshold).
        instance_files = select_instance_files(
            domain_name,
            args.difficulty,
            args.n_instances,
            generated_root=Path(args.generated_root),
        )
        if not instance_files:
            print(
                f"  [skip] no instances for {domain_name} (difficulty={args.difficulty})",
                file=sys.stderr,
            )
            continue
        # APB basic generates its NL encoding *in process* through the same
        # llm_call, once per seed and reused across instances -- so no model
        # gets a preprocessing crutch the lmdl/pddl arms lack, and multiple
        # seeds capture NL-generation variance (APB's multi-seed protocol).
        apb_nl_domains = []
        if "apb_nl" in args.pipelines:
            print(
                f"  generating {args.apb_seeds} APB NL encoding(s) for {domain_name}..."
            )
            apb_nl_domains = [
                generate_nl_domain(schema, llm_call) for _ in range(args.apb_seeds)
            ]

        for inst_path in instance_files:
            problem = load_problem(inst_path)
            print(f"\n=== {domain_name} / {problem.name} ({inst_path.stem}) ===")

            for pipeline in args.pipelines:
                ctx_src, out_fmt = PIPELINES[pipeline]

                if pipeline == "apb_nl":
                    # Faithful APB basic: NL plan -> PDDL translation, run
                    # n_trials solves against each seed's in-process encoding.
                    for seed_idx, nl_domain in enumerate(apb_nl_domains):
                        for solve in range(args.n_trials):
                            result = evaluate_apb_basic_plan(
                                schema=schema,
                                problem=problem,
                                nl_domain=nl_domain,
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
                                apb_encoding=f"seed{seed_idx}",
                            )
                            rec.update({"apb_seed": seed_idx, "solve": solve})
                            append_jsonl(out_path, rec)
                            _print_result(
                                pipeline, result, f"seed={seed_idx} solve={solve + 1}"
                            )
                    continue

                for trial in range(args.n_trials):
                    ctx = build_context(ctx_src, schema, cfg["pddl"])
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
                    )
                    append_jsonl(out_path, rec)
                    _print_result(
                        pipeline, result, f"trial={trial + 1}/{args.n_trials}"
                    )


def main() -> None:
    """Parse command-line arguments and run the experiment."""
    parser = argparse.ArgumentParser(description="LMDL vs PDDL LLM planning experiment")
    add_endpoint_args(parser)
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
        help="Trials per instance; for apb_nl, solves per NL-encoding seed (default: 3)",
    )
    parser.add_argument(
        "--apb-seeds",
        type=int,
        default=3,
        help="APB NL encodings generated in-process per domain (default: 3)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Feedback-loop retries on invalid output (default: 3)",
    )
    parser.add_argument(
        "--difficulty",
        help="Draw instances from the generated bank with this label (e.g. "
        "easy/medium/hard, or a deep long-horizon label like deep120) instead "
        "of the APB adapted instances (see experiments/generate_instances.py)",
    )
    parser.add_argument(
        "--generated-root",
        default="experiments/generated",
        help="Root of the generated instance banks (with --difficulty)",
    )
    parser.add_argument("--output", default="results/experiment.jsonl")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
