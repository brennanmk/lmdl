"""
Experiment runner: LMDL vs PDDL domain-fragment generation comparison.

Where run_experiment.py measures plan generation, this measures whether an
LLM can author the domain itself, per pipeline:

  lmdl     -- context: schema-derived NL with the target action removed;
              output: the action as LMDL JSON (predicates: JSON declarations)
  pddl     -- context: raw domain.pddl with the target action block removed;
              output: a PDDL (:action ...) block (predicates: (:predicates ...))
  apb_nl   -- context: APB's LLM-generated NL encoding with the target
              action's lines removed; output: a PDDL (:action ...) block
              (action task only -- APB encodings have no predicate section
              that can be cleanly held out)

  lmdl_structured -- the lmdl pipeline with provider-side constrained
              decoding (structured output): same prompts, but the response
              format is enforced from LMDL's pydantic models at generation
              time. Off by default; needs an endpoint that supports JSON
              schema response formats (e.g. gpt-4o).

Two tasks:
  action      -- each action of each domain is held out in turn and must be
                 reconstructed from its name + NL description
  predicates  -- the full predicate declarations must be produced from the
                 sorts + per-predicate NL descriptions

Records structural validity, type validity, semantic validity (equivalence
to the reference definition in the pipeline's own format), and token counts.

Usage:
  python experiments/run_generation.py \\
    --model openai/gpt-4o \\
    --domains blocksworld gripper \\
    --output results/generation.jsonl

  # single-GPU open models on NVIDIA's free endpoints:
  python experiments/run_generation.py \\
    --base-url https://integrate.api.nvidia.com/v1 \\
    --api-key-env NVIDIA_API_KEY \\
    --model google/gemma-4-31b-it \\
    --output results/generation_gemma.jsonl

Any OpenAI-compatible /v1 endpoint works via --base-url / --api-key-env
(default: OpenRouter with OPENROUTER_API_KEY). Requires: pip install openai
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lmdl.schema import DomainSchema, load_domain_schema
from experiments.harness.context import (
    lmdl_domain_context,
    pddl_raw_context,
)
from experiments.harness.apb import generate_nl_domain, nl_domain_context
from experiments.harness.generate import (
    StructuredLLMCall,
    evaluate_lmdl_action,
    evaluate_lmdl_structured_action,
    evaluate_lmdl_structured_predicates,
    evaluate_pddl_action,
    evaluate_lmdl_predicates,
    evaluate_pddl_predicates,
)
from experiments.harness.metrics import GenerationResult
from experiments.harness.runner import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DOMAIN_CONFIG,
    add_endpoint_args,
    append_jsonl,
    make_llm_call,
)

# pipeline name -> (context_source, output_format); apb_nl outputs PDDL,
# mirroring the plan experiment.
PIPELINES = {
    "lmdl": ("lmdl", "lmdl"),
    "pddl": ("pddl_raw", "pddl"),
    "apb_nl": ("apb_nl", "pddl"),
    "lmdl_structured": ("lmdl", "lmdl_structured"),
}

# lmdl_structured is opt-in: it needs an endpoint that supports JSON-schema
# response formats, which not all free endpoints do.
DEFAULT_PIPELINES = ["lmdl", "pddl", "apb_nl"]

TASKS = ["action", "predicates"]


def make_structured_llm_call(
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_attempts: int = 5,
) -> StructuredLLMCall:
    """Build a constrained-decoding call for the lmdl_structured pipeline.

    Uses the endpoint's JSON-schema response format (``completions.parse``
    with a pydantic model), so the returned text is schema-valid by
    construction. Returns the raw JSON text rather than the parsed object so
    the evaluators still record and re-validate what actually came back.

    :param model: The endpoint's model ID to call.
    :param base_url: Any OpenAI-compatible /v1 endpoint that supports
        JSON-schema response formats.
    :param api_key_env: Name of the environment variable holding the
        endpoint's API key.
    :param max_attempts: API attempts per prompt; transient errors back off
        exponentially, but unsupported-feature errors fail immediately.
    :returns: A function taking a prompt and a pydantic response format and
        returning the raw JSON text; exits when the openai package or the
        API key is missing.
    """
    try:
        import openai
    except ImportError:
        sys.exit("openai package not installed — run: pip install openai")

    api_key = os.environ.get(api_key_env)
    if not api_key:
        sys.exit(f"{api_key_env} not set (see --api-key-env)")

    client = openai.OpenAI(base_url=base_url, api_key=api_key)

    def structured_call(prompt: str, response_format: type) -> str:
        """Send one prompt under a schema constraint and return the JSON text.

        :param prompt: The full task prompt.
        :param response_format: The pydantic model to constrain decoding to.
        :returns: The raw JSON text of the response.
        :raises openai.BadRequestError: Immediately when the endpoint rejects
            the response format (no point retrying an unsupported feature).
        :raises openai.OpenAIError: If the API still fails after backoff.
        """
        delay = 2.0
        for attempt in range(max_attempts):
            try:
                response = client.chat.completions.parse(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=response_format,
                )
                return response.choices[0].message.content or ""
            except openai.BadRequestError:
                raise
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

    return structured_call


def record(
    result: GenerationResult,
    task: str,
    target: str,
    domain: str,
    pipeline: str,
    model: str,
    base_url: str,
    apb_encoding: Optional[str] = None,
) -> dict:
    """Flatten a generation result into one JSONL record.

    :param result: The trial's outcome.
    :param task: The generation task (``"action"`` | ``"predicates"``).
    :param target: The held-out action name, or ``"predicates"``.
    :param domain: The domain the trial ran on.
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
            "task": task,
            "target": target,  # held-out action name, or "predicates"
            "domain": domain,
            "pipeline": pipeline,
            "output_format": out_fmt,
            "context_source": ctx_src,
            "model": model,
            "base_url": base_url,
            "apb_encoding": apb_encoding,
        }
    )
    return d


def _print_trial(pipeline: str, trial: int, n_trials: int, r: GenerationResult) -> None:
    """Print one trial's progress line.

    :param pipeline: The pipeline that produced the trial.
    :param trial: The zero-based trial index.
    :param n_trials: The total trials per cell.
    :param r: The trial's outcome.
    """
    sv = "✓" if r.structural_valid else "✗"
    tv = "✓" if r.type_valid else "✗"
    mv = "✓" if r.semantic_valid else "✗"
    print(
        f"  pipeline={pipeline:<8} trial={trial + 1}/{n_trials}  "
        f"struct={sv} type={tv} sem={mv}  retries={r.n_retries}  "
        f"ctx_tok={r.context_tokens}  out_tok={r.output_tokens}"
    )


def run_action_task(
    args: argparse.Namespace,
    domain_name: str,
    cfg: dict,
    schema: DomainSchema,
    apb_nl_domains: list,
    llm_call: Callable[[str], str],
    structured_call: Optional[StructuredLLMCall],
    emit: Callable[[dict], None],
) -> None:
    """Run the held-out action generation task for one domain.

    :param args: The parsed command-line arguments.
    :param domain_name: The domain to run.
    :param cfg: The domain's file paths from ``DOMAIN_CONFIG``.
    :param schema: The loaded domain schema.
    :param apb_nl_domains: In-process APB NL encodings (one per seed), for the
        apb_nl pipeline; the target action is held out at render time.
    :param llm_call: One prompt in, one completion out; stateless.
    :param structured_call: The constrained-decoding call, when the
        lmdl_structured pipeline is requested.
    :param emit: Sink for finished records.
    """
    apb_trial_counter = 0  # rotates apb_nl trials over the encoding seeds
    for action_name in schema.actions:
        print(f"\n=== {domain_name} / action: {action_name} ===")
        for pipeline in args.pipelines:
            for trial in range(args.n_trials):
                apb_seed = None
                if pipeline == "lmdl":
                    ctx = lmdl_domain_context(schema, exclude_action=action_name)
                    result = evaluate_lmdl_action(
                        schema,
                        action_name,
                        ctx,
                        llm_call,
                        max_retries=args.max_retries,
                    )
                elif pipeline == "lmdl_structured":
                    ctx = lmdl_domain_context(schema, exclude_action=action_name)
                    result = evaluate_lmdl_structured_action(
                        schema,
                        action_name,
                        ctx,
                        structured_call,
                        max_retries=args.max_retries,
                    )
                else:
                    if pipeline == "apb_nl":
                        apb_seed = apb_trial_counter % len(apb_nl_domains)
                        apb_trial_counter += 1
                        ctx = nl_domain_context(
                            apb_nl_domains[apb_seed], schema, exclude_action=action_name
                        )
                    else:
                        ctx = pddl_raw_context(cfg["pddl"], exclude_action=action_name)
                    result = evaluate_pddl_action(
                        schema,
                        action_name,
                        ctx,
                        cfg["pddl"],
                        llm_call,
                        max_retries=args.max_retries,
                    )
                emit(
                    record(
                        result,
                        "action",
                        action_name,
                        domain_name,
                        pipeline,
                        args.model,
                        args.base_url,
                        apb_encoding=(
                            f"seed{apb_seed}" if apb_seed is not None else None
                        ),
                    )
                )
                _print_trial(pipeline, trial, args.n_trials, result)


def run_predicates_task(
    args: argparse.Namespace,
    domain_name: str,
    cfg: dict,
    schema: DomainSchema,
    llm_call: Callable[[str], str],
    structured_call: Optional[StructuredLLMCall],
    emit: Callable[[dict], None],
) -> None:
    """Run the predicate generation task for one domain.

    :param args: The parsed command-line arguments.
    :param domain_name: The domain to run.
    :param cfg: The domain's file paths from ``DOMAIN_CONFIG``.
    :param schema: The loaded domain schema.
    :param llm_call: One prompt in, one completion out; stateless.
    :param structured_call: The constrained-decoding call, when the
        lmdl_structured pipeline is requested.
    :param emit: Sink for finished records.
    """
    print(f"\n=== {domain_name} / predicates ===")
    for pipeline in args.pipelines:
        if pipeline == "apb_nl":
            continue  # no clean predicate hold-out in APB encodings
        for trial in range(args.n_trials):
            if pipeline == "lmdl":
                result = evaluate_lmdl_predicates(
                    schema, llm_call, max_retries=args.max_retries
                )
            elif pipeline == "lmdl_structured":
                result = evaluate_lmdl_structured_predicates(
                    schema, structured_call, max_retries=args.max_retries
                )
            else:
                result = evaluate_pddl_predicates(
                    schema, cfg["pddl"], llm_call, max_retries=args.max_retries
                )
            emit(
                record(
                    result,
                    "predicates",
                    "predicates",
                    domain_name,
                    pipeline,
                    args.model,
                    args.base_url,
                )
            )
            _print_trial(pipeline, trial, args.n_trials, result)


def run(args: argparse.Namespace) -> None:
    """Run the generation experiment and append records to the output file.

    :param args: The parsed command-line arguments.
    """
    llm_call = make_llm_call(args.model, args.base_url, args.api_key_env)
    structured_call = (
        make_structured_llm_call(args.model, args.base_url, args.api_key_env)
        if "lmdl_structured" in args.pipelines
        else None
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(rec: dict) -> None:
        """Append one record to the output file.

        :param rec: The record to serialize.
        """
        append_jsonl(out_path, rec)

    for domain_name in args.domains:
        cfg = DOMAIN_CONFIG[domain_name]
        schema = load_domain_schema(cfg["schema"])
        # APB NL encodings generated in process via the same llm_call (one per
        # seed), so the apb_nl arm has no cross-model preprocessing crutch --
        # matching the plan experiment.
        needs_apb = "apb_nl" in args.pipelines and "action" in args.tasks
        apb_nl_domains = (
            [generate_nl_domain(schema, llm_call) for _ in range(args.apb_seeds)]
            if needs_apb
            else []
        )

        if "action" in args.tasks:
            run_action_task(
                args,
                domain_name,
                cfg,
                schema,
                apb_nl_domains,
                llm_call,
                structured_call,
                emit,
            )
        if "predicates" in args.tasks:
            run_predicates_task(
                args, domain_name, cfg, schema, llm_call, structured_call, emit
            )


def main() -> None:
    """Parse command-line arguments and run the experiment."""
    parser = argparse.ArgumentParser(
        description="LMDL vs PDDL domain-fragment generation experiment"
    )
    add_endpoint_args(parser)
    parser.add_argument(
        "--domains", nargs="+", default=list(DOMAIN_CONFIG), choices=list(DOMAIN_CONFIG)
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=DEFAULT_PIPELINES,
        choices=list(PIPELINES),
        help="Pipelines to run (default: the free-text three; add "
        "lmdl_structured on endpoints with JSON-schema support)",
    )
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument(
        "--n-trials",
        type=int,
        default=3,
        help="Trials per (target, pipeline) cell (default: 3)",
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
    parser.add_argument("--output", default="results/generation.jsonl")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
