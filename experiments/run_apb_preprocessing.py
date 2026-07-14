"""
Run APB's NL preprocessing pipeline and measure its real token cost.

Drives AutoPlanBench's own PDDLDescriber (the stage that turns domain.pddl
into domain_encoding.txt via LLM calls) against OpenRouter, recording actual
prompt/completion token usage from the API responses. This is the one-time
preprocessing the apb_nl pipeline requires and the lmdl/pddl pipelines don't.

Runs once per seed (default: seeds 1-5, matching APB's own 5-seed protocol),
so we report the cost distribution and the planning experiment can rotate
over the regenerated encodings instead of cherry-picking one.

Outputs per (domain, seed), under results/apb_preprocessing/<domain>/:
  domain_description_seed<N>.json   the generated mappings (APB's format)
  domain_encoding_seed<N>.txt       the NL domain encoding (APB's format)
  output_log_<N>.txt                APB's raw generation log
plus results/apb_preprocessing/token_usage.json with the measured cost.

Scope note: this measures the domain-encoding stage only. APB's full setup
also generates plan-translation few-shot examples with an LLM; our experiment
doesn't consume those, so the numbers here are a lower bound on APB's total
preprocessing cost.

Usage:
  OPENROUTER_API_KEY=... python experiments/run_apb_preprocessing.py \\
    --model openai/gpt-4o --domains blocksworld gripper logistics
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import types
from pathlib import Path

ROOT = Path(__file__).parent.parent
APB_ROOT = ROOT / "experiments" / "autoplanbench"
OUT_ROOT = ROOT / "results" / "apb_preprocessing"

sys.path.insert(0, str(ROOT))

from experiments.harness.context import count_tokens


def setup_apb_imports() -> None:
    """Make APB's package importable: its modules expect the repo root on
    sys.path, a user-supplied ``set_env`` module (normally holding API keys),
    and OPENAI_* env vars. We point the OpenAI client at OpenRouter."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY not set")
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

    shim = types.ModuleType("set_env")
    shim.set_env_vars = lambda *a, **kw: None
    sys.modules["set_env"] = shim
    sys.path.insert(0, str(APB_ROOT))


def install_usage_recorder() -> list:
    """Wrap the OpenAI chat-completions endpoint to log real token usage.

    :returns: The live usage log; every subsequent API call appends its
        prompt/completion token counts to it.
    """
    from openai.resources.chat import completions as chat_completions

    usage_log: list = []
    original = chat_completions.Completions.create

    def recording_create(self, *args, **kwargs) -> object:
        """Forward to the real endpoint, recording the response's usage."""
        response = original(self, *args, **kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            usage_log.append(
                {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                }
            )
        return response

    chat_completions.Completions.create = recording_create
    return usage_log


def render_domain_encoding(description_file: Path, output_file: Path) -> None:
    """Assemble domain_encoding.txt from the description JSON.

    Replicates APB's utils.run_save_descriptions.create_domain_nl_description
    (a deterministic Jinja render, no LLM) without importing it, because its
    module pulls in the whole llm_planning game-environment chain.

    :param description_file: The domain-description JSON APB generated.
    :param output_file: Where to write the rendered NL encoding.
    """
    from jinja2 import Template

    template = Template(
        (APB_ROOT / "utils" / "template_domain_description.txt").read_text()
    )
    domain_nl = json.loads(description_file.read_text())

    preconditions, effects, actions = [], [], []
    for action in domain_nl["actions"].values():
        preconditions.extend(action["preconditions"])
        effects.extend(action["effects"])
        actions.append(action["description"])

    output_file.write_text(
        template.render(
            actions="\n".join(actions),
            preconditions=preconditions,
            effects=effects,
            type_hierarchy=domain_nl["type_hierarchy"],
        )
    )


def preprocess_domain(domain: str, model: str, seed: int, usage_log: list) -> dict:
    """Run APB's domain-encoding preprocessing for one (domain, seed).

    :param domain: The domain to preprocess.
    :param model: The OpenRouter model ID driving the describer.
    :param seed: APB's generation seed.
    :param usage_log: The live usage log from ``install_usage_recorder``.
    :returns: The run's token cost summary, with an ``error`` message when
        APB's describer failed.
    """
    from pddl_processing.PDDL_describer import PDDLDescriber

    out_dir = OUT_ROOT / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy domain.pddl so APB's output_log lands in our results dir, not the
    # submodule's data directory.
    domain_file = out_dir / "domain.pddl"
    shutil.copy(APB_ROOT / "data" / domain / "domain.pddl", domain_file)

    description_file = out_dir / f"domain_description_seed{seed}.json"
    mark = len(usage_log)
    error = None
    try:
        describer = PDDLDescriber(domain_file=str(domain_file))
        describer.create_domain_descriptions_from_scratch(
            prompt_file=str(
                APB_ROOT
                / "pddl_processing"
                / "examples"
                / "examples_mappings_extended.json"
            ),
            output_file=str(description_file),
            description_version="medium",
            pddl2text_llm=model,
            pddl2text_version="extended",
            pddl2text_model_type="openai_chat",
            examples_chat=True,
            seed=seed,
        )
    except Exception as exc:  # e.g. formal_mapping_check: bad LLM templates
        error = f"{type(exc).__name__}: {exc}"

    calls = usage_log[mark:]
    result = {
        "domain": domain,
        "model": model,
        "seed": seed,
        "n_llm_calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "error": error,
    }

    if error is None and description_file.exists():
        encoding_file = out_dir / f"domain_encoding_seed{seed}.txt"
        render_domain_encoding(description_file, encoding_file)
        result["encoding_tokens"] = count_tokens(encoding_file.read_text())
    return result


def _mean_std(values: list) -> str:
    """Format a list of numbers as ``mean ±std``.

    :param values: The numbers to summarize.
    :returns: The formatted summary, or ``"—"`` when empty.
    """
    n = len(values)
    if n == 0:
        return "—"
    mean = sum(values) / n
    std = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
    return f"{mean:.0f} ±{std:.0f}"


def main() -> None:
    """Parse command-line arguments, run the preprocessing, and report costs."""
    parser = argparse.ArgumentParser(
        description="Run APB's NL preprocessing and measure token cost"
    )
    parser.add_argument("--model", default="openai/gpt-4o")
    parser.add_argument(
        "--domains", nargs="+", default=["blocksworld", "gripper", "logistics"]
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Seeds to regenerate (default: 1-5, APB's protocol)",
    )
    args = parser.parse_args()

    setup_apb_imports()
    usage_log = install_usage_recorder()
    # APB writes some diagnostics to paths relative to its repo root.
    os.chdir(APB_ROOT)

    results = []
    for domain in args.domains:
        for seed in args.seeds:
            print(f"---- preprocessing {domain} (seed {seed}) ----")
            results.append(preprocess_domain(domain, args.model, seed, usage_log))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "token_usage.json").write_text(json.dumps(results, indent=2))

    header = (
        f"{'domain':<14}{'seeds ok':>9}{'llm calls':>10}{'prompt tok':>14}"
        f"{'compl tok':>12}{'total tok':>14}{'enc tok':>12}"
    )
    print("\nAPB preprocessing cost per domain (mean ± std over seeds):")
    print(header)
    print("-" * len(header))
    for domain in args.domains:
        rs = [r for r in results if r["domain"] == domain]
        ok = [r for r in rs if r["error"] is None]
        totals = [r["prompt_tokens"] + r["completion_tokens"] for r in rs]
        print(
            f"{domain:<14}{len(ok):>7}/{len(rs)}"
            f"{_mean_std([r['n_llm_calls'] for r in rs]):>10}"
            f"{_mean_std([r['prompt_tokens'] for r in rs]):>14}"
            f"{_mean_std([r['completion_tokens'] for r in rs]):>12}"
            f"{_mean_std(totals):>14}"
            f"{_mean_std([r['encoding_tokens'] for r in ok if 'encoding_tokens' in r]):>12}"
        )
        for r in rs:
            if r["error"]:
                print(f"    seed {r['seed']} failed: {r['error'][:90]}")
    print("\nlmdl and raw-pddl pipelines: 0 preprocessing tokens.")


if __name__ == "__main__":
    main()
