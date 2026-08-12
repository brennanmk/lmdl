"""
Experiment runner: LLM domain-model repair, LMDL vs PDDL.

Breaks each domain with ``k`` semantic defects (a missing precondition, a
swapped argument, a moved effect -- always type-valid in both formats), shows
the model the broken domain plus the problems that expose the bug(s), and asks
for a fix. The repair is scored against the reference two ways: a precision /
recall / spurious-edit breakdown at the atom level (the collateral-damage
signal), and behavioral equivalence over a held-out problem suite. The two
arms carry identical defects, so the only variable is the representation the
model reasons and edits in.

Usage:
  # ad hoc
  python experiments/run_repair.py \\
    --model openai/gpt-4o --domains blocksworld --n-defects 1 2 \\
    --output results/repair.jsonl

  # from a generated config (see experiments/repair_config.py)
  python experiments/run_repair.py --config configs/repair/repair_gpt_4o.json

Any OpenAI-compatible /v1 endpoint works via --base-url / --api-key-env
(default: OpenRouter with OPENROUTER_API_KEY). Requires: pip install openai
"""

from __future__ import annotations

import argparse
import dataclasses
import random
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lmdl.pddl import load_problem
from lmdl.schema import load_domain_schema
from experiments.harness.generators import generate
from experiments.harness.repair import inject, pad_domain
from experiments.harness.repair_eval import (
    evaluate_lmdl_repair,
    evaluate_pddl_repair,
)
from experiments.repair_config import RepairConfig
from experiments.harness.runner import (
    DOMAIN_CONFIG,
    add_endpoint_args,
    append_jsonl,
    make_llm_call,
)

ARMS = {
    "lmdl": evaluate_lmdl_repair,
    "pddl": evaluate_pddl_repair,
}


def _problems(cfg: RepairConfig, domain: str):
    """The witnessing / held-out problems for a domain.

    With ``problem_difficulty`` set, draws a diverse set from the generated
    bank (wider than the narrow APB adapted instances -> better witnessing and
    a stronger behavioral-equivalence suite); otherwise loads the APB set.

    :param cfg: The experiment configuration.
    :param domain: The domain to load problems for.
    :returns: The problem instances.
    """
    if cfg.problem_difficulty:
        return [
            generate(domain, cfg.problem_difficulty, random.Random(cfg.seed + i))
            for i in range(cfg.n_problems)
        ]
    files = sorted(DOMAIN_CONFIG[domain]["instances"].glob("*.pddl"))[: cfg.n_problems]
    return [load_problem(p) for p in files]


def run(cfg: RepairConfig) -> None:
    """Run the repair sweep described by a config and append JSONL records.

    :param cfg: The experiment configuration.
    """
    llm_call = make_llm_call(cfg.model, cfg.base_url, cfg.api_key_env)
    out_path = Path(cfg.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for domain in cfg.domains:
        core = load_domain_schema(DOMAIN_CONFIG[domain]["schema"])
        problems = _problems(cfg, domain)
        if not problems:
            print(f"  [skip] no problems for {domain}", file=sys.stderr)
            continue

        for k in cfg.n_defects:
            for n_distract in cfg.distractors:
                print(f"\n=== {domain} / {k} defect(s) / {n_distract} distractors ===")
                for i in range(cfg.n_instances):
                    # Distinct, reproducible seed per (domain, k, distractors, i).
                    rng = random.Random(
                        hash((cfg.seed, domain, k, n_distract, i)) & 0xFFFFFFFF
                    )
                    # Pad the core with inert distractors, then inject into the
                    # core only (the padding is pure "preserve me" size load).
                    padded, distractors = pad_domain(core, n_distract, rng)
                    try:
                        instance = inject(
                            padded,
                            problems,
                            n_defects=k,
                            operators=cfg.operators,
                            rng=rng,
                            budget=cfg.max_inject_attempts,
                            exclude_actions=distractors,
                        )
                    except RuntimeError as e:
                        print(f"  [inject-fail] instance {i}: {e}", file=sys.stderr)
                        continue

                    for arm in cfg.arms:
                        for gran in cfg.granularity:
                            trial = ARMS[arm](
                                instance,
                                llm_call,
                                rng,
                                give_locus=cfg.give_locus,
                                granularity=gran,
                            )
                            rec = dataclasses.asdict(trial)
                            rec.update(
                                {
                                    "domain": domain,
                                    "n_defects_injected": k,
                                    "n_distractors": n_distract,
                                    "domain_actions": len(padded.actions),
                                    "instance": i,
                                    "operators": [d.op for d in instance.defects],
                                    "broken_actions": instance.broken_actions(),
                                    "n_evidence": len(instance.evidence),
                                    "n_heldout": len(instance.heldout),
                                    "problem_difficulty": cfg.problem_difficulty,
                                    "model": cfg.model,
                                    "give_locus": cfg.give_locus,
                                }
                            )
                            append_jsonl(out_path, rec)

                            sv = "✓" if trial.structural_valid else "✗"
                            eq = "✓" if trial.behaviorally_equiv else "✗"
                            print(
                                f"  {arm:<4} {gran:<8} inst={i:<2} struct={sv} "
                                f"recall={trial.recall:.2f} spurious={trial.spurious_edits} "
                                f"equiv={eq} in_tok={trial.input_tokens}"
                            )


def _config_from_args(args: argparse.Namespace) -> RepairConfig:
    """Build a config from ad-hoc command-line arguments.

    :param args: The parsed arguments.
    :returns: The assembled config.
    """
    return RepairConfig(
        name="repair",
        model=args.model,
        domains=args.domains,
        arms=args.arms,
        n_defects=args.n_defects,
        distractors=args.distractors,
        granularity=args.granularity,
        n_instances=args.n_instances,
        n_problems=args.n_problems,
        problem_difficulty=args.problem_difficulty,
        give_locus=args.give_locus,
        seed=args.seed,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        output=args.output,
    )


def main() -> None:
    """Parse arguments (or load a config) and run the repair experiment."""
    parser = argparse.ArgumentParser(
        description="LLM domain-model repair: LMDL vs PDDL"
    )
    parser.add_argument(
        "--config", help="Path to a RepairConfig JSON (overrides other flags)"
    )
    add_endpoint_args(parser)
    parser.add_argument(
        "--domains", nargs="+", default=list(DOMAIN_CONFIG), choices=list(DOMAIN_CONFIG)
    )
    parser.add_argument(
        "--arms", nargs="+", default=["lmdl", "pddl"], choices=list(ARMS)
    )
    parser.add_argument("--n-defects", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--distractors",
        nargs="+",
        type=int,
        default=[0],
        help="Domain-size ladder: inert distractor actions to pad on (default: 0)",
    )
    parser.add_argument(
        "--granularity",
        nargs="+",
        default=["full"],
        choices=["full", "targeted"],
        help="Edit granularity arm(s) (default: full)",
    )
    parser.add_argument(
        "--problem-difficulty",
        choices=["easy", "medium", "hard"],
        help="Draw witnessing/held-out problems from the generated bank of this "
        "difficulty instead of the APB adapted set",
    )
    parser.add_argument("--n-instances", type=int, default=10)
    parser.add_argument("--n-problems", type=int, default=8)
    parser.add_argument("--give-locus", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/repair.jsonl")
    args = parser.parse_args()

    cfg = (
        RepairConfig.from_path(Path(args.config))
        if args.config
        else _config_from_args(args)
    )
    run(cfg)


if __name__ == "__main__":
    main()
