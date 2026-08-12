"""
Config generation for the domain-repair study.

The repair experiment is a grid over four axes -- model capability, domain,
defect count, and representation arm -- and the interesting findings live in
the *interactions* (does the LMDL advantage widen with defect count; does a
frontier model erase it). This module makes that grid explicit and
reproducible: a :class:`RepairConfig` captures one runnable sweep, and
:func:`expand_models` fans a base config out into one config per model so a
capability sweep is a directory of configs you can run (and re-run) piecemeal.

  # write one config per model into configs/
  python -m experiments.repair_config \\
    --models openai/gpt-4o meta-llama/llama-3.1-8b-instruct \\
    --domains blocksworld gripper logistics \\
    --n-defects 1 2 3 \\
    --out-dir configs/repair

Each emitted JSON is consumed by experiments/run_repair.py --config.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from experiments.harness.repair import OPERATORS
from experiments.harness.runner import DEFAULT_API_KEY_ENV, DEFAULT_BASE_URL


@dataclass
class RepairConfig:
    """One runnable repair sweep over domains x defect-counts x arms."""

    name: str
    model: str
    domains: List[str] = field(
        default_factory=lambda: ["blocksworld", "gripper", "logistics"]
    )
    arms: List[str] = field(default_factory=lambda: ["lmdl", "pddl"])
    n_defects: List[int] = field(default_factory=lambda: [1, 2, 3])
    operators: List[str] = field(default_factory=lambda: list(OPERATORS))
    # Domain-model size ladder: number of inert distractor actions padded onto
    # the core before injecting (isolates the input/output size effects).
    distractors: List[int] = field(default_factory=lambda: [0])
    # Edit granularity: "full" regenerates the domain, "targeted" edits only the
    # changed action(s). Crossing them decomposes the size penalty.
    granularity: List[str] = field(default_factory=lambda: ["full"])
    n_instances: int = 10  # repair instances per cell
    n_problems: int = 8  # witnessing/held-out problems per domain
    # Where witnessing/held-out problems come from: an APB difficulty is not a
    # thing, so None uses the APB adapted set; a difficulty draws from the
    # generated bank (wider, better witnessing).
    problem_difficulty: Optional[str] = None
    give_locus: bool = False  # reveal buggy actions (repair-given-locus arm)
    seed: int = 0
    max_inject_attempts: int = 400
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str = DEFAULT_API_KEY_ENV
    output: str = "results/repair.jsonl"

    def to_json(self) -> str:
        """Serialize the config to indented JSON.

        :returns: The config as JSON text.
        """
        return json.dumps(dataclasses.asdict(self), indent=2)

    @staticmethod
    def from_path(path: Path) -> "RepairConfig":
        """Load a config from a JSON file.

        :param path: The config file to read.
        :returns: The parsed config.
        """
        return RepairConfig(**json.loads(Path(path).read_text()))


def _slug(model: str) -> str:
    """Turn a model id into a filesystem-safe slug.

    :param model: The model identifier (may contain ``/`` and ``.``).
    :returns: A slug usable in filenames and result paths.
    """
    return re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_").lower()


def expand_models(base: RepairConfig, models: List[str]) -> List[RepairConfig]:
    """Fan a base config out into one config per model (the capability sweep).

    Each derived config gets a model-specific name and output path so runs
    don't collide.

    :param base: The template config (its ``model``/``name``/``output`` are
        overwritten per model).
    :param models: The model identifiers to sweep.
    :returns: One config per model.
    """
    configs = []
    for model in models:
        slug = _slug(model)
        configs.append(
            dataclasses.replace(
                base,
                name=f"repair_{slug}",
                model=model,
                output=f"results/repair_{slug}.jsonl",
            )
        )
    return configs


def main(argv=None) -> None:
    """Write one repair config per model to a directory."""
    parser = argparse.ArgumentParser(
        description="Generate domain-repair experiment configs"
    )
    parser.add_argument("--models", nargs="+", required=True, help="Models to sweep")
    parser.add_argument(
        "--domains", nargs="+", default=["blocksworld", "gripper", "logistics"]
    )
    parser.add_argument(
        "--arms", nargs="+", default=["lmdl", "pddl"], choices=["lmdl", "pddl"]
    )
    parser.add_argument("--n-defects", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--operators", nargs="+", default=list(OPERATORS), choices=list(OPERATORS)
    )
    parser.add_argument("--n-instances", type=int, default=10)
    parser.add_argument("--n-problems", type=int, default=8)
    parser.add_argument("--give-locus", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--out-dir", default="configs/repair")
    args = parser.parse_args(argv)

    base = RepairConfig(
        name="repair",
        model="",
        domains=args.domains,
        arms=args.arms,
        n_defects=args.n_defects,
        operators=args.operators,
        n_instances=args.n_instances,
        n_problems=args.n_problems,
        give_locus=args.give_locus,
        seed=args.seed,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in expand_models(base, args.models):
        path = out_dir / f"{cfg.name}.json"
        path.write_text(cfg.to_json())
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
