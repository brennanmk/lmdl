"""
Write banks of generated benchmark instances at controlled difficulty.

Produces, for each (domain, difficulty), a set of solvable instances under
``<root>/<domain>/<difficulty>/``, each written twice: as the canonical
``*.problem.lmdl.json`` and as a compiled ``*.pddl`` (so the LMDL and PDDL
experiment arms each have their native form). Difficulty is the ground-action
band defined in experiments.harness.generators; the shipped APB instances are
too narrow (blocksworld is a single size) to locate where an LLM starts
failing, so these banks span the range instead.

Usage:
  python experiments/generate_instances.py \\
    --domains blocksworld gripper logistics \\
    --difficulties easy medium hard \\
    --n 20 --root experiments/generated
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import random

from lmdl.pddl import build_problem_from_spec
from lmdl.schema import load_domain_schema, save_problem_spec
from experiments.harness.generators import (
    DIFFICULTIES,
    DIFFICULTY,
    count_ground_actions,
)

DOMAINS_DIR = ROOT / "experiments" / "domains"


def _write(domain, label, problems, schema, out_dir):
    """Serialize a list of problems to a bank dir and report width + horizon.

    :param domain: The domain name.
    :param label: The bank label (difficulty or deep tag), for the printout.
    :param problems: The generated problem instances.
    :param schema: The domain schema (for the ground-action count).
    :param out_dir: The destination directory.
    """
    from experiments.harness.solvers import horizon

    out_dir.mkdir(parents=True, exist_ok=True)
    widths, horizons = [], []
    for i, problem in enumerate(problems):
        widths.append(count_ground_actions(schema, problem.objects))
        horizons.append(horizon(domain, problem))
        stem = f"{domain}_{label}_{i:03d}"
        save_problem_spec(problem, out_dir / f"{stem}.problem.lmdl.json")
        (out_dir / f"{stem}.pddl").write_text(
            build_problem_from_spec(problem, domain_name=domain)
        )
    print(
        f"  {domain}/{label}: {len(problems)} instances, "
        f"ground-actions {min(widths)}..{max(widths)}, "
        f"horizon {min(horizons)}..{max(horizons)} steps -> {out_dir}"
    )


def write_bank(domain: str, difficulty: str, n: int, root: Path, seed: int) -> None:
    """Write ``n`` width-bucketed instances for one (domain, difficulty) cell.

    :param domain: The domain to generate for.
    :param difficulty: The difficulty bucket.
    :param n: How many instances to write.
    :param root: The bank root directory.
    :param seed: Base seed; instance ``i`` uses ``seed + i`` for reproducibility.
    """
    from experiments.harness.generators import generate

    schema = load_domain_schema(DOMAINS_DIR / domain / "domain.lmdl.json")
    problems = [generate(domain, difficulty, random.Random(seed + i)) for i in range(n)]
    _write(domain, difficulty, problems, schema, root / domain / difficulty)


def write_deep_blocksworld(n_blocks: int, n: int, root: Path, seed: int) -> None:
    """Write ``n`` deep-structure (long-horizon) blocksworld instances.

    A single tall tower reshaped into another -- the horizon (~4n) and the
    dependency depth (n) scale with block count, unlike the shallow
    width-bucketed instances.

    :param n_blocks: Tower height (drives the horizon).
    :param n: How many instances to write.
    :param root: The bank root directory.
    :param seed: Base seed; instance ``i`` uses ``seed + i``.
    """
    from experiments.harness.generators import generate_blocksworld

    schema = load_domain_schema(DOMAINS_DIR / "blocksworld" / "domain.lmdl.json")
    label = f"deep{n_blocks}"
    problems = [
        generate_blocksworld(n_blocks, random.Random(seed + i), deep=True)
        for i in range(n)
    ]
    _write("blocksworld", label, problems, schema, root / "blocksworld" / label)


def main() -> None:
    """Generate instance banks for the requested domains and difficulties."""
    parser = argparse.ArgumentParser(description="Generate benchmark instance banks")
    parser.add_argument(
        "--domains", nargs="+", default=list(DIFFICULTY), choices=list(DIFFICULTY)
    )
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=list(DIFFICULTIES),
        choices=list(DIFFICULTIES),
    )
    parser.add_argument(
        "--n", type=int, default=20, help="Instances per cell (default: 20)"
    )
    parser.add_argument(
        "--deep-blocks",
        nargs="+",
        type=int,
        help="Generate deep-structure (long-horizon) blocksworld banks at these "
        "block counts, e.g. --deep-blocks 60 120 240 (into blocksworld/deep<N>/). "
        "When set, only these are generated.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", default="experiments/generated")
    args = parser.parse_args()

    root = Path(args.root)
    if args.deep_blocks:
        for n_blocks in args.deep_blocks:
            write_deep_blocksworld(n_blocks, args.n, root, args.seed)
        return
    for domain in args.domains:
        for difficulty in args.difficulties:
            write_bank(domain, difficulty, args.n, root, args.seed)


if __name__ == "__main__":
    main()
