"""
Representation size comparison: raw PDDL vs LMDL vs LMDL-derived NL.

For each domain, measures the domain description and its problem instances in
characters and tokens (tiktoken BPE; word count if tiktoken is missing) across
three representations:

  pddl            raw PDDL files (APB's domain.pddl + instance .pddl)
  lmdl (json)     the canonical JSON form as authored -- note this carries the
                  NL descriptions and templates that PDDL has no equivalent of
  lmdl (nl)       NL derived from the schema: lmdl_domain_context + problem_nl

Problem sizes are averaged over every instance in the domain's instance
directory (limit with --n-instances). Tokens are the metric that hits
the context window and the bill; characters are a tokenizer-independent check.

Usage:
  python experiments/compare_sizes.py --domains blocksworld gripper logistics
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lmdl.nl import problem_nl
from lmdl.pddl import load_problem
from lmdl.schema import DomainSchema, ProblemSpec, load_domain_schema
from experiments.harness.context import count_tokens, lmdl_domain_context

APB_DATA = ROOT / "experiments" / "autoplanbench" / "data"
DOMAINS_DIR = ROOT / "experiments" / "domains"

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


@dataclass
class Size:
    """The size of one text in characters and tokens."""

    chars: int
    tokens: int

    def __add__(self, other: "Size") -> "Size":
        """Add two sizes component-wise.

        :param other: The size to add.
        :returns: The summed size.
        """
        return Size(self.chars + other.chars, self.tokens + other.tokens)


def measure(text: str, model: str) -> Size:
    """Measure a text in characters and tokens.

    :param text: The text to measure.
    :param model: The tiktoken model for the token count.
    :returns: The text's size.
    """
    return Size(chars=len(text), tokens=count_tokens(text, model))


def mean_size(sizes: List[Size]) -> Size:
    """Average a list of sizes component-wise.

    :param sizes: The sizes to average (must be non-empty).
    :returns: The mean size, rounded to whole counts.
    """
    n = len(sizes)
    return Size(
        chars=round(sum(s.chars for s in sizes) / n),
        tokens=round(sum(s.tokens for s in sizes) / n),
    )


def domain_texts(schema: DomainSchema, cfg: Dict[str, Path]) -> Dict[str, str]:
    """Produce the three domain-level representations.

    :param schema: The loaded domain schema.
    :param cfg: The domain's file paths from ``DOMAIN_CONFIG``.
    :returns: Representation text keyed by row label.
    """
    return {
        "pddl": cfg["pddl"].read_text().strip(),
        "lmdl (json)": cfg["schema"].read_text().strip(),
        "lmdl (nl)": lmdl_domain_context(schema).text,
    }


def problem_texts(spec: ProblemSpec, schema: DomainSchema, raw: str) -> Dict[str, str]:
    """Produce the three problem-level representations.

    :param spec: The ingested problem instance.
    :param schema: The domain schema, for NL rendering.
    :param raw: The original PDDL instance text.
    :returns: Representation text keyed by row label.
    """
    return {
        "pddl": raw.strip(),
        "lmdl (json)": spec.model_dump_json(indent=2),
        "lmdl (nl)": problem_nl(spec, schema),
    }


def print_table(
    domain_name: str,
    n_instances: int,
    dom_sizes: Dict[str, Size],
    prob_sizes: Dict[str, Size],
) -> None:
    """Print one domain's size table.

    :param domain_name: The domain being reported.
    :param n_instances: How many instances the problem sizes average over.
    :param dom_sizes: Domain-level sizes keyed by row label.
    :param prob_sizes: Mean problem-level sizes keyed by row label.
    """
    print(f"\n=== {domain_name} (problems averaged over {n_instances} instances) ===")
    header = (
        f"{'representation':<16}"
        f"{'domain':>16}{'problem':>16}{'total':>16}{'tokens':>10}\n"
        f"{'':<16}"
        f"{'chars':>8}{'tok':>8}{'chars':>8}{'tok':>8}{'chars':>8}{'tok':>8}{'× pddl':>10}"
    )
    print(header)

    pddl_total = (dom_sizes["pddl"] + prob_sizes["pddl"]).tokens
    for label in dom_sizes:
        dom, prob = dom_sizes[label], prob_sizes[label]
        total = dom + prob
        ratio = total.tokens / pddl_total
        print(
            f"{label:<16}"
            f"{dom.chars:>8}{dom.tokens:>8}"
            f"{prob.chars:>8}{prob.tokens:>8}"
            f"{total.chars:>8}{total.tokens:>8}"
            f"{ratio:>9.2f}×"
        )


def run(args: argparse.Namespace) -> None:
    """Measure and print the size tables for the requested domains.

    :param args: The parsed command-line arguments.
    """
    for domain_name in args.domains:
        cfg = DOMAIN_CONFIG[domain_name]
        schema = load_domain_schema(cfg["schema"])
        instance_files = sorted(cfg["instances"].glob("*.pddl"))[: args.n_instances]

        dom_sizes = {
            label: measure(text, args.token_model)
            for label, text in domain_texts(schema, cfg).items()
        }

        per_instance: Dict[str, List[Size]] = {label: [] for label in dom_sizes}
        for inst_path in instance_files:
            raw = inst_path.read_text()
            spec = load_problem(inst_path)
            for label, text in problem_texts(spec, schema, raw).items():
                per_instance[label].append(measure(text, args.token_model))
        prob_sizes = {label: mean_size(sizes) for label, sizes in per_instance.items()}

        print_table(domain_name, len(instance_files), dom_sizes, prob_sizes)


def main() -> None:
    """Parse command-line arguments and run the comparison."""
    parser = argparse.ArgumentParser(
        description="Compare sizes of PDDL vs LMDL vs NL representations"
    )
    parser.add_argument(
        "--domains", nargs="+", default=list(DOMAIN_CONFIG), choices=list(DOMAIN_CONFIG)
    )
    parser.add_argument(
        "--n-instances",
        type=int,
        default=None,
        help="Problem instances to average over (default: all)",
    )
    parser.add_argument(
        "--token-model",
        default="gpt-4o",
        help="tiktoken model for token counts (default: gpt-4o)",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
