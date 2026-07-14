"""
``lmdl-convert``: convert between PDDL files and canonical LMDL JSON.

The input kind is detected from its content and converted to the other
representation:

  PDDL domain    (define (domain ...))              -> LMDL domain JSON
  PDDL problem   (define (problem ...))             -> LMDL problem JSON
  LMDL domain    JSON with sorts/predicates/actions -> PDDL domain
  LMDL problem   JSON with objects/init/goal        -> PDDL problem

PDDL -> LMDL is lossy upward: PDDL carries no NL, so the ``description`` and
``template`` fields come out empty for authors to fill in. LMDL -> PDDL is
the standard compilation path (``build_domain`` / ``build_problem_from_spec``).

Usage:
  lmdl-convert domain.pddl                          # LMDL JSON to stdout
  lmdl-convert domain.lmdl.json --name blocksworld  # PDDL to stdout
  lmdl-convert instance-0.pddl -o instance-0.problem.lmdl.json
  python -m lmdl.convert ...                            # equivalent invocation
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from lmdl.pddl import (
    build_domain,
    build_problem_from_spec,
    domain_from_pddl,
    problem_from_pddl,
)
from lmdl.schema import ProblemSpec, dumps_domain_schema, load_domain_schema

# (format, kind) pairs returned by _detect
_PDDL_DOMAIN_RE = r"\(\s*define\s*\(\s*domain\b"
_PDDL_PROBLEM_RE = r"\(\s*define\s*\(\s*problem\b"


def _detect(text: str) -> Tuple[str, str]:
    """Detect an input file's representation and kind from its content.

    :param text: The file's full text.
    :returns: ``(format, kind)`` with format ``"pddl"`` | ``"lmdl"`` and kind
        ``"domain"`` | ``"problem"``.
    :raises ValueError: If the content is neither recognizable PDDL nor
        recognizable LMDL JSON.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        if re.search(_PDDL_DOMAIN_RE, text, re.IGNORECASE):
            return "pddl", "domain"
        if re.search(_PDDL_PROBLEM_RE, text, re.IGNORECASE):
            return "pddl", "problem"
        raise ValueError(
            "input is neither LMDL JSON nor a PDDL (define (domain|problem ...))"
        )

    if not isinstance(payload, dict):
        raise ValueError("LMDL JSON input must be an object")
    if {"init", "goal", "objects"} & set(payload):
        return "lmdl", "problem"
    if {"predicates", "actions", "sorts"} & set(payload):
        return "lmdl", "domain"
    raise ValueError(
        "JSON input has neither problem keys (objects/init/goal) nor "
        "domain keys (sorts/predicates/actions)"
    )


def convert(path: Path, name: str = "domain") -> str:
    """Convert one file to the opposite representation.

    :param path: The PDDL or LMDL JSON file to convert.
    :param name: The domain name to write into compiled PDDL headers
        (LMDL carries no domain name; ignored for other conversions).
    :returns: The converted text.
    :raises ValueError: If the input kind cannot be detected or parsed.
    """
    text = path.read_text()
    fmt, kind = _detect(text)

    if fmt == "pddl" and kind == "domain":
        return dumps_domain_schema(domain_from_pddl(text))
    if fmt == "pddl" and kind == "problem":
        return problem_from_pddl(text).model_dump_json(indent=2)
    if kind == "domain":
        return build_domain(load_domain_schema(path), name)
    return build_problem_from_spec(ProblemSpec.model_validate_json(text))


def main(argv: Optional[List[str]] = None) -> None:
    """Parse command-line arguments and run one conversion.

    :param argv: Arguments to parse instead of ``sys.argv`` (for tests).
    """
    parser = argparse.ArgumentParser(
        prog="lmdl-convert",
        description="Convert a PDDL domain/problem file to LMDL JSON, or back.",
    )
    parser.add_argument("input", type=Path, help="PDDL or LMDL JSON file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write here instead of stdout",
    )
    parser.add_argument(
        "--name",
        default="domain",
        help="Domain name for compiled PDDL output (default: domain)",
    )
    args = parser.parse_args(argv)

    try:
        result = convert(args.input, name=args.name)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"lmdl-convert: {e}")

    if args.output is not None:
        args.output.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
