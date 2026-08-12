"""
Domain context generators for LLM prompting experiments.

Two representations of the same domain, both designed to be comparable:
  lmdl_domain_context()     derives NL from schema description fields (no LLM needed)
  pddl_raw_context() returns raw PDDL text (the classic baseline)

The APB NL representation is now generated in process by
experiments.harness.apb.generate_nl_domain (endpoint-agnostic), not loaded from
pre-generated files.

lmdl_problem_context() is the problem-side counterpart of lmdl_domain_context: it
renders a ProblemSpec as NL via the schema's predicate templates (lmdl.nl).

All return a ContextResult with .text and .token_count so experiments can
directly compare context sizes and LLM performance across representations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from lmdl.nl import domain_nl, problem_nl
from lmdl.prompts import DOMAIN_LEGEND
from lmdl.pddl import extract_action_pddl
from lmdl.schema import DomainSchema, ProblemSpec


@dataclass
class ContextResult:
    """One domain representation, ready to drop into a prompt."""

    text: str
    token_count: int
    source: str  # "lmdl" | "apb_nl" | "pddl_raw"


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count tokens using tiktoken if available, else a char-based estimate.

    The fallback is ``len(text) / 4`` (≈ English/JSON bytes-per-token), *not*
    word count: our LMDL output is whitespace-free compact JSON, so a word
    count collapses a multi-thousand-token plan to 1. Install tiktoken for
    exact counts (it is an optional experiment dependency).

    :param text: The text to measure.
    :param model: The model whose tokenizer to use.
    :returns: The token count (exact with tiktoken, else a ~chars/4 estimate).
    """
    try:
        import tiktoken

        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except ImportError:
        return max(1, round(len(text) / 4))


def lmdl_domain_context(
    schema: DomainSchema,
    exclude_action: Optional[str] = None,
    model: str = "gpt-4o",
    include_legend: bool = True,
) -> ContextResult:
    """Generate NL domain context via :func:`lmdl.nl.domain_nl`.

    No LLM call required -- descriptions are authored in the domain profile.
    The legend explaining the notation is part of the lmdl representation's
    cost, so it is included (and counted) here rather than in the prompt
    templates.

    :param schema: The domain schema to render.
    :param exclude_action: Optionally remove one action so it can be used as
        a generation target.
    :param model: The model whose tokenizer measures the context.
    :param include_legend: Prepend :data:`lmdl.prompts.DOMAIN_LEGEND` so
        models unfamiliar with the notation know how to read it.
    :returns: The rendered context and its token count.
    """
    text = domain_nl(schema, exclude_action=exclude_action)
    if include_legend:
        text = DOMAIN_LEGEND + text
    return ContextResult(
        text=text, token_count=count_tokens(text, model), source="lmdl"
    )


def lmdl_problem_context(
    problem: ProblemSpec,
    schema: DomainSchema,
    model: str = "gpt-4o",
) -> ContextResult:
    """Render a problem instance as NL via the schema's predicate templates.

    No LLM call required -- templates are authored in the domain profile.

    :param problem: The problem instance to render.
    :param schema: The domain schema supplying the templates.
    :param model: The model whose tokenizer measures the context.
    :returns: The rendered context and its token count.
    """
    text = problem_nl(problem, schema)
    return ContextResult(
        text=text, token_count=count_tokens(text, model), source="lmdl"
    )


def pddl_raw_context(
    pddl_path: Path,
    exclude_action: Optional[str] = None,
    model: str = "gpt-4o",
) -> ContextResult:
    """Return the raw PDDL domain file as context (the classic baseline).

    :param pddl_path: The PDDL domain file to load.
    :param exclude_action: Optionally strip the held-out action block so the
        LLM cannot copy it.
    :param model: The model whose tokenizer measures the context.
    :returns: The loaded context and its token count.
    """
    text = pddl_path.read_text().strip()

    if exclude_action is not None:
        text = _strip_action_from_pddl(text, exclude_action)

    return ContextResult(
        text=text, token_count=count_tokens(text, model), source="pddl_raw"
    )


def _strip_action_from_pddl(pddl_text: str, action_name: str) -> str:
    """Remove an (:action name ...) block from a PDDL domain string.

    :param pddl_text: The full PDDL domain text.
    :param action_name: The action whose block to remove.
    :returns: The domain text without the block (unchanged when absent).
    """
    block = extract_action_pddl(pddl_text, action_name)
    if block is None:
        return pddl_text
    return pddl_text.replace(block, "", 1)
