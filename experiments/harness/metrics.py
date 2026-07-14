"""Result types for LMDL/PDDL planning experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import List, Optional


@dataclass
class TrialResult:
    """Result of one LLM call attempting to generate a plan."""

    structural_valid: bool  # output parsed (JSON array / PDDL action sequence)
    type_valid: bool  # action names + param types check out
    plan_valid: bool  # simulation reached the goal
    n_retries: int  # extra LLM calls beyond the first
    context_tokens: int  # tokens in the context given to the LLM
    output_tokens: int  # tokens in the LLM's final response
    error_message: Optional[str] = None
    raw_output: str = ""


@dataclass
class GenerationResult:
    """Result of one LLM call attempting to generate a domain fragment
    (an action definition or the predicate declarations)."""

    structural_valid: bool  # output parsed (JSON object / PDDL block)
    type_valid: bool  # known predicates, correct arities, bound variables
    semantic_valid: bool  # equivalent to the reference definition
    n_retries: int  # extra LLM calls beyond the first
    context_tokens: int  # tokens in the base prompt given to the LLM
    output_tokens: int  # tokens in the LLM's final response
    error_message: Optional[str] = None
    raw_output: str = ""


@dataclass
class EvalSummary:
    domain: str
    problem: str
    context_source: str  # "lmdl" | "apb_nl" | "pddl_raw"
    output_format: str  # "lmdl" | "pddl"
    n_trials: int
    structural_validity_rate: float
    type_validity_rate: float
    plan_validity_rate: float
    mean_retries: float
    mean_context_tokens: float
    mean_output_tokens: float
    trials: List[TrialResult] = field(default_factory=list, repr=False)


def summarize(
    results: List[TrialResult],
    domain: str,
    problem: str,
    context_source: str,
    output_format: str,
) -> EvalSummary:
    """Aggregate a group of trials into per-cell validity rates and means.

    :param results: The trials to aggregate (must be non-empty).
    :param domain: The domain the trials ran on.
    :param problem: The problem instance the trials ran on.
    :param context_source: The context representation used
        (``"lmdl"`` | ``"apb_nl"`` | ``"pddl_raw"``).
    :param output_format: The plan output format used (``"lmdl"`` | ``"pddl"``).
    :returns: The aggregated summary, retaining the individual trials.
    """
    n = len(results)
    return EvalSummary(
        domain=domain,
        problem=problem,
        context_source=context_source,
        output_format=output_format,
        n_trials=n,
        structural_validity_rate=sum(r.structural_valid for r in results) / n,
        type_validity_rate=sum(r.type_valid for r in results) / n,
        plan_validity_rate=sum(r.plan_valid for r in results) / n,
        mean_retries=mean(r.n_retries for r in results),
        mean_context_tokens=mean(r.context_tokens for r in results),
        mean_output_tokens=mean(r.output_tokens for r in results),
        trials=results,
    )
