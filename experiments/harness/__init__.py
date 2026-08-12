"""The importable experiment library for the LMDL vs PDDL LLM studies.

Modules::

  context.py    the three domain representations to prompt with (LMDL-derived
                NL, APB's NL encoding, raw PDDL), with held-out-action hooks
  evaluate.py   plan-generation evaluators with validation+feedback loops
  generate.py   domain-fragment (action / predicate) generation evaluators
  simulate.py   forward STRIPS simulation used to validate plans
  metrics.py    per-trial result records and aggregation

Everything takes an injected ``llm_call`` (one prompt in, one completion
out), so any provider -- or a mock in tests -- can drive it.
"""

from experiments.harness.context import (
    ContextResult,
    lmdl_domain_context,
    lmdl_problem_context,
    pddl_raw_context,
    count_tokens,
)
from experiments.harness.metrics import (
    TrialResult,
    GenerationResult,
    EvalSummary,
    summarize,
)
from experiments.harness.evaluate import evaluate_lmdl_plan, evaluate_pddl_plan
from experiments.harness.generate import (
    evaluate_lmdl_action,
    evaluate_lmdl_structured_action,
    evaluate_lmdl_structured_predicates,
    evaluate_pddl_action,
    evaluate_lmdl_predicates,
    evaluate_pddl_predicates,
)
from experiments.harness.simulate import simulate_plan, plan_cost
from experiments.harness.repair import (
    Defect,
    RepairInstance,
    RepairScore,
    atom_loci,
    behavioral_equivalence,
    inject,
    introduces_type_error,
    pad_domain,
    score_repair,
    type_valid,
    type_violations,
)
from experiments.harness.repair_eval import (
    RepairTrial,
    evaluate_lmdl_repair,
    evaluate_pddl_repair,
)

__all__ = [
    "ContextResult",
    "lmdl_domain_context",
    "lmdl_problem_context",
    "pddl_raw_context",
    "count_tokens",
    "TrialResult",
    "GenerationResult",
    "EvalSummary",
    "summarize",
    "evaluate_lmdl_plan",
    "evaluate_pddl_plan",
    "evaluate_lmdl_action",
    "evaluate_pddl_action",
    "evaluate_lmdl_predicates",
    "evaluate_pddl_predicates",
    "evaluate_lmdl_structured_action",
    "evaluate_lmdl_structured_predicates",
    "simulate_plan",
    "plan_cost",
    "Defect",
    "RepairInstance",
    "RepairScore",
    "RepairTrial",
    "atom_loci",
    "behavioral_equivalence",
    "inject",
    "introduces_type_error",
    "pad_domain",
    "score_repair",
    "type_valid",
    "type_violations",
    "evaluate_lmdl_repair",
    "evaluate_pddl_repair",
]
