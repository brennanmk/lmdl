"""
LMDL: Language-Model Domain Language.

The base planning schema: sorts, predicates, actions, problem instances,
PDDL compilation, and template-driven NL rendering. The pydantic models
ignore unknown JSON fields and subclass cleanly, so downstream projects can
extend the schema without changes here.
"""

from lmdl.schema import (
    ActionParam,
    ActionSpec,
    AtomTemplate,
    CondEffect,
    DomainSchema,
    FunctionSpec,
    FunctionTerm,
    GroundAtom,
    NumericCondition,
    NumericEffect,
    NumericInit,
    PredicateArg,
    PredicateSpec,
    PrimitiveRegistry,
    ProblemSpec,
    domain_profile_json_schema,
    dumps_domain_schema,
    load_domain_schema,
    load_problem_spec,
    save_domain_schema,
    save_problem_spec,
)
from lmdl.nl import domain_nl, format_atom, problem_nl, render_atom
from lmdl import prompts
from lmdl.pddl import (
    Atom,
    action_from_pddl,
    build_domain,
    build_problem,
    build_problem_from_spec,
    domain_from_pddl,
    domain_types_from_pddl,
    extract_action_pddl,
    load_problem,
    minimal_problem,
    predicates_from_pddl,
    problem_from_pddl,
)

__all__ = [
    # base planning schema
    "ActionParam",
    "ActionSpec",
    "AtomTemplate",
    "CondEffect",
    "DomainSchema",
    "FunctionSpec",
    "FunctionTerm",
    "GroundAtom",
    "NumericCondition",
    "NumericEffect",
    "NumericInit",
    "PredicateArg",
    "PredicateSpec",
    "PrimitiveRegistry",
    "ProblemSpec",
    "domain_profile_json_schema",
    "dumps_domain_schema",
    "load_domain_schema",
    "load_problem_spec",
    "save_domain_schema",
    "save_problem_spec",
    # natural-language rendering and prompt snippets
    "prompts",
    "domain_nl",
    "format_atom",
    "problem_nl",
    "render_atom",
    # PDDL compilation + ingestion
    "Atom",
    "action_from_pddl",
    "build_domain",
    "build_problem",
    "build_problem_from_spec",
    "domain_from_pddl",
    "domain_types_from_pddl",
    "extract_action_pddl",
    "load_problem",
    "minimal_problem",
    "predicates_from_pddl",
    "problem_from_pddl",
]
