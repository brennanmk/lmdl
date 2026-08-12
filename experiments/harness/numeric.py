"""
Numeric-fluent simulation (PDDL ``:numeric-fluents``).

Extends the propositional forward simulator with a numeric state: a map from
ground function terms ``(func, *objects)`` to values. On top of the STRIPS
transition it checks numeric preconditions (``(>= (fuel ?t) 10)``) and applies
numeric effects (``assign``/``increase``/``decrease``/``scale-up``/
``scale-down``), so plans over mixed propositional+numeric domains can be
validated exactly as the base simulator validates STRIPS plans.

Kept separate from :mod:`experiments.harness.simulate` because numeric
planning is its own PDDL track; propositional domains never touch this module.
The propositional half is delegated to ``simulate._apply`` so the two
executors share one STRIPS semantics.
"""

from __future__ import annotations

import operator
from typing import Callable, Dict, List, Optional, Tuple

from lmdl.nl import format_atom
from lmdl.schema import DomainSchema, ProblemSpec
from experiments.harness.simulate import (
    Atom,
    State,
    _apply,
    _failed_preconditions,
)

# Ground function term -> value.
NumericState = Dict[Tuple[str, ...], float]

_COMPARATORS: Dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "=": operator.eq,
}

_ASSIGNERS: Dict[str, Callable[[float, float], float]] = {
    "assign": lambda _old, new: new,
    "increase": operator.add,
    "decrease": operator.sub,
    "scale-up": operator.mul,
    "scale-down": operator.truediv,
}


def _ground(term: List[str], bindings: Dict[str, str]) -> Atom:
    """Ground a function term with an action's parameter bindings.

    :param term: A lifted function term ``[name, *vars]``.
    :param bindings: Parameter name -> object name.
    :returns: The ground term ``(name, *objects)``.
    """
    return (term[0],) + tuple(bindings.get(v, v) for v in term[1:])


def eval_operand(operand, bindings: Dict[str, str], num: NumericState) -> float:
    """Evaluate a numeric operand to a value.

    :param operand: A constant, or a function term ``[name, *vars]`` whose
        value is read from the numeric state (defaulting to 0.0 when unset).
    :param bindings: The action's parameter bindings.
    :param num: The current numeric state.
    :returns: The operand's numeric value.
    """
    if isinstance(operand, (int, float)):
        return float(operand)
    return num.get(_ground(operand, bindings), 0.0)


def check_numeric_preconditions(
    schema: DomainSchema,
    action_name: str,
    bindings: Dict[str, str],
    num: NumericState,
) -> Optional[str]:
    """Whether an action's numeric preconditions hold in a numeric state.

    :param schema: The domain supplying the action.
    :param action_name: The action being applied.
    :param bindings: The action's parameter bindings.
    :param num: The current numeric state.
    :returns: An error string on the first unsatisfied comparison, else
        ``None``.
    """
    action = schema.actions.get(action_name)
    if action is None:
        return None
    for cond in action.num_pre:
        lhs = num.get(_ground(cond.lhs, bindings), 0.0)
        rhs = eval_operand(cond.rhs, bindings, num)
        if not _COMPARATORS[cond.op](lhs, rhs):
            return (
                f"{format_atom(_ground(cond.lhs, bindings))} {cond.op} {rhs} (is {lhs})"
            )
    return None


def apply_numeric_effects(
    schema: DomainSchema,
    action_name: str,
    bindings: Dict[str, str],
    num: NumericState,
) -> NumericState:
    """Apply an action's numeric effects to a numeric state.

    :param schema: The domain supplying the action.
    :param action_name: The action being applied.
    :param bindings: The action's parameter bindings.
    :param num: The numeric state before the action.
    :returns: The updated numeric state (a new dict).
    """
    action = schema.actions.get(action_name)
    updated = dict(num)
    if action is None:
        return updated
    for eff in action.num_effects:
        target = _ground(eff.lhs, bindings)
        operand = eval_operand(eff.rhs, bindings, num)
        updated[target] = _ASSIGNERS[eff.op](updated.get(target, 0.0), operand)
    return updated


def simulate_numeric_plan(
    schema: DomainSchema,
    problem: ProblemSpec,
    steps: List[Dict],
) -> Tuple[bool, Optional[str]]:
    """Execute a plan over a mixed propositional + numeric state.

    Each step must satisfy both its propositional preconditions (via the base
    STRIPS semantics) and its numeric preconditions; propositional and numeric
    effects are then applied. The goal is the problem's propositional goal.

    :param schema: The domain supplying the action semantics.
    :param problem: The problem supplying init (propositional and numeric) and
        goal.
    :param steps: The plan steps as ``{"action": name, "bindings": {...}}``.
    :returns: ``(True, None)`` on success, else ``(False, error)`` on the first
        failing step or an unmet goal.
    """
    prop: State = problem.init_atoms()
    num: NumericState = problem.init_numeric()
    for i, step in enumerate(steps):
        name, bindings = step["action"], step["bindings"]

        num_error = check_numeric_preconditions(schema, name, bindings, num)
        if num_error is not None:
            return (
                False,
                f"step {i + 1} ({name}): numeric precondition unmet: {num_error}",
            )

        new_prop = _apply(schema, prop, name, bindings)
        if new_prop is None:
            failed = _failed_preconditions(schema, prop, name, bindings)
            return False, (
                f"step {i + 1} ({name}): precondition(s) not satisfied: "
                + ", ".join(failed)
            )

        num = apply_numeric_effects(schema, name, bindings, num)
        prop = new_prop

    unsatisfied = [format_atom(a) for a in problem.goal_atoms() if a not in prop]
    if unsatisfied:
        return False, "goal not reached — missing: " + ", ".join(unsatisfied)
    return True, None
