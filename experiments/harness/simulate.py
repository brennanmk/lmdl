"""Forward simulation of ground plans against a ProblemSpec.

Executes the schema's STRIPS action semantics directly: starting from the
problem's initial state, each step's preconditions are checked and its
add/delete effects applied, and the final state is tested against the goal.
Failures come back as precise, feedback-ready messages (which preconditions
failed, which goal atoms are missing) rather than a bare False.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Tuple

from lmdl.nl import format_atom
from lmdl.schema import DomainSchema, ProblemSpec

Atom = Tuple[str, ...]
State = FrozenSet[Atom]


def simulate_plan(
    schema: DomainSchema,
    problem: ProblemSpec,
    steps: List[Dict],
) -> Tuple[bool, Optional[str]]:
    """Execute a plan against the problem's initial state.

    :param schema: The domain schema supplying the action semantics.
    :param problem: The problem instance supplying init and goal.
    :param steps: The plan steps as
        ``{"action": name, "bindings": {param: object}}`` dicts.
    :returns: ``(True, None)`` when every step's preconditions hold and the
        final state satisfies the goal; ``(False, error)`` on first failure.
    """
    state: State = problem.init_atoms()
    for i, step in enumerate(steps):
        name = step["action"]
        bindings = step["bindings"]
        new_state = _apply(schema, state, name, bindings)
        if new_state is None:
            failed = _failed_preconditions(schema, state, name, bindings)
            return False, (
                f"step {i + 1} ({name}): precondition(s) not satisfied: "
                + ", ".join(failed)
            )
        state = new_state

    unsatisfied = [format_atom(a) for a in problem.goal_atoms() if a not in state]
    if unsatisfied:
        return False, "goal not reached — missing: " + ", ".join(unsatisfied)
    return True, None


def plan_cost(schema: DomainSchema, steps: List[Dict]) -> float:
    """Total cost of a plan under the schema's action costs.

    When any action declares a ``cost`` the plan cost is the sum of the
    executed actions' costs (a costless action contributes 0, matching a PDDL
    ``:action-costs`` domain where it has no ``increase`` effect). When *no*
    action declares a cost the domain is pure STRIPS, so cost falls back to
    plan length (unit cost per step).

    :param schema: The domain supplying action costs.
    :param steps: The plan steps as ``{"action": name, "bindings": {...}}``.
    :returns: The plan's total cost.
    """
    if not any(a.cost is not None for a in schema.actions.values()):
        return float(len(steps))
    total = 0.0
    for step in steps:
        action = schema.actions.get(step["action"])
        if action is not None and action.cost is not None:
            total += action.cost
    return total


def _apply(
    schema: DomainSchema,
    state: State,
    action_name: str,
    bindings: Dict[str, str],
) -> Optional[State]:
    """Apply one ground action to a state.

    :param schema: The domain schema supplying the action semantics.
    :param state: The state to apply the action in.
    :param action_name: The action to apply.
    :param bindings: Parameter name -> object name.
    :returns: The successor state, or ``None`` when the action is unknown or
        a precondition fails.
    """
    action = schema.actions.get(action_name)
    if action is None:
        return None

    def ground(template: List[str]) -> Atom:
        """Ground an atom template with the step's bindings."""
        return (template[0],) + tuple(bindings.get(v, v) for v in template[1:])

    if any(ground(t) not in state for t in action.pre):
        return None
    if any(ground(t) in state for t in action.neg_pre):
        return None

    # Collect unconditional effects plus any conditional effects whose
    # conditions hold in the pre-state, then apply them simultaneously
    # (delete before add, so adds win a same-atom conflict, per PDDL).
    deletes = [ground(t) for t in action.delete]
    adds = [ground(t) for t in action.add]
    for ce in action.cond_effects:
        if all(ground(t) in state for t in ce.when):
            deletes.extend(ground(t) for t in ce.delete)
            adds.extend(ground(t) for t in ce.add)

    s = set(state)
    for atom in deletes:
        s.discard(atom)
    for atom in adds:
        s.add(atom)
    return frozenset(s)


def _failed_preconditions(
    schema: DomainSchema, state: State, action_name: str, bindings: Dict[str, str]
) -> List[str]:
    """Describe which of an action's preconditions fail in a state.

    :param schema: The domain schema supplying the action semantics.
    :param state: The state the action was attempted in.
    :param action_name: The action that failed.
    :param bindings: Parameter name -> object name.
    :returns: The unsatisfied ground preconditions, formatted for feedback.
    """
    action = schema.actions.get(action_name)
    if action is None:
        return [f"unknown action {action_name!r}"]

    def ground(t: List[str]) -> Atom:
        """Ground an atom template with the step's bindings."""
        return (t[0],) + tuple(bindings.get(v, v) for v in t[1:])

    failed = [format_atom(ground(t)) for t in action.pre if ground(t) not in state]
    failed += [
        f"not {format_atom(ground(t))}" for t in action.neg_pre if ground(t) in state
    ]
    return failed or ["(all preconditions)"]
