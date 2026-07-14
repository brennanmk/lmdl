"""
Natural-language rendering of domains, ground atoms, and problem instances.

Each predicate in a domain profile carries an NL ``template`` with ``{arg}``
placeholders (e.g. ``"block {x} is on top of block {y}"``); rendering a state
or goal is placeholder substitution -- no LLM required. ``domain_nl`` is the
domain-side counterpart: it renders the predicate and action vocabulary from
the schema's authored ``description`` fields, with the formal signatures and
pre/add/delete structure kept symbolic.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from lmdl.schema import DomainSchema, ProblemSpec


def format_atom(atom: Sequence[str]) -> str:
    """Format an atom as compact ``pred(a, b)`` text (bare ``pred`` when
    zero-arity).

    Works on both ground atoms (object arguments) and atom templates
    (variable arguments).

    :param atom: The atom as ``(name, *args)``.
    :returns: The atom as compact symbolic text.
    """
    name, args = atom[0], atom[1:]
    return name if not args else f"{name}({', '.join(args)})"


def render_atom(atom: Sequence[str], schema: DomainSchema) -> str:
    """Render a ground atom ``(pred, obj1, obj2)`` as an NL sentence via its
    predicate's template.

    Falls back to the symbolic form ``pred(obj1, obj2)`` when the predicate is
    unknown, has no template, or the atom's arity doesn't match.

    :param atom: The ground atom as ``(predicate_name, *object_names)``.
    :param schema: The domain schema supplying the predicate templates.
    :returns: One NL sentence (or the symbolic fallback form).
    """
    name, objs = atom[0], list(atom[1:])
    pred = schema.predicates.get(name)
    if pred is None or not pred.template or len(pred.args) != len(objs):
        return format_atom(atom)
    # Substitute by whole placeholder token rather than str.format so that
    # hyphenated arg names (illegal as format fields) still work.
    text = pred.template
    for arg, obj in zip(pred.args, objs):
        text = text.replace("{" + arg.name + "}", obj)
    return text


def domain_nl(schema: DomainSchema, exclude_action: Optional[str] = None) -> str:
    """Render a domain's vocabulary as text from its authored descriptions.

    Predicates and actions are listed with their typed signatures and NL
    ``description`` fields; each action's pre/add/delete atoms stay symbolic
    (``clear(underob), holding(ob)``). No LLM required.

    :param schema: The domain schema to render.
    :param exclude_action: Optionally omit one action, e.g. so it can serve
        as a held-out generation target.
    :returns: The domain description, one predicate/action per block.
    """
    lines = ["Predicates:"]
    for name, pred in schema.predicates.items():
        sig = ", ".join(f"{a.name}: {a.type}" for a in pred.args) if pred.args else ""
        desc = f" — {pred.description}" if pred.description else ""
        lines.append(f"  {name}({sig}){desc}")

    lines.append("")
    lines.append("Actions:")
    for name, action in schema.actions.items():
        if name == exclude_action:
            continue
        sig = ", ".join(f"{p.name}: {p.type}" for p in action.params)
        desc = f" — {action.description}" if action.description else ""
        lines.append(f"  {name}({sig}){desc}")

        pre_str = ", ".join(format_atom(t) for t in action.pre) or "—"
        add_str = ", ".join(format_atom(t) for t in action.add) or "—"
        del_str = ", ".join(format_atom(t) for t in action.delete) or "—"
        lines.append(f"    preconditions: {pre_str}")
        lines.append(f"    add: {add_str}")
        lines.append(f"    delete: {del_str}")

    return "\n".join(lines)


def problem_nl(problem: ProblemSpec, schema: DomainSchema) -> str:
    """Render a problem instance as NL: objects grouped by sort, then the
    initial state and goal as one templated sentence per ground atom.

    :param problem: The problem instance to render.
    :param schema: The domain schema supplying the predicate templates.
    :returns: The full NL problem statement (objects, initial state, goal).
    """
    by_sort: Dict[str, List[str]] = defaultdict(list)
    for obj, sort in problem.objects.items():
        by_sort[sort].append(obj)
    obj_lines = [
        f"  {sort}: {', '.join(sorted(objs))}" for sort, objs in sorted(by_sort.items())
    ]
    init_lines = [f"  - {render_atom(a, schema)}" for a in sorted(problem.init)]
    goal_lines = [f"  - {render_atom(a, schema)}" for a in problem.goal]

    return (
        "Objects:\n"
        + "\n".join(obj_lines)
        + "\n\nInitial state:\n"
        + "\n".join(init_lines)
        + "\n\nGoal:\n"
        + "\n".join(goal_lines)
    )
