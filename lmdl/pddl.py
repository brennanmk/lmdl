"""
PDDL domain and problem generation from DomainSchema, plus ingestion of
external PDDL problem instances into ProblemSpec.

PDDL domains are a compilation target produced on demand for pyperplan; they
are never authored by hand -- the schema is the single source of truth.
Problem instances flow both ways: ``build_problem_from_spec`` compiles a
ProblemSpec to PDDL, and ``load_problem`` / ``problem_from_pddl`` ingest
benchmark PDDL instances (e.g. APB's) into the canonical ProblemSpec.

Domains flow both ways too: ``domain_from_pddl`` ingests a full PDDL domain
into a :class:`DomainSchema` (structure only -- PDDL has no NL fields), and
``action_from_pddl`` / ``predicates_from_pddl`` parse individual fragments
(e.g. LLM-generated ones), with ``extract_action_pddl`` /
``domain_types_from_pddl`` pulling reference definitions out of benchmark
files. All fragment parse failures raise ValueError with a message suitable
for LLM feedback loops.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from lmdl.schema import (
    ActionSpec,
    AtomTemplate,
    DomainSchema,
    FunctionSpec,
    PredicateSpec,
    PrimitiveRegistry,
    ProblemSpec,
)

# A ground atom: (predicate_name, *args). e.g. ("on", "stick", "table")
Atom = Tuple[str, ...]

# A parsed s-expression: an atom token or a nested list of them.
Sexp = Union[str, List["Sexp"]]


def build_domain(schema: DomainSchema, name: str = "domain") -> str:
    """Generate a PDDL domain string from the schema.

    :param schema: The domain schema to compile.
    :param name: The domain name written into the PDDL header.
    :returns: The complete ``(define (domain ...))`` text.
    """
    has_costs = any(a.cost is not None for a in schema.actions.values())
    has_neg = any(a.neg_pre for a in schema.actions.values())
    has_cond = any(a.cond_effects for a in schema.actions.values())
    has_numeric = bool(schema.functions)
    requirements = (
        "  (:requirements :strips :typing"
        + (" :negative-preconditions" if has_neg else "")
        + (" :conditional-effects" if has_cond else "")
        + (" :numeric-fluents" if has_numeric else "")
        + (" :action-costs" if has_costs else "")
        + ")"
    )
    lines = [
        f"(define (domain {name})",
        requirements,
        f"  (:types {_types_pddl(schema.registry)})",
        "  (:predicates",
    ]
    for pred in schema.predicates.values():
        lines.append(f"    {_typed_args(pred.name, pred.args)}")
    lines.append("  )")
    if has_numeric or has_costs:
        lines.append("  (:functions")
        for func in schema.functions.values():
            lines.append(f"    {_typed_args(func.name, func.args)}")
        if has_costs:
            lines.append("    (total-cost)")
        lines.append("  )")

    for action in schema.actions.values():
        lines.append(_action_pddl(action))

    lines.append(")")
    return "\n".join(lines)


def _fmt_number(value: float) -> str:
    """Render a number without a trailing ``.0`` when it is integral.

    :param value: The number to format.
    :returns: ``"3"`` for ``3.0``, ``"2.5"`` for ``2.5``.
    """
    return str(int(value)) if float(value).is_integer() else str(value)


def _types_pddl(registry) -> str:
    """Render the ``(:types ...)`` body, grouping subtypes under supertypes.

    Types sharing a supertype are grouped as ``a b - super``; types with no
    declared supertype are listed bare. A flat registry yields a plain list,
    identical to the pre-hierarchy output.

    :param registry: The :class:`~lmdl.schema.PrimitiveRegistry` to render.
    :returns: The space-separated types body.
    """
    supertypes = registry.supertypes
    if not supertypes:
        return " ".join(registry.sorts)
    grouped: Dict[str, List[str]] = {}
    for sort in registry.sorts:
        parent = supertypes.get(sort)
        if parent is not None:
            grouped.setdefault(parent, []).append(sort)
    parts = [f"{' '.join(subs)} - {parent}" for parent, subs in grouped.items()]
    # A root type (no parent) still needs declaring, unless it was already
    # introduced as the supertype on the right of a group.
    emitted = set(grouped)
    bare = [s for s in registry.sorts if supertypes.get(s) is None and s not in emitted]
    if bare:
        parts.append(" ".join(bare))
    return " ".join(parts)


def _typed_args(name: str, params: List) -> str:
    """Render a predicate or action header with typed parameters.

    :param name: The predicate or action name.
    :param params: Objects with ``name``/``type`` attributes
        (:class:`~lmdl.schema.PredicateArg` or :class:`~lmdl.schema.ActionParam`).
    :returns: ``(name ?a - t ?b - t)``, or ``(name)`` for zero-arity.
    """
    if not params:
        return f"({name})"
    args = " ".join(f"?{p.name} - {p.type}" for p in params)
    return f"({name} {args})"


def _operand_pddl(operand) -> str:
    """Render a numeric operand: a constant, or a ``(func ?a)`` term.

    :param operand: A number or a lifted function term ``[name, *vars]``.
    :returns: The operand as PDDL text.
    """
    if isinstance(operand, (int, float)):
        return _fmt_number(operand)
    return _atom_pddl(operand)


def _num_condition_pddl(cond) -> str:
    """Render a numeric precondition as ``(op lhs rhs)``, e.g. ``(>= (fuel ?t) 10)``.

    :param cond: The :class:`~lmdl.schema.NumericCondition` to render.
    :returns: The comparison as PDDL text.
    """
    return f"({cond.op} {_atom_pddl(cond.lhs)} {_operand_pddl(cond.rhs)})"


def _num_effect_pddl(eff) -> str:
    """Render a numeric effect as ``(op lhs rhs)``, e.g. ``(decrease (fuel ?t) 5)``.

    :param eff: The :class:`~lmdl.schema.NumericEffect` to render.
    :returns: The assignment as PDDL text.
    """
    return f"({eff.op} {_atom_pddl(eff.lhs)} {_operand_pddl(eff.rhs)})"


def _cond_effect_pddl(ce) -> str:
    """Render a conditional effect as ``(when (and <cond>) (and <effect>))``.

    :param ce: The :class:`~lmdl.schema.CondEffect` to render.
    :returns: The ``(when ...)`` form as PDDL text.
    """
    cond = " ".join(_atom_pddl(t) for t in ce.when)
    adds = " ".join(_atom_pddl(t) for t in ce.add)
    dels = " ".join(f"(not {_atom_pddl(t)})" for t in ce.delete)
    effect = " ".join(filter(None, [adds, dels]))
    return f"(when (and {cond}) (and {effect}))"


def _atom_pddl(t: AtomTemplate) -> str:
    """Render an atom template ``[pred, v1, v2]`` as ``(pred ?v1 ?v2)``.

    :param t: The atom template.
    :returns: The atom as PDDL text.
    """
    if len(t) == 1:
        return f"({t[0]})"
    return f"({t[0]} {' '.join('?' + v for v in t[1:])})"


def _action_pddl(action: ActionSpec) -> str:
    """Render an action as a PDDL ``(:action ...)`` block.

    :param action: The action to compile.
    :returns: The action block as PDDL text.
    """
    params = " ".join(f"?{p.name} - {p.type}" for p in action.params)
    pos = " ".join(_atom_pddl(t) for t in action.pre)
    neg = " ".join(f"(not {_atom_pddl(t)})" for t in action.neg_pre)
    nums = " ".join(_num_condition_pddl(c) for c in action.num_pre)
    pre = " ".join(filter(None, [pos, neg, nums]))
    adds = " ".join(_atom_pddl(t) for t in action.add)
    dels = " ".join(f"(not {_atom_pddl(t)})" for t in action.delete)
    conds = " ".join(_cond_effect_pddl(ce) for ce in action.cond_effects)
    numeff = " ".join(_num_effect_pddl(e) for e in action.num_effects)
    cost = (
        f"(increase (total-cost) {_fmt_number(action.cost)})"
        if action.cost is not None
        else ""
    )
    eff = " ".join(filter(None, [adds, dels, conds, numeff, cost]))
    return (
        f"  (:action {action.name}\n"
        f"    :parameters ({params})\n"
        f"    :precondition (and {pre})\n"
        f"    :effect (and {eff})\n"
        f"  )"
    )


def build_problem(
    objects: Dict[str, str],
    init_atoms: Set[Atom],
    goal: List[Atom],
    problem_name: str = "problem",
    domain_name: str = "domain",
) -> str:
    """Generate a PDDL problem string from pre-computed objects and init atoms.

    :param objects: Object name -> sort (e.g. ``{"a": "block", "b": "block"}``).
    :param init_atoms: The union of grounded predicate atoms and sensed world
        atoms.
    :param goal: The goal conjunction as ground atoms.
    :param problem_name: The problem name written into the PDDL header.
    :param domain_name: The domain name referenced by ``(:domain ...)``.
    :returns: The complete ``(define (problem ...))`` text.
    """
    obj_decl = " ".join(f"{o} - {t}" for o, t in sorted(objects.items()))
    init_lines = "\n    ".join(
        f"({' '.join(str(x) for x in atom)})" for atom in sorted(init_atoms)
    )
    goal_pddl = " ".join(f"({' '.join(str(x) for x in atom)})" for atom in goal)

    return (
        f"(define (problem {problem_name})\n"
        f"  (:domain {domain_name})\n"
        f"  (:objects {obj_decl})\n"
        f"  (:init\n    {init_lines}\n  )\n"
        f"  (:goal (and {goal_pddl}))\n"
        f")"
    )


def build_problem_from_spec(spec: ProblemSpec, domain_name: str = "domain") -> str:
    """Generate a PDDL problem string from a canonical :class:`ProblemSpec`.

    :param spec: The problem instance to compile.
    :param domain_name: Fallback domain name; the spec's own ``domain`` field
        wins when set.
    :returns: The complete ``(define (problem ...))`` text.
    """
    return build_problem(
        objects=spec.objects,
        init_atoms=set(spec.init_atoms()),
        goal=list(spec.goal_atoms()),
        problem_name=spec.name,
        domain_name=spec.domain or domain_name,
    )


def minimal_problem(goal: List[Atom], domain_name: str) -> str:
    """Generate a minimal PDDL problem containing only the goal -- used for
    gap detection.

    :param goal: The goal conjunction as ground atoms.
    :param domain_name: The domain name referenced by ``(:domain ...)``.
    :returns: A problem with an empty init and the goal's objects declared
        as ``entity``.
    """
    obj_names = sorted({arg for atom in goal for arg in atom[1:]})
    obj_decl = " ".join(f"{o} - entity" for o in obj_names)
    goal_pddl = " ".join(f"({' '.join(str(x) for x in atom)})" for atom in goal)
    return (
        f"(define (problem gap-check)\n"
        f"  (:domain {domain_name})\n"
        f"  (:objects {obj_decl})\n"
        f"  (:init)\n"
        f"  (:goal (and {goal_pddl}))\n"
        f")"
    )


def domain_from_pddl(text: str) -> DomainSchema:
    """Parse a full PDDL domain into a base :class:`DomainSchema`.

    The inverse of :func:`build_domain`, up to what PDDL can express: PDDL
    carries no NL, so ``description`` and ``template`` fields come out empty
    (authors add them to the JSON by hand). Untyped STRIPS domains get the
    single sort ``"object"``; all names are lowercased.

    :param text: The full PDDL domain text.
    :returns: The domain's sorts, predicates, and actions.
    :raises ValueError: If the text is not a PDDL domain or a declaration
        is malformed.
    """
    if re.search(r"\(\s*define\s*\(\s*domain\b", text, re.IGNORECASE) is None:
        raise ValueError("no (define (domain ...)) found")
    types = domain_types_from_pddl(text)
    hierarchy = domain_type_hierarchy(text)
    actions: Dict[str, ActionSpec] = {}
    for block in _action_blocks(text):
        action = action_from_pddl(block)
        actions[action.name] = action
    return DomainSchema(
        registry=PrimitiveRegistry(
            sorts=types if types is not None else ["object"],
            supertypes=hierarchy,
        ),
        predicates=predicates_from_pddl(text),
        functions=functions_from_pddl(text),
        actions=actions,
    )


def _action_blocks(text: str) -> List[str]:
    """Extract every balanced ``(:action ...)`` block from a PDDL domain.

    :param text: The full PDDL domain text.
    :returns: The blocks in textual order.
    """
    return [
        text[m.start() : _close(text, m.start()) + 1]
        for m in re.finditer(r"\(\s*:action\b", text, re.IGNORECASE)
    ]


def parse_sexp(text: str) -> Sexp:
    """Parse the first s-expression in ``text`` into nested lists of tokens.

    PDDL comments (``;`` to end of line) are stripped first.

    :param text: Text starting at or before the expression's opening ``(``.
    :returns: The expression as nested lists of string tokens.
    :raises ValueError: If the text is empty or the parentheses are unbalanced.
    """
    clean = re.sub(r";[^\n]*", "", text)
    tokens = clean.replace("(", " ( ").replace(")", " ) ").split()
    if not tokens:
        raise ValueError("empty s-expression")
    node, _ = _read_sexp(tokens, 0)
    return node


def _read_sexp(tokens: List[str], i: int) -> Tuple[Sexp, int]:
    """Read one s-expression node from a token list.

    :param tokens: The full token list.
    :param i: The index to start reading at.
    :returns: The node and the index just past it.
    :raises ValueError: On unbalanced or stray parentheses.
    """
    if tokens[i] == "(":
        node = []
        i += 1
        while i < len(tokens) and tokens[i] != ")":
            child, i = _read_sexp(tokens, i)
            node.append(child)
        if i >= len(tokens):
            raise ValueError("unbalanced parentheses")
        return node, i + 1
    if tokens[i] == ")":
        raise ValueError("unexpected ')'")
    return tokens[i], i + 1


def extract_action_pddl(domain_text: str, action_name: str) -> Optional[str]:
    """Extract the ``(:action <name> ...)`` block from a PDDL domain string.

    Matching is case-insensitive (PDDL names are case-insensitive; e.g. APB's
    logistics domain spells actions LOAD-TRUCK).

    :param domain_text: The full PDDL domain text.
    :param action_name: The action to look for.
    :returns: The balanced action block, or ``None`` when absent.
    """
    m = re.search(
        r"\(\s*:action\s+" + re.escape(action_name) + r"\b",
        domain_text,
        re.IGNORECASE,
    )
    if m is None:
        return None
    return domain_text[m.start() : _close(domain_text, m.start()) + 1]


def domain_types_from_pddl(domain_text: str) -> Optional[List[str]]:
    """Extract the sorts declared in a PDDL domain's ``(:types ...)`` block.

    :param domain_text: The full PDDL domain text.
    :returns: The declared type names (supertypes included), or ``None`` when
        the domain is untyped.
    """
    m = re.search(r"\(\s*:types\b", domain_text, re.IGNORECASE)
    if m is None:
        return None
    sexp = parse_sexp(domain_text[m.start() :])
    # Flat token list; '-' introduces a supertype, which is also a valid sort.
    return [t.lower() for t in sexp[1:] if isinstance(t, str) and t != "-"]


def domain_type_hierarchy(domain_text: str) -> Dict[str, str]:
    """Extract the ``subtype -> immediate supertype`` map from ``(:types ...)``.

    PDDL groups subtypes before ``- supertype``: ``truck airplane - vehicle``
    means both map to ``vehicle``. Bare types with no ``- supertype`` (and the
    implicit ``object`` root) have no entry.

    :param domain_text: The full PDDL domain text.
    :returns: The subtype-to-supertype map (empty when untyped or flat).
    """
    m = re.search(r"\(\s*:types\b", domain_text, re.IGNORECASE)
    if m is None:
        return {}
    tokens = [t for t in parse_sexp(domain_text[m.start() :])[1:] if isinstance(t, str)]
    hierarchy: Dict[str, str] = {}
    pending: List[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == "-":
            supertype = tokens[i + 1].lower()
            for sub in pending:
                hierarchy[sub] = supertype
            pending = []
            i += 2
        else:
            pending.append(tokens[i].lower())
            i += 1
    return hierarchy


def action_from_pddl(text: str) -> ActionSpec:
    """Parse a single ``(:action ...)`` block into an :class:`ActionSpec`.

    Handles the notational variation in benchmark files: untyped parameters,
    shared type suffixes (``?from ?to - room``), and a bare atom precondition
    without ``(and ...)``. Names are lowercased.

    :param text: Text containing a ``(:action ...)`` block (leading prose is
        skipped).
    :returns: The parsed action.
    :raises ValueError: If no block is found, the block is malformed, or it
        uses non-STRIPS features (negative or nested preconditions).
    """
    m = re.search(r"\(\s*:action\b", text, re.IGNORECASE)
    if m is None:
        raise ValueError("no (:action ...) block found")
    sexp = parse_sexp(text[m.start() :])

    if len(sexp) < 2 or not isinstance(sexp[1], str):
        raise ValueError("(:action ...) is missing an action name")
    name = sexp[1].lower()

    sections = {}
    i = 2
    while i < len(sexp):
        key = sexp[i]
        if not isinstance(key, str) or not key.startswith(":"):
            raise ValueError(f"expected a :keyword in action body, got {key!r}")
        if i + 1 >= len(sexp):
            raise ValueError(f"{key} has no value")
        sections[key.lower()] = sexp[i + 1]
        i += 2

    params = [
        {"name": n, "type": t}
        for n, t in _typed_var_list(sections.get(":parameters", []), ":parameters")
    ]
    pre, neg_pre = _condition_atoms(sections.get(":precondition"), ":precondition")
    add, delete = _effect_atoms(sections.get(":effect"))
    cond_effects = _cond_effects_from_pddl(sections.get(":effect"))
    num_pre = _num_conditions(sections.get(":precondition"))
    num_effects = _num_effects(sections.get(":effect"))
    cost = _effect_cost(sections.get(":effect"))
    return ActionSpec(
        name=name,
        params=params,
        pre=pre,
        neg_pre=neg_pre,
        add=add,
        delete=delete,
        cond_effects=cond_effects,
        num_pre=num_pre,
        num_effects=num_effects,
        cost=cost,
    )


def predicates_from_pddl(text: str) -> Dict[str, PredicateSpec]:
    """Parse a ``(:predicates ...)`` block into ``{name: PredicateSpec}``.

    The result has the same shape as ``DomainSchema.predicates``; untyped
    arguments get the type ``"object"``.

    :param text: Text containing a ``(:predicates ...)`` block.
    :returns: The declared predicates, keyed by lowercased name.
    :raises ValueError: If no block is found or a declaration is malformed.
    """
    m = re.search(r"\(\s*:predicates\b", text, re.IGNORECASE)
    if m is None:
        raise ValueError("no (:predicates ...) block found")
    sexp = parse_sexp(text[m.start() :])

    out: Dict[str, PredicateSpec] = {}
    for decl in sexp[1:]:
        if isinstance(decl, str):
            raise ValueError(f"unexpected token {decl!r} in (:predicates ...)")
        if not decl or not isinstance(decl[0], str):
            raise ValueError("predicate declaration is missing a name")
        name = decl[0].lower()
        args = _typed_var_list(decl[1:], f"predicate {name}")
        out[name] = PredicateSpec(
            name=name,
            args=[{"name": n, "type": t} for n, t in args],
        )
    return out


def _typed_var_list(tokens: Sexp, where: str) -> List[Tuple[str, str]]:
    """Parse a PDDL typed variable list into ``(name, type)`` pairs.

    ``?a ?b - t1 ?c`` yields ``[(a, t1), (b, t1), (c, object)]``.

    :param tokens: The list's tokens (already inside the parentheses).
    :param where: The enclosing construct, for error messages.
    :returns: The ``(name, type)`` pairs, names without the ``?`` sigil.
    :raises ValueError: On stray tokens, nesting, or a dangling ``-``.
    """
    if isinstance(tokens, str):
        raise ValueError(f"{where}: expected a parenthesized list")
    pairs: List[Tuple[str, str]] = []
    pending: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not isinstance(tok, str):
            raise ValueError(f"{where}: unexpected nested list in variable list")
        if tok == "-":
            if i + 1 >= len(tokens) or not isinstance(tokens[i + 1], str):
                raise ValueError(f"{where}: dangling '-' with no type")
            pairs.extend((v, tokens[i + 1].lower()) for v in pending)
            pending = []
            i += 2
        else:
            if not tok.startswith("?"):
                raise ValueError(
                    f"{where}: expected a variable starting with '?', got {tok!r}"
                )
            pending.append(tok[1:].lower())
            i += 1
    pairs.extend((v, "object") for v in pending)
    return pairs


def _is_and(node: Sexp) -> bool:
    """Whether a parsed s-expression is an ``(and ...)`` form.

    :param node: The node to test.
    :returns: True when the node's head token is ``and`` (case-insensitive).
    """
    return bool(node) and isinstance(node[0], str) and node[0].lower() == "and"


def _atom_from_sexp(node: Sexp, where: str) -> List[str]:
    """Convert a parsed s-expression into an atom template.

    :param node: The node to convert.
    :param where: The enclosing construct, for error messages.
    :returns: The template as ``[predicate, *variables]``, lowercased and
        with ``?`` sigils stripped.
    :raises ValueError: If the node is not a flat named atom.
    """
    if isinstance(node, str):
        raise ValueError(f"{where}: expected a parenthesized atom, got {node!r}")
    if not node or not isinstance(node[0], str):
        raise ValueError(f"{where}: atom is missing a predicate name")
    for arg in node[1:]:
        if not isinstance(arg, str):
            raise ValueError(f"{where}: nested expression inside atom {node[0]!r}")
    return [node[0].lower()] + [a.lstrip("?").lower() for a in node[1:]]


def _condition_atoms(
    node: Optional[Sexp], where: str
) -> Tuple[List[List[str]], List[List[str]]]:
    """Flatten a precondition into positive and negative atom templates.

    :param node: The precondition expression: an ``(and ...)`` form, a bare
        atom, a ``(not atom)``, or ``None`` when the section is absent.
    :param where: The enclosing construct, for error messages.
    :returns: The ``(positive, negative)`` atom templates. Negative atoms come
        from ``(not ...)`` (PDDL ``:negative-preconditions``).
    :raises ValueError: On unsupported connectives (``or``, ``when``, ...) or a
        malformed ``(not ...)``.
    """
    if node is None:
        return [], []
    if isinstance(node, str):
        raise ValueError(f"{where}: expected a parenthesized expression")
    children = node[1:] if _is_and(node) else [node]
    pos, neg = [], []
    for child in children:
        head = child[0].lower() if (not isinstance(child, str) and child) else ""
        if head in _COMPARISON_OPS:
            continue  # numeric comparison; handled by _num_conditions
        if head == "not":
            if len(child) != 2:
                raise ValueError(f"{where}: malformed (not ...)")
            neg.append(_atom_from_sexp(child[1], where))
            continue
        atom = _atom_from_sexp(child, where)
        if atom[0] in ("or", "when", "forall", "exists"):
            raise ValueError(f"{where}: {atom[0]!r} is not supported")
        pos.append(atom)
    return pos, neg


_COMPARISON_OPS = {">=", "<=", ">", "<", "="}


def _parse_operand(node: Sexp) -> "Union[float, List[str]]":
    """Parse a numeric operand: a literal number or a ``(func ?a)`` term.

    :param node: The operand s-expression.
    :returns: The constant as a float, or the function term as ``[name, *args]``.
    :raises ValueError: If a bare token is not a number.
    """
    if isinstance(node, str):
        try:
            return float(node)
        except ValueError:
            raise ValueError(f"numeric operand: expected a number, got {node!r}")
    return _atom_from_sexp(node, "numeric operand")


def _num_conditions(node: Optional[Sexp]) -> List[dict]:
    """Extract numeric comparisons ``(op (func ?a) rhs)`` from a precondition.

    :param node: The action's ``:precondition`` expression.
    :returns: One ``{"op", "lhs", "rhs"}`` dict per comparison.
    """
    if node is None or isinstance(node, str):
        return []
    children = node[1:] if _is_and(node) else [node]
    out: List[dict] = []
    for child in children:
        head = child[0].lower() if (not isinstance(child, str) and child) else ""
        if head not in _COMPARISON_OPS:
            continue
        if len(child) != 3:
            raise ValueError(f":precondition: malformed comparison {head!r}")
        out.append(
            {
                "op": head,
                "lhs": _atom_from_sexp(child[1], "numeric precondition"),
                "rhs": _parse_operand(child[2]),
            }
        )
    return out


def _num_effects(node: Optional[Sexp]) -> List[dict]:
    """Extract numeric effects ``(op (func ?a) rhs)`` from an effect.

    The ``(increase (total-cost) n)`` form is skipped -- it is an action cost,
    parsed by :func:`_effect_cost`, not a general numeric effect.

    :param node: The action's ``:effect`` expression.
    :returns: One ``{"op", "lhs", "rhs"}`` dict per numeric effect.
    """
    if node is None or isinstance(node, str):
        return []
    children = node[1:] if _is_and(node) else [node]
    out: List[dict] = []
    for child in children:
        head = child[0].lower() if (not isinstance(child, str) and child) else ""
        if head not in _NUMERIC_EFFECT_OPS:
            continue
        lhs = child[1]
        if isinstance(lhs, list) and lhs and str(lhs[0]).lower() == "total-cost":
            continue  # action cost, not a general numeric effect
        if len(child) != 3:
            raise ValueError(f":effect: malformed numeric effect {head!r}")
        out.append(
            {
                "op": head,
                "lhs": _atom_from_sexp(lhs, "numeric effect"),
                "rhs": _parse_operand(child[2]),
            }
        )
    return out


def functions_from_pddl(text: str) -> Dict[str, FunctionSpec]:
    """Parse a ``(:functions ...)`` block into ``{name: FunctionSpec}``.

    The implicit ``total-cost`` function and ``- number`` type annotations are
    skipped; ``total-cost`` is modelled as an action cost, not a fluent.

    :param text: Text containing a ``(:functions ...)`` block.
    :returns: The declared functions keyed by lowercased name (empty when the
        block is absent).
    """
    m = re.search(r"\(\s*:functions\b", text, re.IGNORECASE)
    if m is None:
        return {}
    sexp = parse_sexp(text[m.start() :])
    out: Dict[str, FunctionSpec] = {}
    for decl in sexp[1:]:
        if isinstance(decl, str):
            continue  # a `- number` type annotation between declarations
        if not decl or not isinstance(decl[0], str):
            raise ValueError("function declaration is missing a name")
        name = decl[0].lower()
        if name == "total-cost":
            continue
        args = _typed_var_list(decl[1:], f"function {name}")
        out[name] = FunctionSpec(
            name=name, args=[{"name": n, "type": t} for n, t in args]
        )
    return out


def _effect_atoms(node: Optional[Sexp]) -> Tuple[List[List[str]], List[List[str]]]:
    """Split an effect into add and delete atom templates.

    :param node: The effect expression: an ``(and ...)`` form, a bare atom or
        ``(not ...)``, or ``None`` when the section is absent.
    :returns: The ``(add, delete)`` atom templates.
    :raises ValueError: On a malformed ``(not ...)`` or nested expression.
    """
    if node is None:
        return [], []
    if isinstance(node, str):
        raise ValueError(":effect: expected a parenthesized expression")
    children = node[1:] if _is_and(node) else [node]
    add, delete = [], []
    for child in children:
        head = child[0].lower() if (not isinstance(child, str) and child) else ""
        if head in _NUMERIC_EFFECT_OPS or head == "when":
            continue  # numeric / conditional effects are handled separately
        if head == "not":
            if len(child) != 2:
                raise ValueError(":effect: malformed (not ...)")
            delete.append(_atom_from_sexp(child[1], ":effect"))
        else:
            add.append(_atom_from_sexp(child, ":effect"))
    return add, delete


_NUMERIC_EFFECT_OPS = {"increase", "decrease", "assign", "scale-up", "scale-down"}


def _cond_effects_from_pddl(node: Optional[Sexp]) -> List[dict]:
    """Extract ``(when (and cond) (and effect))`` conditional effects.

    :param node: The action's ``:effect`` expression.
    :returns: One ``{"when", "add", "delete"}`` dict per conditional effect.
    :raises ValueError: On a malformed ``(when ...)`` or a negated condition
        (only positive ``when`` conditions are supported).
    """
    if node is None or isinstance(node, str):
        return []
    children = node[1:] if _is_and(node) else [node]
    out: List[dict] = []
    for child in children:
        head = child[0].lower() if (not isinstance(child, str) and child) else ""
        if head != "when":
            continue
        if len(child) != 3:
            raise ValueError(":effect: malformed (when ...)")
        cond_pos, cond_neg = _condition_atoms(child[1], ":effect (when ...)")
        if cond_neg:
            raise ValueError(":effect (when ...): negated conditions unsupported")
        add, delete = _effect_atoms(child[2])
        out.append({"when": cond_pos, "add": add, "delete": delete})
    return out


def _effect_cost(node: Optional[Sexp]) -> Optional[float]:
    """Extract an action's ``(increase (total-cost) n)`` contribution, if any.

    :param node: The action's ``:effect`` expression.
    :returns: The cost increment, or ``None`` when the action declares no cost.
    """
    if node is None or isinstance(node, str):
        return None
    children = node[1:] if _is_and(node) else [node]
    for child in children:
        if (
            not isinstance(child, str)
            and len(child) == 3
            and isinstance(child[0], str)
            and child[0].lower() == "increase"
            and isinstance(child[1], list)
            and child[1]
            and str(child[1][0]).lower() == "total-cost"
        ):
            try:
                return float(child[2])
            except (TypeError, ValueError):
                return None
    return None


_PDDL_KEYWORDS = {
    "define",
    "domain",
    "problem",
    "and",
    "or",
    "not",
    "when",
    "forall",
    "exists",
    "objects",
    "init",
    "goal",
    "requirements",
    "types",
    "predicates",
    "action",
    "parameters",
    "precondition",
    "effect",
}


def load_problem(path: Path) -> ProblemSpec:
    """Load an external PDDL problem file into a canonical :class:`ProblemSpec`.

    :param path: Path to the PDDL problem file.
    :returns: The ingested problem instance.
    """
    return problem_from_pddl(path.read_text())


def problem_from_pddl(text: str) -> ProblemSpec:
    """Parse PDDL problem text into a :class:`ProblemSpec`.

    :param text: The full PDDL problem text.
    :returns: The ingested problem instance; untyped objects get the sort
        ``"object"``.
    """
    return ProblemSpec(
        name=_parse_problem_name(text),
        domain=_parse_domain_name(text),
        objects=_parse_objects(text),
        init=[list(a) for a in _parse_section_atoms(text, "init")],
        goal=[list(a) for a in _parse_section_atoms(text, "goal")],
    )


def _parse_problem_name(text: str) -> str:
    """Extract the problem name from a PDDL problem header.

    :param text: The full PDDL problem text.
    :returns: The declared name, or ``"unknown"`` when absent.
    """
    m = re.search(r"\(\s*define\s+\(\s*problem\s+([^\s)]+)", text, re.IGNORECASE)
    return m.group(1) if m else "unknown"


def _parse_domain_name(text: str) -> str:
    """Extract the referenced domain name from a PDDL problem.

    :param text: The full PDDL problem text.
    :returns: The declared domain name, or ``""`` when absent.
    """
    m = re.search(r"\(\s*:domain\s+([^\s)]+)", text, re.IGNORECASE)
    return m.group(1) if m else ""


def _parse_objects(text: str) -> Dict[str, str]:
    """Extract the ``(:objects ...)`` declarations from a PDDL problem.

    :param text: The full PDDL problem text.
    :returns: Object name -> sort; untyped objects get ``"object"``.
    """
    m = re.search(r":objects\b", text, re.IGNORECASE)
    if m is None:
        return {}
    block = _enclosing_block(text, m.start())
    inner = re.sub(r"^\(\s*:objects\s*", "", block.strip(), flags=re.IGNORECASE).rstrip(
        ")"
    )
    tokens = inner.split()
    objects: Dict[str, str] = {}
    pending: List[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == "-" and i + 1 < len(tokens):
            for name in pending:
                objects[name] = tokens[i + 1]
            pending = []
            i += 2
        else:
            pending.append(tokens[i])
            i += 1
    for name in pending:
        objects[name] = "object"
    return objects


def _parse_section_atoms(text: str, section: str) -> List[Atom]:
    """Extract the ground atoms of one problem section.

    :param text: The full PDDL problem text.
    :param section: The section keyword (``"init"`` or ``"goal"``).
    :returns: The section's ground atoms, or ``[]`` when absent.
    """
    m = re.search(r":" + re.escape(section) + r"\b", text, re.IGNORECASE)
    if m is None:
        return []
    block = _enclosing_block(text, m.start())
    return _extract_atoms(block)


def _extract_atoms(block: str) -> List[Atom]:
    """Recursively pull ground atoms from a PDDL expression, skipping keywords.

    PDDL section headers use a leading colon (`:init`, `:goal`); strip it
    before checking against the keyword set.

    :param block: The PDDL expression text to scan.
    :returns: All ground atoms found, in textual order.
    """
    atoms: List[Atom] = []
    i = 0
    while i < len(block):
        if block[i] == "(":
            j = _close(block, i)
            inner = block[i + 1 : j].strip()
            tokens = inner.split()
            if tokens:
                name = tokens[0].lower().lstrip(":")
                if name in _PDDL_KEYWORDS:
                    atoms.extend(_extract_atoms(inner))
                else:
                    atoms.append(tuple(tokens))
            i = j + 1
        else:
            i += 1
    return atoms


def _enclosing_block(text: str, keyword_pos: int) -> str:
    """Extract the balanced parenthesized block around a keyword.

    :param text: The full text.
    :param keyword_pos: An index inside the block, at or after its ``(``.
    :returns: The block from its opening ``(`` through its closing ``)``.
    """
    i = keyword_pos
    while i >= 0 and text[i] != "(":
        i -= 1
    return text[i : _close(text, i) + 1]


def _close(text: str, open_pos: int) -> int:
    """Find the index of the ``)`` matching an opening ``(``.

    :param text: The full text.
    :param open_pos: The index of the opening ``(``.
    :returns: The index of the matching ``)``, or the last index when
        unbalanced.
    """
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1
