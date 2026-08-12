"""
Domain-model repair benchmark: break a reference domain, score the fix.

This is the LLM-free core of the repair study. It has three jobs, all built
on the forward simulator (experiments.harness.simulate) so the *same* STRIPS
oracle that validates plans also decides whether an injected defect is real
and whether a repair is correct:

  1. Injection -- mutate a reference DomainSchema ``D*`` with ``k`` disjoint,
     type-valid, semantic defects to produce ``D_broken`` (:func:`inject`).
     Each defect is verified *behaviorally observable* (there is a state where
     ``D*`` and ``D_broken`` disagree); vacuous mutations are rejected and
     resampled, so every instance is guaranteed to be a live repair problem.

  2. Evidence/held-out problems -- the states witnessing the defects become
     the *evidence* shown to the model; other diverging problems become the
     disjoint *held-out* suite the repair is scored on, so a fix cannot
     overfit to the shown failures.

  3. Scoring -- a repair is compared to ``D*`` two ways
     (:func:`score_repair`, :func:`behavioral_equivalence`): a precision /
     recall / spurious-edit breakdown over atom loci (did it fix every defect,
     and did it touch anything it shouldn't have -- the collateral-damage
     signal), plus behavioral equivalence over the held-out suite as the
     format-fair gold standard.

Defects are semantic and type-valid in *both* PDDL and LMDL (a missing
precondition, a swapped argument, a moved effect), never malformed syntax, so
the benchmark measures repair reasoning rather than which format's parser is
stricter. Nothing here calls an LLM; the repair evaluators live in
experiments.harness.repair_eval.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from lmdl.schema import (
    ActionParam,
    ActionSpec,
    DomainSchema,
    PredicateArg,
    PredicateSpec,
    ProblemSpec,
)
from experiments.harness.simulate import State, _apply

# An atom locus: (action_name, slot, canonical atom tuple), where slot is one
# of "pre" | "add" | "delete". The whole domain is a set of these, so the
# defects are exactly the symmetric difference between two domains.
Locus = Tuple[str, str, Tuple[str, ...]]
# Slots the mutation operators may target. Kept to the positive/effect slots so
# seeded injection is stable; extend to add negative-precondition defects.
SLOTS = ("pre", "add", "delete")
# Every atom-bearing slot, for scoring and type-checking. Includes neg_pre so a
# repair that touches a negative precondition is scored, even though operators
# do not currently inject defects there.
_ATOM_SLOTS = ("pre", "neg_pre", "add", "delete")


@dataclass
class Defect:
    """One injected mutation, recorded for reporting and oracle localization.

    Scoring derives the ground-truth defect set from ``D*`` vs ``D_broken``
    directly (see :func:`score_repair`); this record exists so an experiment
    can optionally *tell* the model which action is broken (the
    repair-given-locus condition) and so results are auditable.
    """

    op: str
    action: str
    description: str
    loci: FrozenSet[Locus]


@dataclass
class RepairInstance:
    """A ready-to-run repair problem: a broken domain plus its scoring data."""

    reference: DomainSchema
    broken: DomainSchema
    defects: List[Defect]
    evidence: List[ProblemSpec] = field(default_factory=list)
    heldout: List[ProblemSpec] = field(default_factory=list)

    def broken_actions(self) -> List[str]:
        """The actions carrying an injected defect (oracle localization).

        :returns: The distinct action names that were mutated.
        """
        return sorted({d.action for d in self.defects})


@dataclass
class RepairScore:
    """Locus-level scoring of a repair against the reference domain."""

    n_true_defects: int  # atom loci where D_broken differs from D*
    n_model_changes: int  # atom loci the repair altered vs D_broken
    recall: float  # fraction of true defects correctly restored
    precision: float  # fraction of the repair's changes that were correct
    spurious_edits: int  # loci the repair touched that were NOT defects
    exact_match: bool  # repair reproduces D* atom-for-atom


# --------------------------------------------------------------------------
# Domain as a set of atom loci
# --------------------------------------------------------------------------


def atom_loci(schema: DomainSchema) -> FrozenSet[Locus]:
    """Represent a domain as its set of ``(action, slot, atom)`` loci.

    Order within a slot is irrelevant to STRIPS semantics, so a set is the
    canonical form; the difference of two such sets is exactly the set of
    atoms that were added or removed between them.

    :param schema: The domain to flatten.
    :returns: The frozenset of atom loci across every action's pre/add/delete.
    """
    out = set()
    for name, action in schema.actions.items():
        for slot in _ATOM_SLOTS:
            for atom in getattr(action, slot):
                out.add((name, slot, tuple(atom)))
    return frozenset(out)


def type_violations(schema: DomainSchema) -> FrozenSet[Tuple[str, ...]]:
    """Collect every sort/arity violation in a domain as stable descriptors.

    Each violation is keyed by ``(action, slot, atom, reason)`` so the sets of
    two domains can be compared directly. Some IPC domains (logistics) use a
    predicate polymorphically -- ``at`` on trucks, objects, and airplanes --
    which the sortless LMDL schema cannot express, so the *reference* itself
    carries violations. That is why injection compares against the reference's
    violations rather than demanding an empty set (see :func:`introduces_type_error`).

    :param schema: The domain to check.
    :returns: The set of violation descriptors (empty when fully well-sorted).
    """
    sorts = set(schema.registry.sorts)
    out = set()
    for name, action in schema.actions.items():
        params = {p.name: p.type for p in action.params}
        for p in action.params:
            if p.type not in sorts:
                out.add((name, "param", p.name, "unknown_sort"))
        for slot in _ATOM_SLOTS:
            for atom in getattr(action, slot):
                key = (name, slot, tuple(atom))
                pred = schema.predicates.get(atom[0])
                if pred is None:
                    out.add((*key, "unknown_pred"))
                    continue
                args = atom[1:]
                if len(pred.args) != len(args):
                    out.add((*key, "arity"))
                    continue
                for arg_spec, var in zip(pred.args, args):
                    if var not in params:
                        out.add((*key, f"unbound:{var}"))
                    elif not schema.registry.is_subtype(params[var], arg_spec.type):
                        out.add((*key, f"sort:{var}"))
    return frozenset(out)


def type_valid(schema: DomainSchema) -> Optional[str]:
    """Whether a domain is fully well-sorted, as a convenience over
    :func:`type_violations`.

    Note that polymorphic-predicate domains (logistics) are *not* fully
    well-sorted; use :func:`introduces_type_error` to test a mutation instead.

    :param schema: The domain to check.
    :returns: A representative violation string, or ``None`` when there are none.
    """
    violations = type_violations(schema)
    if not violations:
        return None
    v = sorted(violations)[0]
    return f"{v[0]}/{v[1]}: {v[2]} ({v[-1]})"


def introduces_type_error(reference: DomainSchema, mutated: DomainSchema) -> bool:
    """Whether a mutation adds a sort/arity violation the reference lacked.

    An injected defect must be type-valid *relative to the reference*: it may
    inherit the reference's polymorphic-predicate violations but must not
    create a new one, or schema validation could catch the defect on sort
    grounds and the benchmark would measure parsing rather than repair.

    :param reference: The correct domain ``D*``.
    :param mutated: The mutated domain.
    :returns: ``True`` if ``mutated`` has any violation not in ``reference``.
    """
    return bool(type_violations(mutated) - type_violations(reference))


# --------------------------------------------------------------------------
# Ground-action enumeration and divergence, over the forward simulator
# --------------------------------------------------------------------------


def _objects_by_sort(problem: ProblemSpec) -> Dict[str, List[str]]:
    """Group a problem's objects by sort.

    :param problem: The problem instance.
    :returns: Sort name -> object names of that sort.
    """
    by_sort: Dict[str, List[str]] = {}
    for obj, sort in problem.objects.items():
        by_sort.setdefault(sort, []).append(obj)
    return by_sort


def ground_actions(
    schema: DomainSchema,
    problem: ProblemSpec,
    rng: random.Random,
    cap: int = 2048,
    only: Optional[str] = None,
) -> List[Tuple[str, Dict[str, str]]]:
    """Enumerate ground actions applicable-by-signature over the problem.

    Parameters bind to objects of matching sort, falling back to *all* objects
    for any sort the problem doesn't declare -- the adapted IPC instances are
    often untyped STRIPS (every object is ``object``) while the LMDL schema is
    typed, so exact sort matching would bind nothing. Over-generation is safe:
    the forward simulator filters groundings by precondition, so a nonsensical
    binding simply never applies and never witnesses a false divergence. The
    cross product can be large (logistics), so the result is capped by sampling.

    :param schema: The domain supplying action signatures.
    :param problem: The problem supplying objects.
    :param rng: Randomness for sampling when capped.
    :param cap: Maximum number of ground actions to return.
    :param only: If given, restrict to this action name.
    :returns: ``(action_name, bindings)`` pairs, at most ``cap`` of them.
    """
    by_sort = _objects_by_sort(problem)
    all_objects = list(problem.objects)

    def candidates(ptype: str) -> List[str]:
        """Objects that may fill a parameter of sort ``ptype``.

        Subtype-aware: an object's sort must be ``ptype`` or a subtype of it.
        Falls back to all objects when nothing matches, so untyped IPC
        instances (every object is ``object``) still ground against a typed
        schema.
        """
        matching = [
            o
            for sort, objs in by_sort.items()
            if schema.registry.is_subtype(sort, ptype)
            for o in objs
        ]
        return matching or all_objects

    grounded: List[Tuple[str, Dict[str, str]]] = []
    for name, action in schema.actions.items():
        if only is not None and name != only:
            continue
        choices = [candidates(p.type) for p in action.params]
        if any(len(c) == 0 for c in choices):
            continue
        combos = list(product(*choices)) if action.params else [()]
        for combo in combos:
            grounded.append((name, {p.name: o for p, o in zip(action.params, combo)}))
    if len(grounded) > cap:
        grounded = rng.sample(grounded, cap)
    return grounded


def reachable_states(
    schema: DomainSchema,
    problem: ProblemSpec,
    rng: random.Random,
    walks: int = 6,
    depth: int = 6,
) -> List[State]:
    """Sample states reachable from the initial state via random walks in a domain.

    Used to look past the initial state for defects that only manifest a few
    steps in (e.g. an effect bug on an action reachable only after others).

    :param schema: The domain whose transitions drive the walk.
    :param problem: The problem supplying the initial state and objects.
    :param rng: Randomness for action choice.
    :param walks: Number of independent walks from the initial state.
    :param depth: Maximum steps per walk.
    :returns: The initial state plus every state visited along the walks.
    """
    init = problem.init_atoms()
    seen = [init]
    for _ in range(walks):
        state = init
        for _ in range(depth):
            applicable = [
                (n, b)
                for n, b in ground_actions(schema, problem, rng)
                if _apply(schema, state, n, b) is not None
            ]
            if not applicable:
                break
            n, b = rng.choice(applicable)
            state = _apply(schema, state, n, b)  # type: ignore[assignment]
            seen.append(state)
    return seen


def _successor(schema: DomainSchema, state: State, name: str, b: Dict[str, str]):
    """Apply a ground action, returning ``None`` when its preconditions fail.

    :returns: The successor state, or ``None`` if inapplicable.
    """
    return _apply(schema, state, name, b)


def find_divergence(
    reference: DomainSchema,
    broken: DomainSchema,
    problem: ProblemSpec,
    rng: random.Random,
    only: Optional[str] = None,
    walks: int = 6,
    depth: int = 6,
) -> Optional[Tuple[str, Dict[str, str]]]:
    """Find a ground action on which the two domains behave differently.

    Divergence means, at some reachable state, the action is applicable in one
    domain but not the other, or both apply it but reach different successors.
    States are sampled by walking the *reference* domain.

    :param reference: The correct domain ``D*``.
    :param broken: The mutated domain.
    :param problem: The problem to search over.
    :param rng: Randomness for state and action sampling.
    :param only: If given, only witness divergence on this action (used to
        confirm a specific injected defect is observable).
    :param walks: Random walks used to sample reachable states.
    :param depth: Steps per walk.
    :returns: A witnessing ``(action, bindings)``, or ``None`` if none found.
    """
    for state in reachable_states(reference, problem, rng, walks, depth):
        for name, b in ground_actions(reference, problem, rng, only=only):
            if _successor(reference, state, name, b) != _successor(
                broken, state, name, b
            ):
                return (name, b)
    return None


def problem_diverges(
    reference: DomainSchema,
    broken: DomainSchema,
    problem: ProblemSpec,
    rng: random.Random,
    walks: int = 6,
    depth: int = 6,
) -> bool:
    """Whether the two domains differ behaviorally anywhere on a problem.

    :returns: ``True`` when some reachable ground action diverges.
    """
    return (
        find_divergence(reference, broken, problem, rng, None, walks, depth) is not None
    )


# --------------------------------------------------------------------------
# Mutation operators -- each returns a Defect after mutating ``schema`` in place
# --------------------------------------------------------------------------


def _params(action: ActionSpec) -> Dict[str, str]:
    """The action's parameter-name -> sort map."""
    return {p.name: p.type for p in action.params}


def _pick_action(
    schema: DomainSchema, avoid: FrozenSet[str], rng: random.Random
) -> Optional[str]:
    """Pick a mutable action name not already used, keeping defects disjoint.

    :returns: An action name, or ``None`` when all are taken.
    """
    candidates = [n for n in schema.actions if n not in avoid]
    return rng.choice(candidates) if candidates else None


def op_drop_atom(
    schema: DomainSchema, avoid: FrozenSet[str], rng: random.Random
) -> Optional[Defect]:
    """Remove one atom from an action's pre/add/delete (a missing constraint).

    :returns: The defect, or ``None`` if no suitable action/atom exists.
    """
    for name in _shuffled([n for n in schema.actions if n not in avoid], rng):
        action = schema.actions[name]
        slots = [s for s in SLOTS if getattr(action, s)]
        if not slots:
            continue
        slot = rng.choice(slots)
        atoms = getattr(action, slot)
        idx = rng.randrange(len(atoms))
        removed = tuple(atoms.pop(idx))
        return Defect(
            op="drop_atom",
            action=name,
            description=f"dropped {slot} atom {removed} from {name}",
            loci=frozenset({(name, slot, removed)}),
        )
    return None


def op_add_spurious(
    schema: DomainSchema, avoid: FrozenSet[str], rng: random.Random
) -> Optional[Defect]:
    """Add a type-valid but wrong atom to an action (an extra constraint/effect).

    :returns: The defect, or ``None`` if no well-sorted atom can be built.
    """
    for name in _shuffled([n for n in schema.actions if n not in avoid], rng):
        action = schema.actions[name]
        params = _params(action)
        slot = rng.choice(SLOTS)
        present = {tuple(a) for a in getattr(action, slot)}
        for pred_name in _shuffled(list(schema.predicates), rng):
            pred = schema.predicates[pred_name]
            binding = _sorted_binding(pred, params, rng)
            if binding is None:
                continue
            atom = (pred_name, *binding)
            if atom in present:
                continue
            getattr(action, slot).append(list(atom))
            return Defect(
                op="add_spurious",
                action=name,
                description=f"added spurious {slot} atom {atom} to {name}",
                loci=frozenset({(name, slot, atom)}),
            )
    return None


def op_swap_args(
    schema: DomainSchema, avoid: FrozenSet[str], rng: random.Random
) -> Optional[Defect]:
    """Swap two arguments of a multi-arg atom (a binding error).

    :returns: The defect, or ``None`` if no swappable atom exists.
    """
    for name in _shuffled([n for n in schema.actions if n not in avoid], rng):
        action = schema.actions[name]
        params = _params(action)
        for slot in _shuffled(list(SLOTS), rng):
            atoms = getattr(action, slot)
            for idx in _shuffled(range(len(atoms)), rng):
                atom = atoms[idx]
                vars_ = atom[1:]
                pred = schema.predicates[atom[0]]
                pairs = [
                    (i, j)
                    for i in range(len(vars_))
                    for j in range(i + 1, len(vars_))
                    if vars_[i] != vars_[j]
                    and pred.args[i].type == params[vars_[j]]
                    and pred.args[j].type == params[vars_[i]]
                ]
                if not pairs:
                    continue
                i, j = rng.choice(pairs)
                before = tuple(atom)
                atom[1 + i], atom[1 + j] = atom[1 + j], atom[1 + i]
                after = tuple(atom)
                return Defect(
                    op="swap_args",
                    action=name,
                    description=f"swapped args in {slot} atom {before} -> {after}",
                    loci=frozenset({(name, slot, before), (name, slot, after)}),
                )
    return None


def op_substitute_pred(
    schema: DomainSchema, avoid: FrozenSet[str], rng: random.Random
) -> Optional[Defect]:
    """Replace an atom's predicate with another of matching argument sorts.

    :returns: The defect, or ``None`` if no type-compatible predicate exists.
    """
    for name in _shuffled([n for n in schema.actions if n not in avoid], rng):
        action = schema.actions[name]
        params = _params(action)
        for slot in _shuffled(list(SLOTS), rng):
            atoms = getattr(action, slot)
            for idx in _shuffled(range(len(atoms)), rng):
                atom = atoms[idx]
                vars_ = atom[1:]
                arg_sorts = [params[v] for v in vars_]
                alts = [
                    pn
                    for pn, pd in schema.predicates.items()
                    if pn != atom[0] and [a.type for a in pd.args] == arg_sorts
                ]
                if not alts:
                    continue
                before = tuple(atom)
                atom[0] = rng.choice(alts)
                after = tuple(atom)
                return Defect(
                    op="substitute_pred",
                    action=name,
                    description=f"substituted predicate in {slot} {before} -> {after}",
                    loci=frozenset({(name, slot, before), (name, slot, after)}),
                )
    return None


def op_move_effect(
    schema: DomainSchema, avoid: FrozenSet[str], rng: random.Random
) -> Optional[Defect]:
    """Move an effect atom between add and delete (a polarity error).

    :returns: The defect, or ``None`` if no action has a movable effect.
    """
    for name in _shuffled([n for n in schema.actions if n not in avoid], rng):
        action = schema.actions[name]
        pairs = [("add", "delete"), ("delete", "add")]
        rng.shuffle(pairs)
        for src, dst in pairs:
            atoms = getattr(action, src)
            if not atoms:
                continue
            idx = rng.randrange(len(atoms))
            atom = tuple(atoms.pop(idx))
            if list(atom) not in getattr(action, dst):
                getattr(action, dst).append(list(atom))
            return Defect(
                op="move_effect",
                action=name,
                description=f"moved effect {atom} from {src} to {dst} in {name}",
                loci=frozenset({(name, src, atom), (name, dst, atom)}),
            )
    return None


OPERATORS: Dict[
    str, Callable[[DomainSchema, FrozenSet[str], random.Random], Optional[Defect]]
] = {
    "drop_atom": op_drop_atom,
    "add_spurious": op_add_spurious,
    "swap_args": op_swap_args,
    "substitute_pred": op_substitute_pred,
    "move_effect": op_move_effect,
}


def _shuffled(seq: Sequence, rng: random.Random) -> List:
    """Return a shuffled copy of a sequence (leaves the original intact)."""
    items = list(seq)
    rng.shuffle(items)
    return items


def _sorted_binding(pred, params, rng) -> Optional[Tuple[str, ...]]:
    """Bind a predicate's args to action params of matching sort, if possible.

    :returns: A tuple of parameter names, or ``None`` when some argument sort
        has no matching parameter.
    """
    binding = []
    for arg in pred.args:
        options = [p for p, s in params.items() if s == arg.type]
        if not options:
            return None
        binding.append(rng.choice(options))
    return tuple(binding)


# --------------------------------------------------------------------------
# Injection: build a valid k-defect instance
# --------------------------------------------------------------------------


def pad_domain(
    schema: DomainSchema, n_distractors: int, rng: random.Random
) -> Tuple[DomainSchema, FrozenSet[str]]:
    """Enlarge a domain with inert distractor actions and predicates.

    Each distractor action flips its own fresh predicate and references *only*
    distractor predicates, so it is never applicable in a core problem (its
    precondition atom is absent from every core init state). The padding
    therefore leaves core witnessing and behavioral equivalence unchanged --
    it is pure "preserve me" load that scales the domain-model size the
    repairer must read and reproduce, isolating the input/output size effects
    from the repair itself. Inject with ``exclude_actions`` set to the returned
    names so defects stay in the core.

    :param schema: The core domain to pad.
    :param n_distractors: How many distractor actions (and predicate pairs) to
        add.
    :param rng: Randomness source (reserved; padding is currently determinate).
    :returns: ``(padded_schema, distractor_action_names)``.
    """
    padded = schema.model_copy(deep=True)
    sort = schema.registry.sorts[0] if schema.registry.sorts else "object"
    distractors = []
    for i in range(n_distractors):
        on, off = f"dstate_on_{i}", f"dstate_off_{i}"
        padded.predicates[on] = PredicateSpec(
            name=on,
            args=[PredicateArg(name="x", type=sort)],
            description=f"Distractor state {i} is set.",
        )
        padded.predicates[off] = PredicateSpec(
            name=off,
            args=[PredicateArg(name="x", type=sort)],
            description=f"Distractor state {i} is clear.",
        )
        name = f"distractor_{i}"
        padded.actions[name] = ActionSpec(
            name=name,
            params=[ActionParam(name="x", type=sort)],
            description=f"Set distractor state {i} for x.",
            pre=[[off, "x"]],
            add=[[on, "x"]],
            delete=[[off, "x"]],
        )
        distractors.append(name)
    return padded, frozenset(distractors)


def inject(
    reference: DomainSchema,
    problems: Sequence[ProblemSpec],
    n_defects: int,
    operators: Sequence[str],
    rng: random.Random,
    budget: int = 200,
    walks: int = 6,
    depth: int = 6,
    exclude_actions: FrozenSet[str] = frozenset(),
) -> RepairInstance:
    """Produce a valid ``n_defects``-defect repair instance.

    Defects are placed on distinct actions (so loci stay disjoint and the
    precision/recall scoring is well defined). Each attempt is accepted only
    when the domain stays type-valid and *every* defect is behaviorally
    observable on the problem set; vacuous mutations are rejected and
    resampled up to ``budget`` times. Witnessing problems become the evidence
    set, other diverging problems the held-out set.

    :param reference: The correct domain ``D*``.
    :param problems: Candidate problems for witnessing and held-out scoring.
    :param n_defects: How many defects to inject.
    :param operators: Which mutation operators to draw from (keys of
        :data:`OPERATORS`).
    :param rng: Randomness source (seed it for reproducible instances).
    :param budget: Maximum injection attempts before giving up.
    :param walks: Random walks per problem when witnessing divergence.
    :param depth: Steps per walk.
    :param exclude_actions: Actions defects may *not* target -- e.g. distractor
        actions added by :func:`pad_domain`, so the repair stays in the core
        while the padding is pure "preserve me" load.
    :returns: A ready-to-run :class:`RepairInstance`.
    :raises RuntimeError: If no valid instance is found within ``budget``.
    """
    ops = [OPERATORS[o] for o in operators]
    for _ in range(budget):
        broken = reference.model_copy(deep=True)
        used: FrozenSet[str] = frozenset(exclude_actions)
        defects: List[Defect] = []
        for _ in range(n_defects):
            op = rng.choice(ops)
            defect = op(broken, used, rng)
            if defect is None:
                break
            defects.append(defect)
            used = used | {defect.action}
        if len(defects) != n_defects:
            continue
        if introduces_type_error(reference, broken):
            continue

        # Every defect must be observable; collect the problems that witness one.
        evidence: List[ProblemSpec] = []
        ok = True
        for defect in defects:
            witness_problem = None
            for problem in problems:
                if find_divergence(
                    reference,
                    broken,
                    problem,
                    rng,
                    only=defect.action,
                    walks=walks,
                    depth=depth,
                ):
                    witness_problem = problem
                    break
            if witness_problem is None:
                ok = False
                break
            if witness_problem not in evidence:
                evidence.append(witness_problem)
        if not ok:
            continue

        heldout = [
            p
            for p in problems
            if p not in evidence
            and problem_diverges(reference, broken, p, rng, walks, depth)
        ]
        return RepairInstance(
            reference=reference,
            broken=broken,
            defects=defects,
            evidence=evidence,
            heldout=heldout,
        )
    raise RuntimeError(
        f"no valid {n_defects}-defect instance within {budget} attempts "
        f"(operators={list(operators)})"
    )


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def score_repair(
    reference: DomainSchema, broken: DomainSchema, repaired: DomainSchema
) -> RepairScore:
    """Score a repair at the atom-locus level against the reference.

    Precision / recall are computed over loci: the ground-truth defect set is
    the symmetric difference ``D* △ D_broken``; the model's changes are
    ``D_broken △ D_repaired``. Recall is the fraction of defects restored to
    ``D*``; precision the fraction of the model's changes that agree with
    ``D*``; spurious edits are changes at loci that were never broken (the
    collateral-damage / regeneration-drift signal).

    :param reference: The correct domain ``D*``.
    :param broken: The domain the model was asked to fix.
    :param repaired: The model's repaired domain.
    :returns: The locus-level score.
    """
    ref, brok, rep = atom_loci(reference), atom_loci(broken), atom_loci(repaired)
    true_defects = ref ^ brok
    model_changes = brok ^ rep

    # A missing atom (in ref, not broken) is restored iff it is now present;
    # a spurious atom (in broken, not ref) is restored iff it is now absent.
    restored = sum(1 for a in (ref - brok) if a in rep)
    restored += sum(1 for a in (brok - ref) if a not in rep)

    # A change is correct iff it moves that locus into agreement with ref.
    correct = sum(1 for a in (rep - brok) if a in ref)  # correct additions
    correct += sum(1 for a in (brok - rep) if a not in ref)  # correct removals

    return RepairScore(
        n_true_defects=len(true_defects),
        n_model_changes=len(model_changes),
        recall=restored / len(true_defects) if true_defects else 1.0,
        precision=correct / len(model_changes) if model_changes else 1.0,
        spurious_edits=len(model_changes - true_defects),
        exact_match=rep == ref,
    )


def behavioral_equivalence(
    reference: DomainSchema,
    repaired: DomainSchema,
    problems: Sequence[ProblemSpec],
    rng: random.Random,
    walks: int = 6,
    depth: int = 6,
) -> Tuple[bool, int]:
    """Test whether a repair behaves identically to the reference on a suite.

    This is the format-fair correctness gold standard: a textually different
    but semantically equivalent repair still passes. Its strength is bounded
    by the suite's discriminating power, so the number of checks is returned
    alongside the verdict as a coverage signal.

    :param reference: The correct domain ``D*``.
    :param repaired: The repaired domain to test.
    :param problems: The held-out suite to test over.
    :param rng: Randomness for state and action sampling.
    :param walks: Random walks per problem.
    :param depth: Steps per walk.
    :returns: ``(equivalent, n_checks)`` -- equivalence over the suite and how
        many ground-action comparisons backed that verdict.
    """
    checks = 0
    for problem in problems:
        for state in reachable_states(reference, problem, rng, walks, depth):
            for name, b in ground_actions(reference, problem, rng):
                checks += 1
                if _successor(reference, state, name, b) != _successor(
                    repaired, state, name, b
                ):
                    return (False, checks)
    return (True, checks)
