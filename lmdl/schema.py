"""
The base LMDL planning schema: sorts, predicates, and actions.

This is the planning-layer core of LMDL. The pydantic models ignore unknown
JSON fields (``extra="ignore"``) and subclass cleanly, so richer domain
languages can extend them downstream. Domain profiles for the IPC benchmark
experiments use only this base schema.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field


class PrimitiveRegistry(BaseModel):
    """The object-sort table the planner and PDDL compiler use.

    ``sorts`` lists every sort; ``supertypes`` optionally records a type
    hierarchy as a ``subtype -> immediate supertype`` map (PDDL ``:typing``).
    A flat domain leaves ``supertypes`` empty, so existing profiles are
    unaffected. Subclasses may add further vocabulary.
    """

    model_config = ConfigDict(extra="ignore")
    sorts: List[str]
    supertypes: Dict[str, str] = Field(default_factory=dict)

    def is_subtype(self, sub: str, sup: str) -> bool:
        """Whether ``sub`` is ``sup`` or a (transitive) subtype of it.

        Every sort is a subtype of itself; a flat registry (no
        ``supertypes``) makes this exact-match only. Used to decide whether an
        object of one sort may fill a slot declared with another.

        :param sub: The candidate subtype (e.g. an object's sort).
        :param sup: The required supertype (e.g. a parameter's sort).
        :returns: ``True`` when ``sub`` is compatible with ``sup``.
        """
        seen = set()
        cur = sub
        while cur is not None and cur not in seen:
            if cur == sup:
                return True
            seen.add(cur)
            cur = self.supertypes.get(cur)
        return False


class PredicateArg(BaseModel):
    """A named, sorted argument slot of a predicate."""

    model_config = ConfigDict(extra="ignore")
    name: str
    type: str = "entity"


class PredicateSpec(BaseModel):
    """A predicate in the world-state schema.

    ``template`` is an NL sentence with ``{arg}`` placeholders, used to render
    ground atoms of this predicate as natural language (see lmdl.nl), e.g.
    ``"block {x} is on top of block {y}"``.
    """

    model_config = ConfigDict(extra="ignore")
    name: str
    args: List[PredicateArg]
    description: str = ""
    template: str = ""


# An atom template: [predicate_name, *param_var_names]
AtomTemplate = List[str]


class ActionParam(BaseModel):
    """A named, sorted parameter slot of an action."""

    model_config = ConfigDict(extra="ignore")
    name: str
    type: str = "entity"


class CondEffect(BaseModel):
    """A conditional effect: apply ``add``/``delete`` only ``when`` all its
    condition atoms hold in the pre-state (PDDL ``:conditional-effects``).
    """

    model_config = ConfigDict(extra="ignore")
    when: List[AtomTemplate] = Field(default_factory=list)
    add: List[AtomTemplate] = Field(default_factory=list)
    delete: List[AtomTemplate] = Field(default_factory=list)


class FunctionSpec(BaseModel):
    """A numeric state variable (PDDL ``:numeric-fluents`` ``(:functions ...)``).

    Like a predicate but numeric-valued; ``args`` are its typed argument slots.
    """

    model_config = ConfigDict(extra="ignore")
    name: str
    args: List[PredicateArg] = Field(default_factory=list)
    description: str = ""


# A function term ``[func_name, *vars]`` (lifted) or ``[func_name, *objects]``
# (ground); the numeric counterpart of an atom template / ground atom.
FunctionTerm = List[str]
# The right-hand side of a numeric comparison or assignment: a constant or a
# function term whose value is looked up in the numeric state.
NumericOperand = Union[float, FunctionTerm]


class NumericCondition(BaseModel):
    """A numeric precondition, e.g. ``(>= (fuel ?t) 10)``.

    ``lhs`` is a function term, ``op`` a comparison in
    ``>=, <=, >, <, =``, and ``rhs`` a constant or another function term.
    """

    model_config = ConfigDict(extra="ignore")
    op: str
    lhs: FunctionTerm
    rhs: NumericOperand


class NumericEffect(BaseModel):
    """A numeric effect, e.g. ``(decrease (fuel ?t) 5)``.

    ``op`` is one of ``assign, increase, decrease, scale-up, scale-down``;
    ``lhs`` the function term updated; ``rhs`` a constant or function term.
    """

    model_config = ConfigDict(extra="ignore")
    op: str
    lhs: FunctionTerm
    rhs: NumericOperand


class NumericInit(BaseModel):
    """A problem's initial numeric assignment, e.g. ``(= (fuel truck1) 50)``.

    ``func`` is a *ground* function term ``[name, *objects]``.
    """

    model_config = ConfigDict(extra="ignore")
    func: FunctionTerm
    value: float


class ActionSpec(BaseModel):
    """A planning-level action.

    ``cost`` is the action's contribution to plan cost (PDDL ``:action-costs``,
    compiled to ``(increase (total-cost) cost)``). ``None`` means the action
    declares no cost, so cost-unaware (pure STRIPS) domains are unchanged.
    ``neg_pre`` holds negative preconditions and ``cond_effects`` conditional
    effects; both default empty, so pure STRIPS actions are unaffected.
    """

    model_config = ConfigDict(extra="ignore")
    name: str
    params: List[ActionParam]
    description: str = ""
    pre: List[AtomTemplate] = Field(default_factory=list)
    neg_pre: List[AtomTemplate] = Field(default_factory=list)
    add: List[AtomTemplate] = Field(default_factory=list)
    delete: List[AtomTemplate] = Field(default_factory=list)
    cond_effects: List[CondEffect] = Field(default_factory=list)
    num_pre: List[NumericCondition] = Field(default_factory=list)
    num_effects: List[NumericEffect] = Field(default_factory=list)
    cost: Optional[float] = None


class DomainSchema(BaseModel):
    """Base domain description: sorts + predicates + actions.

    PDDL is generated from this at runtime; the schema is the single source
    of truth. Subclasses may extend the spec types with richer semantics.
    """

    model_config = ConfigDict(extra="ignore")
    registry: PrimitiveRegistry
    predicates: Dict[str, PredicateSpec] = Field(default_factory=dict)
    functions: Dict[str, FunctionSpec] = Field(default_factory=dict)
    actions: Dict[str, ActionSpec] = Field(default_factory=dict)

    def add_predicate(self, pred: PredicateSpec) -> None:
        """Register a predicate in the schema, keyed by its name.

        :param pred: The predicate to add; replaces any existing predicate
            with the same name.
        """
        self.predicates[pred.name] = pred

    def add_action(self, action: ActionSpec) -> None:
        """Register an action in the schema, keyed by its name.

        :param action: The action to add; replaces any existing action with
            the same name.
        """
        self.actions[action.name] = action


# A ground atom: [predicate_name, *object_names] -- the JSON-canonical
# counterpart of the tuple Atom used by the PDDL compiler and the simulator.
GroundAtom = List[str]


class ProblemSpec(BaseModel):
    """A problem instance: objects + initial state + goal.

    The problem-level counterpart of DomainSchema. JSON is the canonical form
    (``*.problem.lmdl.json``); PDDL problems are compiled from it via
    ``lmdl.pddl.build_problem_from_spec`` and external benchmark instances are
    ingested into it via ``lmdl.pddl.load_problem``.
    """

    model_config = ConfigDict(extra="ignore")
    name: str = "problem"
    domain: str = ""
    objects: Dict[str, str] = Field(default_factory=dict)  # object name -> sort
    init: List[GroundAtom] = Field(default_factory=list)
    init_num: List[NumericInit] = Field(default_factory=list)
    goal: List[GroundAtom] = Field(default_factory=list)

    def init_numeric(self) -> Dict[Tuple[str, ...], float]:
        """The initial numeric assignments as a ground-term -> value map.

        :returns: ``{(func, *objects): value}`` for the numeric simulator.
        """
        return {tuple(a.func): a.value for a in self.init_num}

    def init_atoms(self) -> FrozenSet[Tuple[str, ...]]:
        """The initial state as hashable tuple atoms (the simulator's State).

        :returns: The ``init`` atoms as a frozenset of
            ``(predicate, *objects)`` tuples.
        """
        return frozenset(tuple(a) for a in self.init)

    def goal_atoms(self) -> Tuple[Tuple[str, ...], ...]:
        """The goal conjunction as hashable tuple atoms.

        :returns: The ``goal`` atoms as a tuple of ``(predicate, *objects)``
            tuples, in declaration order.
        """
        return tuple(tuple(a) for a in self.goal)


def load_problem_spec(problem_path: Path) -> ProblemSpec:
    """Load a problem instance from a ``*.problem.lmdl.json`` file.

    :param problem_path: Path to the JSON problem file.
    :returns: The validated problem instance.
    """
    return ProblemSpec.model_validate_json(problem_path.read_text())


def save_problem_spec(spec: ProblemSpec, problem_path: Path) -> None:
    """Persist a problem instance to a ``*.problem.lmdl.json`` file.

    :param spec: The problem instance to write.
    :param problem_path: Destination path; overwritten if it exists.
    """
    problem_path.write_text(spec.model_dump_json(indent=2))


def domain_profile_json_schema() -> dict:
    """Generate the JSON Schema of the ``*.lmdl.json`` domain profile format.

    The file format is name-keyed: ``predicates`` and ``actions`` map each
    name to its spec, with the ``name`` living in the key rather than the
    value. The schema is derived from the live pydantic models, so it cannot
    drift from what :func:`load_domain_schema` accepts. Unknown fields are
    tolerated on load (richer dialects add their own), so the schema
    describes what base LMDL reads and writes, not an exhaustive whitelist.

    :returns: A JSON Schema (draft 2020-12) for domain profile files.
    """

    def _without_name(model_schema: dict) -> dict:
        """Drop the ``name`` property from a model's JSON Schema.

        The profile format keys specs by name, so the name lives in the JSON
        key rather than the value; this strips it (and its ``required`` entry)
        from the per-value schema.

        :param model_schema: The model's JSON Schema, mutated in place.
        :returns: The schema without its ``name`` property.
        """
        model_schema["properties"].pop("name")
        required = [r for r in model_schema.get("required", []) if r != "name"]
        if required:
            model_schema["required"] = required
        else:
            model_schema.pop("required", None)
        return model_schema

    pred = PredicateSpec.model_json_schema()
    func = FunctionSpec.model_json_schema()
    act = ActionSpec.model_json_schema()
    defs = {
        **pred.pop("$defs", {}),
        **func.pop("$defs", {}),
        **act.pop("$defs", {}),
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "LMDL domain profile",
        "type": "object",
        "properties": {
            "sorts": {"type": "array", "items": {"type": "string"}},
            "supertypes": {
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
            "predicates": {
                "type": "object",
                "additionalProperties": _without_name(pred),
            },
            "functions": {
                "type": "object",
                "additionalProperties": _without_name(func),
            },
            "actions": {
                "type": "object",
                "additionalProperties": _without_name(act),
            },
        },
        "$defs": defs,
    }


def load_domain_schema(domain_path: Path) -> DomainSchema:
    """Load a domain's base planning schema from a ``*.lmdl.json`` file.

    Fields beyond the base schema (e.g. extension-specific vocabulary) are
    silently ignored, so profiles authored for richer LMDL dialects still
    load as their base planning schema.

    :param domain_path: Path to the ``*.lmdl.json`` domain profile.
    :returns: The domain's sorts, predicates, and actions.
    """
    raw = json.loads(domain_path.read_text())
    registry = PrimitiveRegistry(
        sorts=list(raw.get("sorts", [])),
        supertypes=dict(raw.get("supertypes", {})),
    )
    predicates = {
        name: PredicateSpec.model_validate({"name": name, **spec})
        for name, spec in raw.get("predicates", {}).items()
    }
    functions = {
        name: FunctionSpec.model_validate({"name": name, **spec})
        for name, spec in raw.get("functions", {}).items()
    }
    actions = {
        name: ActionSpec.model_validate({"name": name, **spec})
        for name, spec in raw.get("actions", {}).items()
    }
    return DomainSchema(
        registry=registry,
        predicates=predicates,
        functions=functions,
        actions=actions,
    )


def dumps_domain_schema(schema: DomainSchema) -> str:
    """Serialize the base planning schema to canonical ``*.lmdl.json`` text.

    Only sorts, predicates, and actions are written; any extension-specific
    fields carried by subclassed specs are not round-tripped here.

    :param schema: The domain schema to serialize.
    :returns: The schema as indented JSON text.
    """
    preds = {
        name: {
            "args": [a.model_dump() for a in p.args],
            "description": p.description,
            "template": p.template,
        }
        for name, p in schema.predicates.items()
    }
    acts = {}
    for name, a in schema.actions.items():
        entry = {
            "params": [pp.model_dump() for pp in a.params],
            "description": a.description,
            "pre": a.pre,
            "add": a.add,
            "delete": a.delete,
        }
        if a.neg_pre:
            entry["neg_pre"] = a.neg_pre
        if a.cond_effects:
            entry["cond_effects"] = [ce.model_dump() for ce in a.cond_effects]
        if a.num_pre:
            entry["num_pre"] = [c.model_dump() for c in a.num_pre]
        if a.num_effects:
            entry["num_effects"] = [e.model_dump() for e in a.num_effects]
        if a.cost is not None:
            entry["cost"] = a.cost
        acts[name] = entry
    funcs = {
        name: {"args": [a.model_dump() for a in f.args], "description": f.description}
        for name, f in schema.functions.items()
    }
    payload = {
        "sorts": schema.registry.sorts,
        "supertypes": schema.registry.supertypes,
        "value_types": [],
        "primitives": {},
        "predicates": preds,
        "functions": funcs,
        "actions": acts,
    }
    return json.dumps(payload, indent=2)


def save_domain_schema(schema: DomainSchema, domain_path: Path) -> None:
    """Persist the base planning schema back to a ``*.lmdl.json`` file.

    :param schema: The domain schema to write.
    :param domain_path: Destination path; overwritten if it exists.
    """
    domain_path.write_text(dumps_domain_schema(schema))
