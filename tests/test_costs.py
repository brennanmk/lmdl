"""Action-cost support: schema field, PDDL/JSON round-trips, and plan cost."""

import tempfile
from pathlib import Path

from lmdl.pddl import build_domain, domain_from_pddl
from lmdl.schema import (
    ActionParam,
    ActionSpec,
    DomainSchema,
    PredicateArg,
    PredicateSpec,
    PrimitiveRegistry,
    dumps_domain_schema,
    load_domain_schema,
)
from experiments.harness.simulate import plan_cost


def _costed_domain() -> DomainSchema:
    """A domain where `move` costs 3 and `wait` costs 1."""
    reg = PrimitiveRegistry(sorts=["loc"])
    at = PredicateSpec(name="at", args=[PredicateArg(name="l", type="loc")])
    return DomainSchema(
        registry=reg,
        predicates={"at": at},
        actions={
            "move": ActionSpec(
                name="move",
                params=[ActionParam(name="l", type="loc")],
                pre=[],
                add=[["at", "l"]],
                delete=[],
                cost=3,
            ),
            "wait": ActionSpec(
                name="wait", params=[], pre=[], add=[], delete=[], cost=1
            ),
        },
    )


def test_cost_pddl_round_trip():
    schema = _costed_domain()
    pddl = build_domain(schema)
    assert ":action-costs" in pddl
    assert "(total-cost)" in pddl
    assert "(increase (total-cost) 3)" in pddl

    back = domain_from_pddl(pddl)
    assert back.actions["move"].cost == 3
    assert back.actions["wait"].cost == 1
    # The cost effect is not mistaken for an add atom.
    assert back.actions["move"].add == [["at", "l"]]
    assert back.actions["wait"].add == []


def test_cost_json_round_trip():
    schema = _costed_domain()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dom.lmdl.json"
        path.write_text(dumps_domain_schema(schema))
        loaded = load_domain_schema(path)
    assert loaded.actions["move"].cost == 3
    assert loaded.actions["wait"].cost == 1


def test_costless_domain_unchanged(blocksworld_schema):
    # No costs declared -> no cost metadata leaks into PDDL or JSON.
    assert all(a.cost is None for a in blocksworld_schema.actions.values())
    pddl = build_domain(blocksworld_schema)
    assert ":action-costs" not in pddl
    assert "total-cost" not in pddl
    assert "cost" not in dumps_domain_schema(blocksworld_schema)


def test_plan_cost_sums_action_costs():
    schema = _costed_domain()
    plan = [
        {"action": "move", "bindings": {"l": "a"}},
        {"action": "wait", "bindings": {}},
        {"action": "move", "bindings": {"l": "b"}},
    ]
    assert plan_cost(schema, plan) == 7  # 3 + 1 + 3


def test_plan_cost_falls_back_to_length_for_strips(blocksworld_schema):
    plan = [
        {"action": "pick-up", "bindings": {"ob": "a"}},
        {"action": "put-down", "bindings": {"ob": "a"}},
    ]
    assert plan_cost(blocksworld_schema, plan) == 2.0  # unit cost per step
