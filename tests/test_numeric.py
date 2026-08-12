"""Numeric-fluent support: schema, PDDL/JSON round-trips, numeric simulation."""

import tempfile
from pathlib import Path

from lmdl.pddl import build_domain, domain_from_pddl, functions_from_pddl
from lmdl.schema import (
    ActionParam,
    ActionSpec,
    DomainSchema,
    FunctionSpec,
    NumericCondition,
    NumericEffect,
    NumericInit,
    PredicateArg,
    PredicateSpec,
    PrimitiveRegistry,
    ProblemSpec,
    dumps_domain_schema,
    load_domain_schema,
)
from experiments.harness.numeric import simulate_numeric_plan


def _fuel_domain() -> DomainSchema:
    """`drive(t)` needs fuel >= 10 and burns 10 units of it."""
    reg = PrimitiveRegistry(sorts=["truck", "loc"])
    return DomainSchema(
        registry=reg,
        predicates={
            "at": PredicateSpec(
                name="at",
                args=[
                    PredicateArg(name="t", type="truck"),
                    PredicateArg(name="l", type="loc"),
                ],
            ),
            "moved": PredicateSpec(
                name="moved", args=[PredicateArg(name="t", type="truck")]
            ),
        },
        functions={
            "fuel": FunctionSpec(
                name="fuel", args=[PredicateArg(name="t", type="truck")]
            )
        },
        actions={
            "drive": ActionSpec(
                name="drive",
                params=[ActionParam(name="t", type="truck")],
                pre=[],
                add=[["moved", "t"]],
                delete=[],
                num_pre=[NumericCondition(op=">=", lhs=["fuel", "t"], rhs=10)],
                num_effects=[NumericEffect(op="decrease", lhs=["fuel", "t"], rhs=10)],
            )
        },
    )


def _problem(fuel: float) -> ProblemSpec:
    return ProblemSpec(
        name="p",
        objects={"tr": "truck"},
        init=[],
        init_num=[NumericInit(func=["fuel", "tr"], value=fuel)],
        goal=[["moved", "tr"]],
    )


def test_numeric_pddl_round_trip():
    schema = _fuel_domain()
    pddl = build_domain(schema)
    assert ":numeric-fluents" in pddl
    assert "(fuel ?t - truck)" in pddl
    assert "(>= (fuel ?t) 10)" in pddl
    assert "(decrease (fuel ?t) 10)" in pddl

    back = domain_from_pddl(pddl)
    assert "fuel" in back.functions
    drive = back.actions["drive"]
    assert drive.num_pre[0].op == ">=" and drive.num_pre[0].lhs == ["fuel", "t"]
    assert drive.num_pre[0].rhs == 10
    assert drive.num_effects[0].op == "decrease"
    # The numeric effect is not mistaken for a propositional add atom.
    assert drive.add == [["moved", "t"]]


def test_functions_from_pddl_skips_total_cost():
    pddl = "(define (domain d) (:functions (fuel ?t) (total-cost) - number))"
    funcs = functions_from_pddl(pddl)
    assert set(funcs) == {"fuel"}  # total-cost is an action cost, not a fluent


def test_numeric_json_round_trip():
    schema = _fuel_domain()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dom.lmdl.json"
        path.write_text(dumps_domain_schema(schema))
        loaded = load_domain_schema(path)
    assert "fuel" in loaded.functions
    drive = loaded.actions["drive"]
    assert drive.num_pre[0].lhs == ["fuel", "t"]
    assert drive.num_effects[0].op == "decrease"


def test_numeric_precondition_gates_action():
    schema = _fuel_domain()
    # Enough fuel: the drive succeeds and reaches the goal.
    ok, err = simulate_numeric_plan(
        schema, _problem(15), [{"action": "drive", "bindings": {"t": "tr"}}]
    )
    assert ok, err
    # Not enough fuel: the numeric precondition blocks it.
    ok, err = simulate_numeric_plan(
        schema, _problem(5), [{"action": "drive", "bindings": {"t": "tr"}}]
    )
    assert not ok
    assert "numeric precondition" in err


def test_numeric_effect_depletes_fuel():
    schema = _fuel_domain()
    # 15 fuel allows one drive (burns 10) but not a second (needs 10, has 5).
    plan = [
        {"action": "drive", "bindings": {"t": "tr"}},
        {"action": "drive", "bindings": {"t": "tr"}},
    ]
    ok, err = simulate_numeric_plan(schema, _problem(15), plan)
    assert not ok
    assert "step 2" in err


def test_strips_domain_has_no_functions(blocksworld_schema):
    assert blocksworld_schema.functions == {}
    assert ":numeric-fluents" not in build_domain(blocksworld_schema)
