"""Negative-precondition support: schema channel, simulator, PDDL round-trip."""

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
    ProblemSpec,
    dumps_domain_schema,
    load_domain_schema,
)
from experiments.harness.simulate import simulate_plan


def _neg_domain() -> DomainSchema:
    """`enter(r)` requires the room to be clean and NOT already occupied."""
    reg = PrimitiveRegistry(sorts=["room"])
    return DomainSchema(
        registry=reg,
        predicates={
            "clean": PredicateSpec(
                name="clean", args=[PredicateArg(name="r", type="room")]
            ),
            "occupied": PredicateSpec(
                name="occupied", args=[PredicateArg(name="r", type="room")]
            ),
        },
        actions={
            "enter": ActionSpec(
                name="enter",
                params=[ActionParam(name="r", type="room")],
                pre=[["clean", "r"]],
                neg_pre=[["occupied", "r"]],
                add=[["occupied", "r"]],
                delete=[],
            )
        },
    )


def test_neg_pre_pddl_round_trip():
    schema = _neg_domain()
    pddl = build_domain(schema)
    assert ":negative-preconditions" in pddl
    assert "(not (occupied ?r))" in pddl

    back = domain_from_pddl(pddl)
    assert back.actions["enter"].pre == [["clean", "r"]]
    assert back.actions["enter"].neg_pre == [["occupied", "r"]]


def test_neg_pre_json_round_trip():
    schema = _neg_domain()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dom.lmdl.json"
        path.write_text(dumps_domain_schema(schema))
        loaded = load_domain_schema(path)
    assert loaded.actions["enter"].neg_pre == [["occupied", "r"]]


def test_negative_precondition_blocks_action():
    schema = _neg_domain()
    problem = ProblemSpec(
        name="p",
        objects={"r1": "room"},
        init=[["clean", "r1"], ["occupied", "r1"]],
        goal=[["occupied", "r1"]],
    )
    # `enter` should be blocked: the room is already occupied.
    ok, err = simulate_plan(
        schema, problem, [{"action": "enter", "bindings": {"r": "r1"}}]
    )
    assert not ok
    assert "not occupied(r1)" in err


def test_negative_precondition_allows_when_absent():
    schema = _neg_domain()
    problem = ProblemSpec(
        name="p",
        objects={"r1": "room"},
        init=[["clean", "r1"]],  # clean and not occupied
        goal=[["occupied", "r1"]],
    )
    ok, err = simulate_plan(
        schema, problem, [{"action": "enter", "bindings": {"r": "r1"}}]
    )
    assert ok, err


def test_strips_domains_have_empty_neg_pre(blocksworld_schema):
    assert all(a.neg_pre == [] for a in blocksworld_schema.actions.values())
    # ...and no neg-precondition metadata leaks into the compiled PDDL.
    assert ":negative-preconditions" not in build_domain(blocksworld_schema)
