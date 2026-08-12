"""Conditional-effect support: schema channel, simulator, PDDL round-trip."""

import tempfile
from pathlib import Path

from lmdl.pddl import build_domain, domain_from_pddl
from lmdl.schema import (
    ActionParam,
    ActionSpec,
    CondEffect,
    DomainSchema,
    PredicateArg,
    PredicateSpec,
    PrimitiveRegistry,
    ProblemSpec,
    dumps_domain_schema,
    load_domain_schema,
)
from experiments.harness.simulate import simulate_plan


def _cond_domain() -> DomainSchema:
    """`enter(r)` marks the room visited; if it holds a trap, you also die."""
    reg = PrimitiveRegistry(sorts=["room"])
    return DomainSchema(
        registry=reg,
        predicates={
            "visited": PredicateSpec(
                name="visited", args=[PredicateArg(name="r", type="room")]
            ),
            "trap": PredicateSpec(
                name="trap", args=[PredicateArg(name="r", type="room")]
            ),
            "dead": PredicateSpec(name="dead", args=[]),
        },
        actions={
            "enter": ActionSpec(
                name="enter",
                params=[ActionParam(name="r", type="room")],
                pre=[],
                add=[["visited", "r"]],
                delete=[],
                cond_effects=[
                    CondEffect(when=[["trap", "r"]], add=[["dead"]], delete=[])
                ],
            )
        },
    )


def test_cond_effect_pddl_round_trip():
    schema = _cond_domain()
    pddl = build_domain(schema)
    assert ":conditional-effects" in pddl
    assert "(when (and (trap ?r)) (and (dead)))" in pddl

    back = domain_from_pddl(pddl)
    ce = back.actions["enter"].cond_effects
    assert len(ce) == 1
    assert ce[0].when == [["trap", "r"]]
    assert ce[0].add == [["dead"]]
    # The unconditional add is not swallowed by the conditional one.
    assert back.actions["enter"].add == [["visited", "r"]]


def test_cond_effect_json_round_trip():
    schema = _cond_domain()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dom.lmdl.json"
        path.write_text(dumps_domain_schema(schema))
        loaded = load_domain_schema(path)
    ce = loaded.actions["enter"].cond_effects
    assert len(ce) == 1 and ce[0].when == [["trap", "r"]] and ce[0].add == [["dead"]]


def test_cond_effect_fires_when_condition_holds():
    schema = _cond_domain()
    problem = ProblemSpec(
        name="p",
        objects={"r1": "room"},
        init=[["trap", "r1"]],
        goal=[["visited", "r1"], ["dead"]],
    )
    ok, err = simulate_plan(
        schema, problem, [{"action": "enter", "bindings": {"r": "r1"}}]
    )
    assert ok, err  # entering a trapped room both visits it and kills you


def test_cond_effect_dormant_when_condition_absent():
    schema = _cond_domain()
    problem = ProblemSpec(
        name="p",
        objects={"r1": "room"},
        init=[],  # no trap
        goal=[["dead"]],
    )
    ok, err = simulate_plan(
        schema, problem, [{"action": "enter", "bindings": {"r": "r1"}}]
    )
    assert not ok  # no trap => the conditional death effect never fires
    assert "dead" in err


def test_strips_domains_have_no_cond_effects(blocksworld_schema):
    assert all(a.cond_effects == [] for a in blocksworld_schema.actions.values())
    assert ":conditional-effects" not in build_domain(blocksworld_schema)
