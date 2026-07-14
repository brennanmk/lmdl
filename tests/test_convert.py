"""PDDL ⇄ LMDL conversion tests: domain_from_pddl and the lmdl-convert CLI."""

import json
from pathlib import Path

import pytest

from lmdl.convert import convert, main
from lmdl.pddl import build_domain, domain_from_pddl
from lmdl.schema import load_domain_schema

APB_DATA = Path(__file__).parent.parent / "experiments" / "autoplanbench" / "data"
DOMAINS = Path(__file__).parent.parent / "experiments" / "domains"

BW_DOMAIN_PDDL = APB_DATA / "blocksworld" / "domain.pddl"
BW_DOMAIN_LMDL = DOMAINS / "blocksworld" / "domain.lmdl.json"
BW_INSTANCE = APB_DATA / "blocksworld" / "adapted_instances" / "instance-0.pddl"
GRIPPER_DOMAIN_PDDL = APB_DATA / "gripper" / "domain.pddl"


def test_domain_from_pddl_blocksworld():
    schema = domain_from_pddl(BW_DOMAIN_PDDL.read_text())
    # untyped STRIPS domain -> single default sort
    assert schema.registry.sorts == ["object"]
    assert set(schema.predicates) == {"clear", "ontable", "handempty", "holding", "on"}
    assert set(schema.actions) == {"pick-up", "put-down", "stack", "unstack"}
    stack = schema.actions["stack"]
    assert [p.name for p in stack.params] == ["ob", "underob"]
    assert ["holding", "ob"] in stack.pre
    assert ["on", "ob", "underob"] in stack.add
    assert ["clear", "underob"] in stack.delete


def test_domain_from_pddl_typed_gripper():
    schema = domain_from_pddl(GRIPPER_DOMAIN_PDDL.read_text())
    assert set(schema.registry.sorts) == {"room", "object", "robot", "gripper"}
    at_robby = schema.predicates["at-robby"]
    assert [(a.name, a.type) for a in at_robby.args] == [("r", "robot"), ("x", "room")]


def test_domain_from_pddl_has_no_nl():
    schema = domain_from_pddl(BW_DOMAIN_PDDL.read_text())
    assert all(
        p.description == "" and p.template == "" for p in schema.predicates.values()
    )
    assert all(a.description == "" for a in schema.actions.values())


def test_domain_from_pddl_rejects_non_domain():
    with pytest.raises(ValueError):
        domain_from_pddl(BW_INSTANCE.read_text())


def test_domain_structural_round_trip(blocksworld_schema):
    """LMDL -> PDDL -> LMDL preserves the planning structure exactly."""
    back = domain_from_pddl(build_domain(blocksworld_schema, "blocksworld"))
    assert back.registry.sorts == blocksworld_schema.registry.sorts
    for name, pred in blocksworld_schema.predicates.items():
        assert [(a.name, a.type) for a in back.predicates[name].args] == [
            (a.name, a.type) for a in pred.args
        ]
    for name, action in blocksworld_schema.actions.items():
        got = back.actions[name]
        assert [(p.name, p.type) for p in got.params] == [
            (p.name, p.type) for p in action.params
        ]
        assert got.pre == action.pre
        assert got.add == action.add
        assert got.delete == action.delete


def test_convert_pddl_domain_to_lmdl(tmp_path):
    out = tmp_path / "bw.lmdl.json"
    main([str(BW_DOMAIN_PDDL), "-o", str(out)])
    schema = load_domain_schema(out)
    assert set(schema.actions) == {"pick-up", "put-down", "stack", "unstack"}


def test_convert_pddl_problem_to_lmdl():
    result = convert(BW_INSTANCE)
    payload = json.loads(result)
    assert payload["name"] == "bw-rand-4"
    assert ["handempty"] in payload["init"]


def test_convert_lmdl_domain_to_pddl():
    result = convert(BW_DOMAIN_LMDL, name="blocksworld")
    assert result.startswith("(define (domain blocksworld)")
    assert "(:action stack" in result
    assert "(:types block)" in result


def test_convert_lmdl_problem_to_pddl(tmp_path):
    spec_json = convert(BW_INSTANCE)  # pddl -> lmdl first
    src = tmp_path / "p.problem.lmdl.json"
    src.write_text(spec_json)
    result = convert(src)
    assert "(define (problem bw-rand-4)" in result
    assert "(handempty)" in result


def test_convert_rejects_garbage(tmp_path):
    src = tmp_path / "junk.txt"
    src.write_text("hello world")
    with pytest.raises(ValueError):
        convert(src)


def test_cli_exits_cleanly_on_bad_input(tmp_path, capsys):
    src = tmp_path / "junk.txt"
    src.write_text("hello world")
    with pytest.raises(SystemExit):
        main([str(src)])
