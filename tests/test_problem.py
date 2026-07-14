"""Problem representation tests: ProblemSpec round-trips (JSON, PDDL) and
template-driven NL rendering."""

from pathlib import Path

import pytest

from lmdl.nl import problem_nl, render_atom
from lmdl.pddl import build_problem_from_spec, load_problem, problem_from_pddl
from lmdl.schema import ProblemSpec, load_problem_spec, save_problem_spec

APB_DATA = Path(__file__).parent.parent / "experiments" / "autoplanbench" / "data"
BW_INSTANCE = APB_DATA / "blocksworld" / "adapted_instances" / "instance-0.pddl"
GRIPPER_INSTANCE = APB_DATA / "gripper" / "adapted_instances" / "instance-0.pddl"


@pytest.fixture()
def bw_spec():
    return ProblemSpec(
        name="bw3",
        domain="blocksworld",
        objects={"a": "block", "b": "block", "c": "block"},
        init=[
            ["ontable", "a"],
            ["ontable", "b"],
            ["on", "c", "a"],
            ["clear", "b"],
            ["clear", "c"],
            ["handempty"],
        ],
        goal=[["on", "a", "b"], ["on", "b", "c"]],
    )


def test_problem_from_pddl_captures_domain():
    spec = load_problem(BW_INSTANCE)
    assert spec.name == "bw-rand-4"
    assert spec.domain == "blocksworld-4ops"
    assert ["on", "object_3", "object_1"] in spec.init
    assert spec.goal == [["on", "object_1", "object_3"]]


def test_problem_from_pddl_typed_objects():
    spec = load_problem(GRIPPER_INSTANCE)
    assert spec.objects["robot_0"] == "robot"
    assert spec.objects["gripper_1"] == "gripper"
    assert spec.objects["object_4"] == "object"


def test_problem_from_pddl_untyped_objects_default():
    spec = load_problem(BW_INSTANCE)
    assert all(sort == "object" for sort in spec.objects.values())


def test_build_problem_from_spec(bw_spec):
    pddl = build_problem_from_spec(bw_spec)
    assert "(problem bw3)" in pddl
    assert "(:domain blocksworld)" in pddl  # spec.domain wins over the default
    assert "a - block" in pddl
    assert "(on c a)" in pddl
    assert "(handempty)" in pddl
    assert "(on a b)" in pddl


def test_pddl_round_trip(bw_spec):
    pddl = build_problem_from_spec(bw_spec)
    back = problem_from_pddl(pddl)
    assert back.name == bw_spec.name
    assert back.domain == bw_spec.domain
    assert back.objects == bw_spec.objects
    assert back.init_atoms() == bw_spec.init_atoms()
    assert set(back.goal_atoms()) == set(bw_spec.goal_atoms())


def test_json_round_trip(tmp_path, bw_spec):
    path = tmp_path / "bw3.problem.lmdl.json"
    save_problem_spec(bw_spec, path)
    back = load_problem_spec(path)
    assert back == bw_spec


def test_render_atom_uses_template(blocksworld_schema):
    assert (
        render_atom(("on", "a", "b"), blocksworld_schema)
        == "block a is on top of block b"
    )
    assert render_atom(("handempty",), blocksworld_schema) == "the hand is empty"


def test_render_atom_falls_back_symbolic(blocksworld_schema):
    # unknown predicate
    assert render_atom(("teleport", "a"), blocksworld_schema) == "teleport(a)"
    # arity mismatch keeps the symbolic form rather than a half-filled template
    assert render_atom(("on", "a"), blocksworld_schema) == "on(a)"


def test_render_atom_gripper_multiarg(gripper_schema):
    got = render_atom(("carry", "robot_0", "ball_1", "left"), gripper_schema)
    assert got == "robot robot_0 is carrying object ball_1 in gripper left"


def test_problem_nl_is_natural_language(blocksworld_schema, bw_spec):
    nl = problem_nl(bw_spec, blocksworld_schema)
    assert "block c is on top of block a" in nl
    assert "the hand is empty" in nl
    assert "block a is on top of block b" in nl
    # no symbolic atoms should leak through when templates cover every predicate
    assert "on(" not in nl
    assert "ontable(" not in nl


def test_problem_nl_groups_objects_by_sort(blocksworld_schema, bw_spec):
    nl = problem_nl(bw_spec, blocksworld_schema)
    assert "block: a, b, c" in nl
