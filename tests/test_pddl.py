"""PDDL compilation tests: verify LMDL → PDDL structural correctness.

Each test compiles a domain profile and checks that the output PDDL contains
the expected types, predicates, and action signatures. These are the structural
validity guarantees that underpin the LLM generation experiments.
"""

from lmdl.pddl import build_domain, build_problem, minimal_problem


def test_blocksworld_domain_types(blocksworld_schema):
    pddl = build_domain(blocksworld_schema, "blocksworld")
    assert "(:types block)" in pddl
    assert ":strips :typing" in pddl


def test_blocksworld_domain_predicates(blocksworld_schema):
    pddl = build_domain(blocksworld_schema, "blocksworld")
    assert "(clear ?x - block)" in pddl
    assert "(on ?x - block ?y - block)" in pddl
    assert "(handempty)" in pddl  # 0-arity: no trailing space


def test_blocksworld_domain_actions(blocksworld_schema):
    pddl = build_domain(blocksworld_schema, "blocksworld")
    assert "(:action pick-up" in pddl
    assert "(:action put-down" in pddl
    assert "(:action stack" in pddl
    assert "(:action unstack" in pddl
    assert "?ob - block" in pddl


def test_blocksworld_action_effects(blocksworld_schema):
    pddl = build_domain(blocksworld_schema, "blocksworld")
    assert "(holding ?ob)" in pddl
    assert "(not (clear ?ob))" in pddl
    assert "(not (handempty))" in pddl  # 0-arity in effect


def test_blocksworld_problem(blocksworld_schema):
    objects = {"a": "block", "b": "block", "c": "block"}
    init = {
        ("ontable", "a"),
        ("ontable", "b"),
        ("on", "c", "a"),
        ("clear", "b"),
        ("clear", "c"),
        ("handempty",),
    }
    goal = [("on", "a", "b"), ("on", "b", "c")]
    prob = build_problem(
        objects,
        init,
        goal,
        problem_name="bw3",
        domain_name="blocksworld",
    )
    assert "(:domain blocksworld)" in prob
    assert "a - block" in prob
    assert "(ontable a)" in prob
    assert "(handempty)" in prob
    assert "(on a b)" in prob


def test_gripper_domain_types(gripper_schema):
    pddl = build_domain(gripper_schema, "gripper")
    assert "room" in pddl and "object" in pddl and "robot" in pddl and "gripper" in pddl
    assert ":strips :typing" in pddl


def test_gripper_domain_predicates(gripper_schema):
    pddl = build_domain(gripper_schema, "gripper")
    assert "(at-robby ?r - robot ?x - room)" in pddl
    assert "(at ?o - object ?x - room)" in pddl
    assert "(free ?r - robot ?g - gripper)" in pddl
    assert "(carry ?r - robot ?o - object ?g - gripper)" in pddl


def test_gripper_no_type_guard_predicates(gripper_schema):
    # LMDL uses sorts, so type-guard predicates from untyped STRIPS must NOT appear.
    pddl = build_domain(gripper_schema, "gripper")
    assert "(room ?r)" not in pddl
    assert "(object ?o)" not in pddl
    assert "(robot ?r)" not in pddl


def test_gripper_action_params(gripper_schema):
    pddl = build_domain(gripper_schema, "gripper")
    assert "?from - room" in pddl
    assert "?obj - object" in pddl
    assert "?g - gripper" in pddl


def test_gripper_problem(gripper_schema):
    objects = {
        "rooma": "room",
        "roomb": "room",
        "ball1": "object",
        "left": "gripper",
        "rob": "robot",
    }
    init = {
        ("at-robby", "rob", "rooma"),
        ("at", "ball1", "rooma"),
        ("free", "rob", "left"),
    }
    goal = [("at", "ball1", "roomb")]
    prob = build_problem(
        objects,
        init,
        goal,
        problem_name="gripper1",
        domain_name="gripper",
    )
    assert "rooma - room" in prob
    assert "ball1 - object" in prob
    assert "rob - robot" in prob
    assert "(at ball1 rooma)" in prob


def test_logistics_domain_types(logistics_schema):
    pddl = build_domain(logistics_schema, "logistics")
    for sort in ("obj", "truck", "airplane", "location", "city"):
        assert sort in pddl


def test_logistics_domain_predicates(logistics_schema):
    pddl = build_domain(logistics_schema, "logistics")
    assert "(at ?x - obj ?l - location)" in pddl
    assert "(in ?x - obj ?v - obj)" in pddl
    assert "(in-city ?l - location ?c - city)" in pddl


def test_logistics_action_drive_truck(logistics_schema):
    pddl = build_domain(logistics_schema, "logistics")
    assert "(:action drive-truck" in pddl
    assert "?truck - truck" in pddl
    assert "?city - city" in pddl
    assert "(in-city ?loc-from ?city)" in pddl


def test_logistics_action_fly_airplane(logistics_schema):
    pddl = build_domain(logistics_schema, "logistics")
    assert "(:action fly-airplane" in pddl
    assert "?airplane - airplane" in pddl


def test_logistics_problem(logistics_schema):
    objects = {
        "pkg1": "obj",
        "truck1": "truck",
        "plane1": "airplane",
        "jfk": "location",
        "lax": "location",
        "nyc": "city",
        "la": "city",
    }
    init = {
        ("at", "pkg1", "jfk"),
        ("at", "truck1", "jfk"),
        ("at", "plane1", "jfk"),
        ("in-city", "jfk", "nyc"),
        ("in-city", "lax", "la"),
    }
    goal = [("at", "pkg1", "lax")]
    prob = build_problem(
        objects,
        init,
        goal,
        problem_name="log1",
        domain_name="logistics",
    )
    assert "truck1 - truck" in prob
    assert "plane1 - airplane" in prob
    assert "(at pkg1 jfk)" in prob


def test_minimal_problem_structure():
    goal = [("on", "a", "b")]
    prob = minimal_problem(goal, "blocksworld")
    assert "(:init)" in prob
    assert "(on a b)" in prob
    assert "a - entity" in prob
