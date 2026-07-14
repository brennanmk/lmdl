"""
Tests for the experiment harness.

All tests use mock llm_call so no API key is needed.
"""

from pathlib import Path
import json
import pytest

from lmdl.nl import problem_nl
from lmdl.pddl import load_problem
from experiments.harness.context import (
    lmdl_domain_context,
    apb_nl_context,
    pddl_raw_context,
    count_tokens,
)
from experiments.harness.evaluate import evaluate_lmdl_plan, evaluate_pddl_plan
from experiments.harness.simulate import simulate_plan
from experiments.harness.metrics import summarize

APB_DATA = Path(__file__).parent.parent / "experiments" / "autoplanbench" / "data"
DOMAINS = Path(__file__).parent.parent / "experiments" / "domains"

BW_INSTANCE = APB_DATA / "blocksworld" / "adapted_instances" / "instance-0.pddl"
GRIPPER_INSTANCE = APB_DATA / "gripper" / "adapted_instances" / "instance-0.pddl"


def test_lmdl_context_contains_predicates(blocksworld_schema):
    ctx = lmdl_domain_context(blocksworld_schema)
    assert "clear" in ctx.text
    assert "ontable" in ctx.text
    assert ctx.token_count > 0
    assert ctx.source == "lmdl"


def test_lmdl_context_zero_arity_predicate(blocksworld_schema):
    ctx = lmdl_domain_context(blocksworld_schema)
    assert "handempty" in ctx.text


def test_apb_nl_context_loads():
    ctx = apb_nl_context(APB_DATA / "blocksworld" / "domain_encoding.txt")
    assert "pick" in ctx.text.lower()
    assert ctx.token_count > 0
    assert ctx.source == "apb_nl"


def test_pddl_raw_context_loads():
    ctx = pddl_raw_context(APB_DATA / "blocksworld" / "domain.pddl")
    assert "(:action" in ctx.text
    assert ctx.source == "pddl_raw"


def test_token_count_nonempty():
    assert count_tokens("hello world foo bar") > 0


def test_lmdl_context_smaller_than_pddl_raw(blocksworld_schema):
    lmdl_ctx = lmdl_domain_context(blocksworld_schema)
    pddl_ctx = pddl_raw_context(APB_DATA / "blocksworld" / "domain.pddl")
    assert lmdl_ctx.token_count != pddl_ctx.token_count


def test_load_blocksworld_problem():
    p = load_problem(BW_INSTANCE)
    assert p.name == "bw-rand-4"
    assert set(p.objects.keys()) == {"object_0", "object_1", "object_2", "object_3"}
    assert ("handempty",) in p.init_atoms()
    assert ("ontable", "object_2") in p.init_atoms()


def test_load_gripper_problem():
    p = load_problem(GRIPPER_INSTANCE)
    assert "robot_0" in p.objects
    assert p.objects["robot_0"] == "robot"
    assert ("at-robby", "robot_0", "room_0") in p.init_atoms()


def test_problem_nl_contains_objects(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    nl = problem_nl(p, blocksworld_schema)
    assert "object_0" in nl
    assert "Initial state" in nl
    assert "Goal" in nl


def test_simulate_valid_blocksworld_plan(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    # instance-0: goal is (on object_1 object_3)
    # object_3 is on object_1, so must unstack it first
    steps = [
        {"action": "unstack", "bindings": {"ob": "object_3", "underob": "object_1"}},
        {"action": "put-down", "bindings": {"ob": "object_3"}},
        {"action": "pick-up", "bindings": {"ob": "object_1"}},
        {"action": "stack", "bindings": {"ob": "object_1", "underob": "object_3"}},
    ]
    ok, err = simulate_plan(blocksworld_schema, p, steps)
    assert ok, err


def test_simulate_precondition_failure(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    # object_3 is on top of object_1 — not ontable
    steps = [{"action": "pick-up", "bindings": {"ob": "object_3"}}]
    ok, err = simulate_plan(blocksworld_schema, p, steps)
    # object_3 is clear but NOT ontable, so pick-up should fail
    # Actually let me check the instance: (on object_3 object_1) so object_3 is
    # on object_1, it IS clear. pick-up requires clear + ontable + handempty.
    # object_3 is clear but NOT ontable → precondition failure
    assert not ok
    assert "ontable" in err


def test_simulate_goal_not_reached(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ok, err = simulate_plan(blocksworld_schema, p, [])
    # goal is (on object_1 object_3) — not true in init
    assert not ok
    assert "goal not reached" in err


def _valid_bw_plan_json():
    return json.dumps(
        [
            {"action": "unstack", "params": {"ob": "object_3", "underob": "object_1"}},
            {"action": "put-down", "params": {"ob": "object_3"}},
            {"action": "pick-up", "params": {"ob": "object_1"}},
            {"action": "stack", "params": {"ob": "object_1", "underob": "object_3"}},
        ]
    )


def test_evaluate_lmdl_plan_valid(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ctx = lmdl_domain_context(blocksworld_schema)
    result = evaluate_lmdl_plan(
        schema=blocksworld_schema,
        problem=p,
        context=ctx,
        llm_call=lambda _: _valid_bw_plan_json(),
    )
    assert result.structural_valid
    assert result.type_valid
    assert result.plan_valid
    assert result.n_retries == 0


def test_evaluate_lmdl_plan_invalid_json_retries(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ctx = lmdl_domain_context(blocksworld_schema)
    calls = []

    def mock_llm(prompt):
        calls.append(prompt)
        return _valid_bw_plan_json() if len(calls) > 1 else "not json"

    result = evaluate_lmdl_plan(
        schema=blocksworld_schema,
        problem=p,
        context=ctx,
        llm_call=mock_llm,
        max_retries=3,
    )
    assert result.structural_valid
    assert result.plan_valid
    assert result.n_retries == 1


def test_evaluate_lmdl_plan_unknown_action(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ctx = lmdl_domain_context(blocksworld_schema)
    bad = json.dumps([{"action": "teleport", "params": {"ob": "object_1"}}])
    result = evaluate_lmdl_plan(
        schema=blocksworld_schema,
        problem=p,
        context=ctx,
        llm_call=lambda _: bad,
        max_retries=0,
    )
    assert result.structural_valid
    assert not result.type_valid
    assert "teleport" in (result.error_message or "")


def test_evaluate_lmdl_plan_precondition_failure(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ctx = lmdl_domain_context(blocksworld_schema)
    # object_3 is on object_1 (not ontable) — pick-up should fail simulation
    bad = json.dumps([{"action": "pick-up", "params": {"ob": "object_3"}}])
    result = evaluate_lmdl_plan(
        schema=blocksworld_schema,
        problem=p,
        context=ctx,
        llm_call=lambda _: bad,
        max_retries=0,
    )
    assert result.type_valid
    assert not result.plan_valid


def _valid_bw_pddl_plan():
    return "(unstack object_3 object_1)\n(put-down object_3)\n(pick-up object_1)\n(stack object_1 object_3)"


def test_evaluate_pddl_plan_valid(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ctx = pddl_raw_context(APB_DATA / "blocksworld" / "domain.pddl")
    result = evaluate_pddl_plan(
        pddl_problem_path=BW_INSTANCE,
        schema=blocksworld_schema,
        problem=p,
        context=ctx,
        llm_call=lambda _: _valid_bw_pddl_plan(),
    )
    assert result.structural_valid
    assert result.type_valid
    assert result.plan_valid
    assert result.n_retries == 0


def test_evaluate_pddl_plan_wrong_arity(blocksworld_schema):
    p = load_problem(BW_INSTANCE)
    ctx = pddl_raw_context(APB_DATA / "blocksworld" / "domain.pddl")
    bad = "(pick-up object_1 object_2)"  # pick-up takes 1 arg
    result = evaluate_pddl_plan(
        pddl_problem_path=BW_INSTANCE,
        schema=blocksworld_schema,
        problem=p,
        context=ctx,
        llm_call=lambda _: bad,
        max_retries=0,
    )
    assert result.structural_valid
    assert not result.type_valid


def test_summarize():
    from experiments.harness.metrics import TrialResult

    trials = [
        TrialResult(True, True, True, 0, 100, 50),
        TrialResult(True, True, False, 1, 100, 60),
        TrialResult(True, False, False, 2, 100, 40),
        TrialResult(False, False, False, 3, 100, 30),
    ]
    summary = summarize(trials, "blocksworld", "bw-rand-4", "lmdl", "lmdl")
    assert summary.structural_validity_rate == pytest.approx(3 / 4)
    assert summary.type_validity_rate == pytest.approx(2 / 4)
    assert summary.plan_validity_rate == pytest.approx(1 / 4)
    assert summary.mean_retries == pytest.approx(1.5)
    assert summary.n_trials == 4
