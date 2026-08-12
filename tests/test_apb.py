"""AutoPlanBench basic-pipeline tests: NL generation + 2-step plan/translate.

All tests use mock llm_call (no API key). The mocks are endpoint-agnostic --
the point of the rewrite is that APB basic runs through the same injected
llm_call as everything else.
"""

import re

from lmdl.schema import ProblemSpec
from experiments.harness.apb import (
    NLDomain,
    evaluate_apb_basic_plan,
    generate_nl_domain,
)


def _bw_problem():
    return ProblemSpec(
        name="p",
        objects={"a": "block", "b": "block"},
        init=[
            ["clear", "a"],
            ["ontable", "a"],
            ["clear", "b"],
            ["ontable", "b"],
            ["handempty"],
        ],
        goal=[["on", "a", "b"]],
    )


def _smart_nl_gen(prompt: str) -> str:
    """A cooperative mock: echoes valid `{?arg}` templates for the signature."""
    # Extract "name(a: t, b: t)" and produce "name {?a} {?b}".
    m = re.search(r"(?:Predicate|Action):\s*([a-zA-Z0-9\-]+)\(([^)]*)\)", prompt)
    if not m:
        return "does something"
    name, arglist = m.group(1), m.group(2)
    args = [a.split(":")[0].strip() for a in arglist.split(",") if a.strip()]
    slots = " ".join("{?" + a + "}" for a in args)
    return f"{name} relates {slots}".strip()


def test_generate_nl_domain_uses_llm_templates(blocksworld_schema):
    nl = generate_nl_domain(blocksworld_schema, _smart_nl_gen)
    assert set(nl.predicate_templates) == set(blocksworld_schema.predicates)
    assert set(nl.action_descriptions) == set(blocksworld_schema.actions)
    # every template embeds its predicate's args as {?arg}
    on = blocksworld_schema.predicates["on"]
    for arg in on.args:
        assert "{?" + arg.name + "}" in nl.predicate_templates["on"]
    assert nl.gen_tokens > 0
    assert "You can take these actions" in nl.text


def test_generate_nl_domain_falls_back_on_bad_output(blocksworld_schema):
    # A useless model that never includes the variables -> mechanical fallback,
    # still producing a complete, usable encoding.
    nl = generate_nl_domain(blocksworld_schema, lambda _p: "nonsense", max_retries=1)
    on = blocksworld_schema.predicates["on"]
    for arg in on.args:
        assert (
            "{?" + arg.name + "}" in nl.predicate_templates["on"]
        )  # fallback has slots
    assert set(nl.action_descriptions) == set(blocksworld_schema.actions)


def _two_step_mock(nl_plan_reply: str, pddl_reply: str):
    """A stateful mock: first call returns the NL plan, then the PDDL."""
    calls = {"n": 0}

    def mock(prompt: str) -> str:
        calls["n"] += 1
        return nl_plan_reply if calls["n"] == 1 else pddl_reply

    return mock


def test_apb_basic_two_step_valid_plan(blocksworld_schema):
    problem = _bw_problem()
    nl = NLDomain({}, {}, "encoding", 0)
    # The oracle 3-step blocksworld plan for on(a,b): pick up a, stack a on b.
    pddl = "(pick-up a)\n(stack a b)"
    mock = _two_step_mock("1. pick up a\n2. stack a on b", pddl)
    trial = evaluate_apb_basic_plan(blocksworld_schema, problem, nl, mock)
    assert trial.structural_valid
    assert trial.type_valid
    assert trial.plan_valid
    assert trial.output_tokens > 0


def test_apb_basic_retries_translation_then_succeeds(blocksworld_schema):
    problem = _bw_problem()
    nl = NLDomain({}, {}, "encoding", 0)
    replies = iter(
        [
            "1. pick up a\n2. stack a on b",  # step 1: NL plan
            "garbage, no actions here",  # step 2 attempt 1: unparseable
            "(pick-up a)\n(stack a b)",  # step 2 attempt 2: valid
        ]
    )
    trial = evaluate_apb_basic_plan(
        blocksworld_schema, problem, nl, lambda _p: next(replies)
    )
    assert trial.plan_valid
    assert trial.n_retries == 1


def test_apb_basic_records_invalid_plan(blocksworld_schema):
    problem = _bw_problem()
    nl = NLDomain({}, {}, "encoding", 0)
    # A well-formed but wrong plan: stacking without picking up first.
    mock = _two_step_mock("1. stack a on b", "(stack a b)")
    trial = evaluate_apb_basic_plan(
        blocksworld_schema, problem, nl, mock, max_retries=0
    )
    assert trial.structural_valid and trial.type_valid
    assert not trial.plan_valid
    assert trial.error_message
