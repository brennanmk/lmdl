"""Domain-fragment generation evaluator tests: free-text and structured arms.

All tests use mock llm_call / structured_call so no API key is needed.
"""

import json
from pathlib import Path

from experiments.harness.context import lmdl_domain_context, pddl_raw_context
from experiments.harness.generate import (
    StructuredAction,
    StructuredPredicates,
    evaluate_lmdl_action,
    evaluate_lmdl_predicates,
    evaluate_lmdl_structured_action,
    evaluate_lmdl_structured_predicates,
    evaluate_pddl_action,
)

APB_DATA = Path(__file__).parent.parent / "experiments" / "autoplanbench" / "data"
BW_PDDL = APB_DATA / "blocksworld" / "domain.pddl"


def _stack_json(param_names=("ob", "underob")) -> str:
    """The correct blocksworld stack definition, with renameable params."""
    a, b = param_names
    return json.dumps(
        {
            "params": [
                {"name": a, "type": "block"},
                {"name": b, "type": "block"},
            ],
            "pre": [["clear", b], ["holding", a]],
            "add": [["handempty"], ["clear", a], ["on", a, b]],
            "delete": [["clear", b], ["holding", a]],
        }
    )


def _bw_predicates_payload() -> list:
    return [
        {"name": "clear", "args": [{"name": "x", "type": "block"}]},
        {"name": "ontable", "args": [{"name": "x", "type": "block"}]},
        {"name": "handempty", "args": []},
        {"name": "holding", "args": [{"name": "x", "type": "block"}]},
        {
            "name": "on",
            "args": [
                {"name": "x", "type": "block"},
                {"name": "y", "type": "block"},
            ],
        },
    ]


def test_lmdl_action_valid(blocksworld_schema):
    ctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    result = evaluate_lmdl_action(
        blocksworld_schema, "stack", ctx, lambda _: _stack_json()
    )
    assert result.structural_valid and result.type_valid and result.semantic_valid
    assert result.n_retries == 0


def test_lmdl_action_equivalent_up_to_renaming(blocksworld_schema):
    ctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    result = evaluate_lmdl_action(
        blocksworld_schema, "stack", ctx, lambda _: _stack_json(("x", "y"))
    )
    assert result.semantic_valid


def test_lmdl_action_unknown_predicate_fails_typecheck(blocksworld_schema):
    ctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    bad = json.dumps(
        {
            "params": [{"name": "x", "type": "block"}],
            "pre": [["levitating", "x"]],
            "add": [],
            "delete": [],
        }
    )
    result = evaluate_lmdl_action(
        blocksworld_schema, "stack", ctx, lambda _: bad, max_retries=0
    )
    assert result.structural_valid
    assert not result.type_valid
    assert "levitating" in result.error_message


def test_pddl_action_valid(blocksworld_schema):
    ctx = pddl_raw_context(BW_PDDL, exclude_action="stack")
    block = (
        "(:action stack\n"
        "  :parameters (?ob ?underob)\n"
        "  :precondition (and (clear ?underob) (holding ?ob))\n"
        "  :effect (and (handempty) (clear ?ob) (on ?ob ?underob)\n"
        "               (not (clear ?underob)) (not (holding ?ob))))"
    )
    result = evaluate_pddl_action(
        blocksworld_schema, "stack", ctx, BW_PDDL, lambda _: block
    )
    assert result.structural_valid and result.type_valid and result.semantic_valid


def test_lmdl_predicates_valid(blocksworld_schema):
    payload = {p["name"]: {"args": p["args"]} for p in _bw_predicates_payload()}
    result = evaluate_lmdl_predicates(blocksworld_schema, lambda _: json.dumps(payload))
    assert result.structural_valid and result.type_valid and result.semantic_valid


def test_structured_action_valid(blocksworld_schema):
    ctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    seen = []

    def structured_call(prompt, response_format):
        seen.append(response_format)
        return _stack_json()

    result = evaluate_lmdl_structured_action(
        blocksworld_schema, "stack", ctx, structured_call
    )
    assert result.structural_valid and result.type_valid and result.semantic_valid
    assert seen == [StructuredAction]


def test_structured_action_semantic_failure_retries(blocksworld_schema):
    """Constrained decoding fixes structure; wrong semantics still retry."""
    ctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    wrong = json.dumps(
        {
            "params": [{"name": "x", "type": "block"}],
            "pre": [["holding", "x"]],
            "add": [["clear", "x"]],
            "delete": [["holding", "x"]],
        }
    )
    calls = []

    def structured_call(prompt, response_format):
        calls.append(prompt)
        return wrong if len(calls) == 1 else _stack_json()

    result = evaluate_lmdl_structured_action(
        blocksworld_schema, "stack", ctx, structured_call, max_retries=2
    )
    assert result.semantic_valid
    assert result.n_retries == 1


def test_structured_predicates_valid(blocksworld_schema):
    payload = json.dumps({"predicates": _bw_predicates_payload()})

    def structured_call(prompt, response_format):
        assert response_format is StructuredPredicates
        return payload

    result = evaluate_lmdl_structured_predicates(blocksworld_schema, structured_call)
    assert result.structural_valid and result.type_valid and result.semantic_valid


def test_structured_predicates_wrong_arity_fails_semantics(blocksworld_schema):
    decls = _bw_predicates_payload()
    decls[4]["args"] = decls[4]["args"][:1]  # "on" loses an argument
    result = evaluate_lmdl_structured_predicates(
        blocksworld_schema,
        lambda _p, _f: json.dumps({"predicates": decls}),
        max_retries=0,
    )
    assert result.type_valid
    assert not result.semantic_valid
    assert "on" in result.error_message
