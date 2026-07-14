"""Prompt snippet tests: the composable pieces and their use in the harness."""

from pathlib import Path

from experiments.harness.context import lmdl_domain_context
from experiments.harness.evaluate import evaluate_lmdl_plan
from experiments.harness.generate import (
    evaluate_lmdl_action,
    evaluate_lmdl_predicates,
    evaluate_lmdl_structured_action,
    evaluate_lmdl_structured_predicates,
)
from lmdl import prompts
from lmdl.pddl import load_problem

BW_INSTANCE = (
    Path(__file__).parent.parent
    / "experiments"
    / "autoplanbench"
    / "data"
    / "blocksworld"
    / "adapted_instances"
    / "instance-0.pddl"
)


def test_instructions_carry_no_format_and_formats_no_task():
    """The two roles stay separate: instructions say what to do, formats
    describe acceptable JSON."""
    for instruction in (
        prompts.PLAN_INSTRUCTION,
        prompts.ACTION_INSTRUCTION,
        prompts.PREDICATES_INSTRUCTION,
    ):
        assert "JSON" not in instruction and "{" not in instruction
    for fmt in (
        prompts.PLAN_OUTPUT_FORMAT,
        prompts.ACTION_OUTPUT_FORMAT,
        prompts.PREDICATES_OUTPUT_FORMAT,
    ):
        assert fmt.startswith("Respond with ONLY")


def test_snippets_are_nonempty_and_plain():
    for text in (
        prompts.DOMAIN_LEGEND,
        prompts.PLAN_INSTRUCTION,
        prompts.PLAN_OUTPUT_FORMAT,
        prompts.ACTION_INSTRUCTION,
        prompts.ACTION_OUTPUT_FORMAT,
        prompts.PREDICATES_INSTRUCTION,
        prompts.PREDICATES_OUTPUT_FORMAT,
    ):
        assert text.strip()
        # single braces: the snippets are literal text, not format templates
        assert "{{" not in text


def test_legend_explains_the_notation():
    for term in ("predicate", "precondition", "added", "deleted"):
        assert term in prompts.DOMAIN_LEGEND


def test_lmdl_context_counts_legend_tokens(blocksworld_schema):
    with_legend = lmdl_domain_context(blocksworld_schema)
    bare = lmdl_domain_context(blocksworld_schema, include_legend=False)
    assert with_legend.text.startswith(prompts.DOMAIN_LEGEND)
    assert with_legend.token_count > bare.token_count


def test_harness_prompt_composes_legend_and_format(blocksworld_schema):
    seen = []

    def mock_llm(prompt):
        seen.append(prompt)
        return "not json"

    ctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    evaluate_lmdl_action(blocksworld_schema, "stack", ctx, mock_llm, max_retries=0)
    assert prompts.DOMAIN_LEGEND in seen[0]
    assert prompts.ACTION_INSTRUCTION in seen[0]
    assert prompts.ACTION_OUTPUT_FORMAT in seen[0]
    # instruction precedes format
    assert seen[0].index(prompts.ACTION_INSTRUCTION) < seen[0].index(
        prompts.ACTION_OUTPUT_FORMAT
    )


def test_every_lmdl_evaluator_composes_the_shared_snippets(blocksworld_schema):
    """Each lmdl-arm prompt is built from lmdl.prompts, in context ->
    instruction -> format order; the structured arm stays byte-identical."""
    problem = load_problem(BW_INSTANCE)
    captured = {}

    def capture(name):
        def llm(prompt, *_):
            captured[name] = prompt
            return "invalid"

        return llm

    ctx = lmdl_domain_context(blocksworld_schema)
    xctx = lmdl_domain_context(blocksworld_schema, exclude_action="stack")
    evaluate_lmdl_plan(blocksworld_schema, problem, ctx, capture("plan"), max_retries=0)
    evaluate_lmdl_action(
        blocksworld_schema, "stack", xctx, capture("action"), max_retries=0
    )
    evaluate_lmdl_predicates(blocksworld_schema, capture("predicates"), max_retries=0)
    evaluate_lmdl_structured_action(
        blocksworld_schema, "stack", xctx, capture("s-action"), max_retries=0
    )
    evaluate_lmdl_structured_predicates(
        blocksworld_schema, capture("s-predicates"), max_retries=0
    )

    expected = {
        "plan": (
            prompts.DOMAIN_LEGEND,
            prompts.PLAN_INSTRUCTION,
            prompts.PLAN_OUTPUT_FORMAT,
        ),
        "action": (
            prompts.DOMAIN_LEGEND,
            prompts.ACTION_INSTRUCTION,
            prompts.ACTION_OUTPUT_FORMAT,
        ),
        "s-action": (
            prompts.DOMAIN_LEGEND,
            prompts.ACTION_INSTRUCTION,
            prompts.ACTION_OUTPUT_FORMAT,
        ),
        "predicates": (
            prompts.PREDICATES_INSTRUCTION,
            prompts.PREDICATES_OUTPUT_FORMAT,
        ),
        "s-predicates": (
            prompts.PREDICATES_INSTRUCTION,
            prompts.PREDICATES_OUTPUT_FORMAT,
        ),
    }
    for name, snippets in expected.items():
        positions = [captured[name].index(s) for s in snippets]
        assert positions == sorted(positions), name
    assert captured["action"] == captured["s-action"]
    assert captured["predicates"] == captured["s-predicates"]
