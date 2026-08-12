"""Domain-model repair injector and scoring tests (no LLM required).

Exercises the LLM-free core: mutation operators keep the domain type-valid,
injection produces behaviorally observable defects, and scoring recovers the
right precision / recall / spurious-edit numbers.
"""

import json
import random
from pathlib import Path

import pytest

from lmdl.pddl import build_domain, load_problem
from lmdl.schema import ProblemSpec, dumps_domain_schema
from experiments.harness.repair import (
    OPERATORS,
    atom_loci,
    behavioral_equivalence,
    inject,
    introduces_type_error,
    problem_diverges,
    score_repair,
    type_valid,
    type_violations,
)
from experiments.harness.repair_eval import (
    evaluate_lmdl_repair,
    evaluate_pddl_repair,
)


def _bw_problems():
    """A couple of small blocksworld problems for witnessing/scoring."""
    p1 = ProblemSpec(
        name="p1",
        objects={"a": "block", "b": "block", "c": "block"},
        init=[
            ["clear", "a"],
            ["on", "a", "b"],
            ["on", "b", "c"],
            ["ontable", "c"],
            ["handempty"],
        ],
        goal=[["on", "b", "a"]],
    )
    p2 = ProblemSpec(
        name="p2",
        objects={"a": "block", "b": "block"},
        init=[
            ["clear", "a"],
            ["clear", "b"],
            ["ontable", "a"],
            ["ontable", "b"],
            ["handempty"],
        ],
        goal=[["on", "a", "b"]],
    )
    return [p1, p2]


def test_reference_is_type_valid(blocksworld_schema):
    assert type_valid(blocksworld_schema) is None


@pytest.mark.parametrize("op_name", list(OPERATORS))
def test_operator_keeps_type_validity_and_changes_domain(blocksworld_schema, op_name):
    rng = random.Random(0)
    # A few seeds so operators that need specific structure get a chance to fire.
    fired = False
    for seed in range(20):
        rng = random.Random(seed)
        broken = blocksworld_schema.model_copy(deep=True)
        defect = OPERATORS[op_name](broken, frozenset(), rng)
        if defect is None:
            continue
        fired = True
        assert type_valid(broken) is None, f"{op_name} produced an ill-typed domain"
        assert atom_loci(broken) != atom_loci(blocksworld_schema)
        assert defect.action in blocksworld_schema.actions
    assert fired, f"operator {op_name} never fired on blocksworld"


def test_inject_produces_observable_defects(blocksworld_schema):
    problems = _bw_problems()
    rng = random.Random(1)
    inst = inject(
        blocksworld_schema,
        problems,
        n_defects=1,
        operators=["drop_atom", "swap_args"],
        rng=rng,
    )
    assert len(inst.defects) == 1
    assert type_valid(inst.broken) is None
    # The broken domain must actually differ behaviorally on some problem.
    assert any(problem_diverges(inst.reference, inst.broken, p, rng) for p in problems)
    # Evidence witnesses the defect; broken_actions exposes the oracle locus.
    assert inst.evidence
    assert inst.broken_actions()


def test_multi_defect_disjoint_actions(blocksworld_schema):
    rng = random.Random(2)
    inst = inject(
        blocksworld_schema,
        _bw_problems(),
        n_defects=2,
        operators=list(OPERATORS),
        rng=rng,
    )
    assert len(inst.defects) == 2
    # Disjoint loci: the two defects live on different actions.
    assert len({d.action for d in inst.defects}) == 2


def test_perfect_repair_scores_full(blocksworld_schema):
    rng = random.Random(3)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)
    # "Repairing" back to the reference is a perfect fix.
    score = score_repair(inst.reference, inst.broken, inst.reference)
    assert score.exact_match
    assert score.recall == 1.0
    assert score.precision == 1.0
    assert score.spurious_edits == 0
    equiv, checks = behavioral_equivalence(
        inst.reference, inst.reference, _bw_problems(), rng
    )
    assert equiv and checks > 0


def test_no_op_repair_scores_zero_recall(blocksworld_schema):
    rng = random.Random(4)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)
    # Leaving the domain broken: nothing changed, nothing restored.
    score = score_repair(inst.reference, inst.broken, inst.broken)
    assert score.recall == 0.0
    assert score.n_model_changes == 0
    assert not score.exact_match


def test_spurious_edit_is_flagged(blocksworld_schema):
    rng = random.Random(5)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)
    # A "repair" that fixes nothing but corrupts an untouched action.
    bad = inst.broken.model_copy(deep=True)
    victim = next(n for n in bad.actions if n not in inst.broken_actions())
    # A novel atom at an untouched action -- a locus that was never a defect.
    bad.actions[victim].pre.append(["__spurious__"])
    score = score_repair(inst.reference, inst.broken, bad)
    assert score.spurious_edits >= 1
    assert score.recall == 0.0  # the real defect is still unfixed


def test_lmdl_evaluator_perfect_repair(blocksworld_schema):
    """A model that returns the reference domain scores a perfect LMDL repair."""
    rng = random.Random(6)
    inst = inject(
        blocksworld_schema, _bw_problems(), 1, ["drop_atom", "swap_args"], rng
    )
    reference_json = dumps_domain_schema(inst.reference)

    def mock_llm(_prompt: str) -> str:
        return reference_json  # the oracle fix

    trial = evaluate_lmdl_repair(inst, mock_llm, rng)
    assert trial.arm == "lmdl"
    assert trial.structural_valid
    assert trial.recall == 1.0
    assert trial.exact_match
    assert trial.behaviorally_equiv
    assert trial.input_tokens > 0 and trial.output_tokens > 0


def test_pddl_evaluator_perfect_repair(blocksworld_schema):
    """The PDDL arm round-trips schema -> PDDL -> schema and scores the fix."""
    rng = random.Random(7)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)
    reference_pddl = build_domain(inst.reference)

    def mock_llm(_prompt: str) -> str:
        return reference_pddl

    trial = evaluate_pddl_repair(inst, mock_llm, rng)
    assert trial.arm == "pddl"
    assert trial.structural_valid
    assert trial.recall == 1.0
    assert trial.behaviorally_equiv


def test_evaluator_records_structural_failure(blocksworld_schema):
    """A non-parseable reply is a recorded outcome, not an exception."""
    rng = random.Random(8)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)

    trial = evaluate_lmdl_repair(inst, lambda _p: "sorry, I cannot help", rng)
    assert not trial.structural_valid
    assert trial.recall == 0.0
    assert trial.error_message


# The APB adapted instances used to witness defects on the real domains.
_APB = Path(__file__).parent.parent / "experiments" / "autoplanbench" / "data"


def test_polymorphic_reference_and_relative_type_gate(logistics_schema):
    """Logistics uses `at` polymorphically, so the reference is not fully
    well-sorted -- injection must gate on *new* violations, not absolute ones."""
    # The reference itself carries sort violations (at on trucks/airplanes).
    assert type_valid(logistics_schema) is not None
    assert type_violations(logistics_schema)

    problems = [
        load_problem(p)
        for p in sorted((_APB / "logistics" / "adapted_instances").glob("*.pddl"))[:4]
    ]
    rng = random.Random(0)
    inst = inject(logistics_schema, problems, 1, list(OPERATORS), rng, budget=400)
    # The injected defect adds no violation the reference did not already have.
    assert not introduces_type_error(inst.reference, inst.broken)
    # ...and the oracle repair (the reference) is behaviorally equivalent.
    equiv, checks = behavioral_equivalence(
        inst.reference, inst.reference, inst.heldout or inst.evidence, rng
    )
    assert equiv and checks > 0


def test_pad_domain_is_inert_and_type_valid(blocksworld_schema):
    """Distractor padding enlarges the domain without changing core behavior."""
    from experiments.harness.repair import (
        pad_domain,
        type_violations,
        behavioral_equivalence,
    )

    padded, distractors = pad_domain(blocksworld_schema, 6, random.Random(0))
    assert len(distractors) == 6
    assert all(d in padded.actions for d in distractors)
    # padding adds no *new* type violation beyond the core's own
    assert type_violations(padded) - type_violations(
        blocksworld_schema
    ) == frozenset() or not (
        type_violations(padded) - type_violations(blocksworld_schema)
    )
    # core behavior is unchanged: padded vs core are behaviorally equivalent on
    # core problems (distractor actions are never applicable there)
    rng = random.Random(1)
    equiv, checks = behavioral_equivalence(
        blocksworld_schema, padded, _bw_problems(), rng
    )
    assert equiv and checks > 0


def test_inject_excludes_actions(blocksworld_schema):
    """With exclude_actions set, defects never land on the excluded actions."""
    from experiments.harness.repair import pad_domain

    padded, distractors = pad_domain(blocksworld_schema, 5, random.Random(0))
    rng = random.Random(2)
    inst = inject(
        padded,
        _bw_problems(),
        2,
        list(OPERATORS),
        rng,
        budget=400,
        exclude_actions=distractors,
    )
    assert all(a not in distractors for a in inst.broken_actions())


def test_targeted_granularity_repair_scores_and_cannot_touch_others(blocksworld_schema):
    """A targeted patch returning only the fixed action(s) repairs and leaves
    every other action untouched by construction."""
    rng = random.Random(3)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)
    broken_action = inst.broken_actions()[0]
    # Oracle targeted patch: return the reference spec of the broken action.
    ref_action = inst.reference.actions[broken_action]
    patch = json.dumps(
        {
            broken_action: {
                "params": [p.model_dump() for p in ref_action.params],
                "pre": ref_action.pre,
                "add": ref_action.add,
                "delete": ref_action.delete,
            }
        }
    )
    trial = evaluate_lmdl_repair(inst, lambda _p: patch, rng, granularity="targeted")
    assert trial.granularity == "targeted"
    assert trial.structural_valid
    assert trial.recall == 1.0
    assert trial.spurious_edits == 0
    assert trial.behaviorally_equiv


def test_targeted_pddl_patch_repairs(blocksworld_schema):
    from lmdl.pddl import extract_action_pddl, build_domain

    rng = random.Random(4)
    inst = inject(blocksworld_schema, _bw_problems(), 1, ["drop_atom"], rng)
    broken_action = inst.broken_actions()[0]
    ref_block = extract_action_pddl(build_domain(inst.reference), broken_action)
    trial = evaluate_pddl_repair(
        inst, lambda _p: ref_block, rng, granularity="targeted"
    )
    assert trial.arm == "pddl" and trial.granularity == "targeted"
    assert trial.structural_valid and trial.recall == 1.0
