"""Instance-generator tests: solvability, difficulty bands, horizon, determinism.

Each generated instance is proved solvable by running a greedy plan (from
experiments.harness.solvers) through the real forward simulator; the width
buckets are checked to hit the shared ground-action target; and the deep
structural mode is checked to produce a genuinely longer horizon.
"""

import random

import pytest

from experiments.harness.generators import (
    DIFFICULTIES,
    TARGET_GROUND_ACTIONS,
    count_ground_actions,
    generate,
    generate_blocksworld,
    generate_gripper,
    generate_logistics,
)
from experiments.harness.solvers import greedy_plan, horizon
from experiments.harness.simulate import simulate_plan


@pytest.mark.parametrize("domain", ["blocksworld", "gripper", "logistics"])
@pytest.mark.parametrize("difficulty", list(DIFFICULTIES))
def test_generated_instances_are_solvable(
    domain, difficulty, blocksworld_schema, gripper_schema, logistics_schema
):
    schema = {
        "blocksworld": blocksworld_schema,
        "gripper": gripper_schema,
        "logistics": logistics_schema,
    }[domain]
    for seed in range(4):
        problem = generate(domain, difficulty, random.Random(seed))
        ok, err = simulate_plan(schema, problem, greedy_plan(domain, problem))
        assert ok, f"{domain}/{difficulty} seed {seed}: {err}"


def test_difficulty_bands_are_consistent(
    blocksworld_schema, gripper_schema, logistics_schema
):
    schemas = {
        "blocksworld": blocksworld_schema,
        "gripper": gripper_schema,
        "logistics": logistics_schema,
    }
    for level in DIFFICULTIES:
        target = TARGET_GROUND_ACTIONS[level]
        counts = {
            domain: count_ground_actions(
                schema, generate(domain, level, random.Random(0)).objects
            )
            for domain, schema in schemas.items()
        }
        # every domain hits the shared target within 10%, so a difficulty
        # level means the same branching factor regardless of domain
        for domain, count in counts.items():
            assert abs(count - target) <= 0.10 * target, (level, domain, count, target)

    # ...and the levels are strictly increasing for each domain
    for domain, schema in schemas.items():
        counts = [
            count_ground_actions(schema, generate(domain, d, random.Random(0)).objects)
            for d in DIFFICULTIES
        ]
        assert counts[0] < counts[1] < counts[2], (domain, counts)


def test_deep_structure_is_long_horizon_and_solvable(blocksworld_schema):
    """The deep mode yields a much longer horizon than the shallow mode at the
    same block count, and stays solvable."""
    n = 40
    shallow = generate_blocksworld(n, random.Random(0), deep=False)
    deep = generate_blocksworld(n, random.Random(0), deep=True)

    h_shallow = horizon("blocksworld", shallow)
    h_deep = horizon("blocksworld", deep)
    # deep is a near-total single-tower reshaping (~4(n-1) forced sequential
    # steps); longer than the shallow instance even by the wasteful greedy proxy.
    assert h_deep > h_shallow, (h_shallow, h_deep)
    assert h_deep >= 3 * n

    ok, err = simulate_plan(blocksworld_schema, deep, greedy_plan("blocksworld", deep))
    assert ok, err


def test_generation_is_deterministic_by_seed():
    a = generate("blocksworld", "medium", random.Random(7))
    b = generate("blocksworld", "medium", random.Random(7))
    assert a.model_dump() == b.model_dump()
    c = generate("blocksworld", "medium", random.Random(8))
    assert c.objects == a.objects  # same size...
    assert c.init != a.init or c.goal != a.goal  # ...different configuration


def test_count_ground_actions_matches_hand_count(blocksworld_schema):
    # 3 blocks: pick-up(3) + put-down(3) + stack(3x3) + unstack(3x3) = 24.
    objects = {"a": "block", "b": "block", "c": "block"}
    assert count_ground_actions(blocksworld_schema, objects) == 24


def test_generators_are_structurally_valid():
    bw = generate_blocksworld(6, random.Random(0))
    assert all(s == "block" for s in bw.objects.values())
    gr = generate_gripper(5, 3, random.Random(0))
    assert sum(s == "gripper" for s in gr.objects.values()) == 2
    lo = generate_logistics(2, 3, 4, 1, 1, random.Random(0))
    assert any(s == "airplane" for s in lo.objects.values())
