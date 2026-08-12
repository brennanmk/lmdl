"""
Greedy domain-specific solvers, used to *measure plan horizon*.

Difficulty by ground-action count captures branching *width*, not the plan
*length* (horizon) that actually stresses an LLM's long-horizon reasoning. These
solvers produce a valid (not necessarily optimal) plan per instance, so its
length is a usable horizon proxy reported alongside the width. They double as
solvability oracles for the generator tests.

Each returns steps as ``{"action": name, "bindings": {param: object}}`` dicts,
the form the forward simulator validates.
"""

from __future__ import annotations

from typing import Dict, List

from lmdl.schema import ProblemSpec


def solve_blocksworld(problem: ProblemSpec) -> List[Dict]:
    """Disassemble every tower to the table, then build the goal towers."""
    below: Dict[str, str] = {}
    above: Dict[str, str] = {}
    for atom in problem.init:
        if atom[0] == "on":
            below[atom[1]] = atom[2]
            above[atom[2]] = atom[1]
        elif atom[0] == "ontable":
            below[atom[1]] = "table"
    blocks = list(problem.objects)
    for b in blocks:
        above.setdefault(b, None)

    plan: List[Dict] = []
    while any(below[b] != "table" for b in blocks):
        b = next(b for b in blocks if above[b] is None and below[b] != "table")
        support = below[b]
        plan.append({"action": "unstack", "bindings": {"ob": b, "underob": support}})
        plan.append({"action": "put-down", "bindings": {"ob": b}})
        above[support] = None
        below[b] = "table"

    goal_on: Dict[str, str] = {}
    for atom in problem.goal:
        if atom[0] == "on":
            goal_on[atom[1]] = atom[2]
        elif atom[0] == "ontable":
            goal_on[atom[1]] = "table"

    placed = {b for b in blocks if goal_on.get(b, "table") == "table"}
    remaining = [b for b in blocks if b not in placed]
    while remaining:
        progressed = False
        for b in list(remaining):
            support = goal_on[b]
            if support in placed and above.get(support) is None:
                plan.append({"action": "pick-up", "bindings": {"ob": b}})
                plan.append(
                    {"action": "stack", "bindings": {"ob": b, "underob": support}}
                )
                above[support] = b
                placed.add(b)
                remaining.remove(b)
                progressed = True
        assert progressed, "blocksworld solver stalled"
    return plan


def solve_gripper(problem: ProblemSpec) -> List[Dict]:
    """Ferry each misplaced ball to its goal room, one gripper at a time."""
    ball_room = {a[1]: a[2] for a in problem.init if a[0] == "at"}
    goal_room = {a[1]: a[2] for a in problem.goal}
    robby = next(a[2] for a in problem.init if a[0] == "at-robby")

    plan: List[Dict] = []
    for ball, dest in goal_room.items():
        if ball_room[ball] == dest:
            continue
        src = ball_room[ball]
        if robby != src:
            plan.append(
                {"action": "move", "bindings": {"r": "robby", "from": robby, "to": src}}
            )
            robby = src
        plan.append(
            {
                "action": "pick",
                "bindings": {"r": "robby", "obj": ball, "room": src, "g": "gleft"},
            }
        )
        plan.append(
            {"action": "move", "bindings": {"r": "robby", "from": robby, "to": dest}}
        )
        robby = dest
        plan.append(
            {
                "action": "drop",
                "bindings": {"r": "robby", "obj": ball, "room": dest, "g": "gleft"},
            }
        )
        ball_room[ball] = dest
    return plan


def solve_logistics(problem: ProblemSpec) -> List[Dict]:
    """Fly one airplane directly between each package's source and goal.

    The schema's ``fly-airplane`` has no airport precondition, so an airplane
    can reach any location -- a plane-only plan solves any instance.
    """
    pkg_loc = {
        a[1]: a[2]
        for a in problem.init
        if a[0] == "at" and problem.objects.get(a[1]) == "obj"
    }
    goal_loc = {a[1]: a[2] for a in problem.goal}
    plane = next(o for o, s in problem.objects.items() if s == "airplane")
    plane_loc = next(a[2] for a in problem.init if a[0] == "at" and a[1] == plane)

    plan: List[Dict] = []
    for pkg, dest in goal_loc.items():
        src = pkg_loc[pkg]
        if src == dest:
            continue
        if plane_loc != src:
            plan.append(
                {
                    "action": "fly-airplane",
                    "bindings": {
                        "airplane": plane,
                        "loc-from": plane_loc,
                        "loc-to": src,
                    },
                }
            )
            plane_loc = src
        plan.append(
            {
                "action": "load-airplane",
                "bindings": {"obj": pkg, "airplane": plane, "loc": src},
            }
        )
        plan.append(
            {
                "action": "fly-airplane",
                "bindings": {"airplane": plane, "loc-from": src, "loc-to": dest},
            }
        )
        plane_loc = dest
        plan.append(
            {
                "action": "unload-airplane",
                "bindings": {"obj": pkg, "airplane": plane, "loc": dest},
            }
        )
        pkg_loc[pkg] = dest
    return plan


_SOLVERS = {
    "blocksworld": solve_blocksworld,
    "gripper": solve_gripper,
    "logistics": solve_logistics,
}


def greedy_plan(domain: str, problem: ProblemSpec) -> List[Dict]:
    """Produce a valid greedy plan for a generated instance.

    :param domain: The domain name.
    :param problem: The problem instance.
    :returns: The plan steps.
    """
    return _SOLVERS[domain](problem)


def horizon(domain: str, problem: ProblemSpec) -> int:
    """The greedy plan length -- a horizon (plan-length) proxy for difficulty.

    :param domain: The domain name.
    :param problem: The problem instance.
    :returns: The number of steps in a valid greedy plan.
    """
    return len(greedy_plan(domain, problem))
