"""
Size-parameterized problem generators for the IPC benchmark domains.

The shipped APB instances cluster at the easy end (blocksworld is a single
size -- 4 blocks), so they cannot locate the point at which an LLM starts
failing. These generators produce guaranteed-solvable ``ProblemSpec`` instances
at controlled sizes, so an experiment can sweep difficulty from non-trivial up
to well past the failure threshold.

Difficulty is measured by the number of *ground actions* -- the search
branching factor the model faces -- which :func:`count_ground_actions`
computes exactly from the object multiset. The :data:`DIFFICULTY` table maps
``easy``/``medium``/``hard`` to per-domain sizes chosen to land in comparable
ground-action bands (easy is deliberately non-trivial, not a toy).

All three domains are constructively solvable, so no external planner is
needed: a random blocksworld goal tower is always reachable, any gripper ball
distribution is reachable, and logistics is solvable whenever every city has an
airport and a truck and at least one airplane exists (all enforced here).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Dict, List

from lmdl.schema import DomainSchema, ProblemSpec


def count_ground_actions(schema: DomainSchema, objects: Dict[str, str]) -> int:
    """Exact number of ground actions over an object set (the branching factor).

    Each action contributes the product, over its parameters, of the number of
    objects whose sort is that parameter's sort (or a subtype of it). This is
    the by-signature action space the planner/LLM must reason over, before
    preconditions prune it.

    :param schema: The domain supplying the action signatures.
    :param objects: Object name -> sort.
    :returns: The total count of ground actions.
    """
    by_sort = Counter(objects.values())
    total = 0
    for action in schema.actions.values():
        product = 1
        for param in action.params:
            count = sum(
                c
                for sort, c in by_sort.items()
                if schema.registry.is_subtype(sort, param.type)
            )
            product *= count
        total += product
    return total


# --------------------------------------------------------------------------
# Blocksworld
# --------------------------------------------------------------------------


def _random_towers(items: List[str], rng: random.Random) -> List[List[str]]:
    """Partition items into a random set of towers (bottom-to-top lists).

    :param items: The blocks to distribute.
    :param rng: Randomness source.
    :returns: A list of towers, each a bottom-to-top list of blocks.
    """
    shuffled = items[:]
    rng.shuffle(shuffled)
    towers: List[List[str]] = []
    i = 0
    while i < len(shuffled):
        # Cap tower height so configurations stay varied rather than one stack.
        height = rng.randint(1, min(4, len(shuffled) - i))
        towers.append(shuffled[i : i + height])
        i += height
    return towers


def _tower_state_atoms(towers: List[List[str]]) -> List[List[str]]:
    """Full blocksworld state atoms for a tower configuration (with handempty).

    :param towers: Bottom-to-top block lists.
    :returns: ``clear``/``ontable``/``on`` atoms plus ``handempty``.
    """
    atoms: List[List[str]] = [["handempty"]]
    for tower in towers:
        atoms.append(["ontable", tower[0]])
        for lower, upper in zip(tower, tower[1:]):
            atoms.append(["on", upper, lower])
        atoms.append(["clear", tower[-1]])
    return atoms


def _tower_goal_atoms(towers: List[List[str]]) -> List[List[str]]:
    """Goal atoms for a target configuration: ``on`` and ``ontable`` only.

    :param towers: Bottom-to-top block lists.
    :returns: The ``on``/``ontable`` atoms describing the target towers.
    """
    atoms: List[List[str]] = []
    for tower in towers:
        atoms.append(["ontable", tower[0]])
        for lower, upper in zip(tower, tower[1:]):
            atoms.append(["on", upper, lower])
    return atoms


def generate_blocksworld(
    n_blocks: int, rng: random.Random, deep: bool = False
) -> ProblemSpec:
    """Generate a solvable blocksworld instance with ``n_blocks`` blocks.

    ``deep=False`` (default) is the width-oriented instance: random shallow
    towers, which are highly parallelizable and yield a short horizon (~1.4n).

    ``deep=True`` is the horizon-oriented instance: a single tall tower reshaped
    into another single tall tower in a shuffled order. Almost nothing is
    pre-placed, so the solution is one long, forced dependency chain
    (disassemble all, restack all -> ~4n steps of depth n) -- the structure
    that actually stresses long-horizon state tracking.

    :param n_blocks: How many blocks (>= 2).
    :param rng: Randomness source (seed it for reproducibility).
    :param deep: Generate the deep single-tower reshaping instead of the
        shallow random-partition instance.
    :returns: A solvable problem whose goal differs from its initial state.
    """
    blocks = [f"b{i}" for i in range(n_blocks)]
    objects = {b: "block" for b in blocks}
    if deep:
        goal_order = blocks[:]
        rng.shuffle(goal_order)
        init = _tower_state_atoms([blocks])
        goal_atoms = _tower_goal_atoms([goal_order])
        name = f"bw-deep-{n_blocks}"
    else:
        init = _tower_state_atoms(_random_towers(blocks, rng))
        goal_atoms = _tower_goal_atoms(_random_towers(blocks, rng))
        # Avoid the degenerate case where the goal already holds initially.
        if set(map(tuple, goal_atoms)).issubset(set(map(tuple, init))):
            goal_atoms = _tower_goal_atoms(_random_towers(blocks, rng))
        name = f"bw-{n_blocks}"
    return ProblemSpec(
        name=name,
        domain="blocksworld",
        objects=objects,
        init=init,
        goal=goal_atoms,
    )


# --------------------------------------------------------------------------
# Gripper
# --------------------------------------------------------------------------


def generate_gripper(n_balls: int, n_rooms: int, rng: random.Random) -> ProblemSpec:
    """Generate a solvable gripper instance (one robot, two grippers).

    :param n_balls: How many balls to shuttle between rooms.
    :param n_rooms: How many rooms (>= 2).
    :param rng: Randomness source.
    :returns: A problem placing each ball at a target room.
    """
    rooms = [f"room{i}" for i in range(n_rooms)]
    balls = [f"ball{i}" for i in range(n_balls)]
    objects: Dict[str, str] = {
        "robby": "robot",
        "gleft": "gripper",
        "gright": "gripper",
    }
    objects.update({r: "room" for r in rooms})
    objects.update({b: "object" for b in balls})

    init: List[List[str]] = [
        ["at-robby", "robby", rooms[0]],
        ["free", "robby", "gleft"],
        ["free", "robby", "gright"],
    ]
    for ball in balls:
        init.append(["at", ball, rng.choice(rooms)])
    goal = [["at", ball, rng.choice(rooms)] for ball in balls]
    return ProblemSpec(
        name=f"gripper-{n_balls}b-{n_rooms}r",
        domain="gripper",
        objects=objects,
        init=init,
        goal=goal,
    )


# --------------------------------------------------------------------------
# Logistics
# --------------------------------------------------------------------------


def generate_logistics(
    n_cities: int,
    locs_per_city: int,
    n_packages: int,
    trucks_per_city: int,
    n_airplanes: int,
    rng: random.Random,
) -> ProblemSpec:
    """Generate a solvable logistics instance.

    Each city has ``locs_per_city`` locations; location 0 of each city is its
    airport. Every city gets at least one truck and there is at least one
    airplane, so any package can reach any destination (trucks move within a
    city, airplanes between airports), guaranteeing solvability.

    :param n_cities: Number of cities (>= 1).
    :param locs_per_city: Locations per city (>= 1; location 0 is the airport).
    :param n_packages: Packages to deliver.
    :param trucks_per_city: Trucks per city (clamped to >= 1).
    :param n_airplanes: Airplanes (clamped to >= 1 when there are >= 2 cities).
    :param rng: Randomness source.
    :returns: A solvable logistics problem.
    """
    trucks_per_city = max(1, trucks_per_city)
    n_airplanes = max(1, n_airplanes)

    objects: Dict[str, str] = {}
    init: List[List[str]] = []
    goal: List[List[str]] = []

    cities = [f"city{c}" for c in range(n_cities)]
    city_locs: Dict[str, List[str]] = {}
    airports: List[str] = []
    for ci, city in enumerate(cities):
        objects[city] = "city"
        locs = [f"loc_{ci}_{l}" for l in range(locs_per_city)]
        city_locs[city] = locs
        for loc in locs:
            objects[loc] = "location"
            init.append(["in-city", loc, city])
        airports.append(locs[0])

    for ci, city in enumerate(cities):
        for t in range(trucks_per_city):
            truck = f"truck_{ci}_{t}"
            objects[truck] = "truck"
            init.append(["at", truck, rng.choice(city_locs[city])])

    for a in range(n_airplanes):
        plane = f"plane{a}"
        objects[plane] = "airplane"
        init.append(["at", plane, rng.choice(airports)])

    all_locs = [loc for locs in city_locs.values() for loc in locs]
    for p in range(n_packages):
        pkg = f"pkg{p}"
        objects[pkg] = "obj"
        init.append(["at", pkg, rng.choice(all_locs)])
        goal.append(["at", pkg, rng.choice(all_locs)])

    return ProblemSpec(
        name=f"logistics-{n_cities}c-{n_packages}p",
        domain="logistics",
        objects=objects,
        init=init,
        goal=goal,
    )


# --------------------------------------------------------------------------
# Difficulty buckets
# --------------------------------------------------------------------------

# A difficulty level *is* a target number of ground actions -- the same
# branching factor across every domain, so "medium" means the same thing for
# blocksworld as for logistics. The per-domain sizes below are tuned to hit
# these targets (within ~5%; see test_difficulty_bands_are_consistent), under
# shape constraints that keep instances meaningful (balls dominate rooms in
# gripper, real cities/packages in logistics) rather than inflating the count
# with structural filler. "easy" is deliberately non-trivial.
TARGET_GROUND_ACTIONS: Dict[str, int] = {
    "easy": 300,
    "medium": 1500,
    "hard": 6000,
}

# Per-domain generator keyword args tuned to the targets above.
DIFFICULTY: Dict[str, Dict[str, dict]] = {
    "blocksworld": {
        "easy": {"n_blocks": 12},  # 312 ground actions
        "medium": {"n_blocks": 27},  # 1512
        "hard": {"n_blocks": 54},  # 5940
    },
    "gripper": {
        "easy": {"n_balls": 24, "n_rooms": 3},  # 297
        "medium": {"n_balls": 35, "n_rooms": 10},  # 1500
        "hard": {"n_balls": 122, "n_rooms": 12},  # 6000
    },
    "logistics": {
        "easy": {
            "n_cities": 2,
            "locs_per_city": 3,
            "n_packages": 2,
            "trucks_per_city": 1,
            "n_airplanes": 2,
        },  # 312
        "medium": {
            "n_cities": 2,
            "locs_per_city": 5,
            "n_packages": 6,
            "trucks_per_city": 2,
            "n_airplanes": 1,
        },  # 1500
        "hard": {
            "n_cities": 4,
            "locs_per_city": 4,
            "n_packages": 5,
            "trucks_per_city": 1,
            "n_airplanes": 3,
        },  # 5984
    },
}

_GENERATORS: Dict[str, Callable[..., ProblemSpec]] = {
    "blocksworld": generate_blocksworld,
    "gripper": generate_gripper,
    "logistics": generate_logistics,
}

DIFFICULTIES = ("easy", "medium", "hard")


def generate(domain: str, difficulty: str, rng: random.Random) -> ProblemSpec:
    """Generate one instance for a domain at a difficulty level.

    :param domain: ``"blocksworld"`` | ``"gripper"`` | ``"logistics"``.
    :param difficulty: ``"easy"`` | ``"medium"`` | ``"hard"``.
    :param rng: Randomness source.
    :returns: A generated problem instance.
    :raises KeyError: On an unknown domain or difficulty.
    """
    return _GENERATORS[domain](rng=rng, **DIFFICULTY[domain][difficulty])
