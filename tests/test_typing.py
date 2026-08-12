"""Type-hierarchy (PDDL :typing) support: subtypes, round-trips, grounding.

Covers the subtype relation on PrimitiveRegistry and its round-trip through
both PDDL (``t - super``) and the ``*.lmdl.json`` profile, plus that the base
schema is unaffected when no hierarchy is declared.
"""

import tempfile
from pathlib import Path

from lmdl.pddl import build_domain, domain_from_pddl, domain_type_hierarchy
from lmdl.schema import (
    ActionParam,
    ActionSpec,
    DomainSchema,
    PredicateArg,
    PredicateSpec,
    PrimitiveRegistry,
    dumps_domain_schema,
    load_domain_schema,
)


def _typed_domain() -> DomainSchema:
    """A small domain with `truck airplane - vehicle` and a polymorphic `at`."""
    reg = PrimitiveRegistry(
        sorts=["vehicle", "truck", "airplane", "location"],
        supertypes={"truck": "vehicle", "airplane": "vehicle"},
    )
    return DomainSchema(
        registry=reg,
        predicates={
            "at": PredicateSpec(
                name="at",
                args=[
                    PredicateArg(name="v", type="vehicle"),
                    PredicateArg(name="l", type="location"),
                ],
            )
        },
        actions={
            "move": ActionSpec(
                name="move",
                params=[
                    ActionParam(name="v", type="truck"),
                    ActionParam(name="l", type="location"),
                ],
                pre=[["at", "v", "l"]],
                add=[],
                delete=[],
            )
        },
    )


def test_is_subtype_reflexive_transitive():
    reg = PrimitiveRegistry(
        sorts=["object", "vehicle", "truck"],
        supertypes={"truck": "vehicle", "vehicle": "object"},
    )
    assert reg.is_subtype("truck", "truck")  # reflexive
    assert reg.is_subtype("truck", "vehicle")  # immediate
    assert reg.is_subtype("truck", "object")  # transitive
    assert not reg.is_subtype("vehicle", "truck")  # not upward
    assert not reg.is_subtype("truck", "location")  # unrelated


def test_flat_registry_is_exact_match_only():
    reg = PrimitiveRegistry(sorts=["block"])
    assert reg.is_subtype("block", "block")
    assert not reg.is_subtype("block", "object")  # no hierarchy => exact only


def test_pddl_types_round_trip():
    schema = _typed_domain()
    pddl = build_domain(schema)
    types_line = next(l for l in pddl.splitlines() if ":types" in l)
    # subtypes grouped under their supertype; no redundant re-declaration
    assert "truck airplane - vehicle" in types_line
    assert types_line.count("vehicle") == 1

    hierarchy = domain_type_hierarchy(pddl)
    assert hierarchy == {"truck": "vehicle", "airplane": "vehicle"}
    back = domain_from_pddl(pddl)
    assert back.registry.supertypes == {"truck": "vehicle", "airplane": "vehicle"}
    # `at` on a truck is well-sorted only via the hierarchy.
    assert back.registry.is_subtype("truck", "vehicle")


def test_json_profile_round_trip():
    schema = _typed_domain()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "dom.lmdl.json"
        path.write_text(dumps_domain_schema(schema))
        loaded = load_domain_schema(path)
    assert loaded.registry.supertypes == {"truck": "vehicle", "airplane": "vehicle"}


def test_existing_flat_profiles_unaffected(blocksworld_schema, logistics_schema):
    # Base profiles declare no hierarchy, so supertypes stays empty.
    assert blocksworld_schema.registry.supertypes == {}
    assert logistics_schema.registry.supertypes == {}
    # And flat PDDL still round-trips with an empty hierarchy.
    pddl = build_domain(blocksworld_schema)
    assert domain_type_hierarchy(pddl) == {}
