"""Schema loading and structural correctness for each IPC domain profile."""


def test_blocksworld_sorts(blocksworld_schema):
    assert blocksworld_schema.registry.sorts == ["block"]


def test_blocksworld_predicates(blocksworld_schema):
    preds = blocksworld_schema.predicates
    assert set(preds) == {"clear", "ontable", "handempty", "holding", "on"}
    assert preds["handempty"].args == []
    assert len(preds["on"].args) == 2
    assert all(a.type == "block" for a in preds["on"].args)


def test_blocksworld_actions(blocksworld_schema):
    actions = blocksworld_schema.actions
    assert set(actions) == {"pick-up", "put-down", "stack", "unstack"}
    pickup = actions["pick-up"]
    assert [a[0] for a in pickup.pre] == ["clear", "ontable", "handempty"]
    assert ["holding", "ob"] in pickup.add
    assert ["handempty"] in pickup.delete


def test_gripper_sorts(gripper_schema):
    assert set(gripper_schema.registry.sorts) == {"room", "object", "robot", "gripper"}


def test_gripper_predicates(gripper_schema):
    preds = gripper_schema.predicates
    assert set(preds) == {"at-robby", "at", "free", "carry"}
    assert preds["at-robby"].args[0].type == "robot"
    assert preds["at-robby"].args[1].type == "room"
    assert preds["at"].args[0].type == "object"
    assert preds["at"].args[1].type == "room"
    assert preds["carry"].args[0].type == "robot"
    assert preds["carry"].args[1].type == "object"
    assert preds["carry"].args[2].type == "gripper"


def test_gripper_actions(gripper_schema):
    actions = gripper_schema.actions
    assert set(actions) == {"move", "pick", "drop"}
    pick = actions["pick"]
    assert pick.params[0].type == "robot"
    assert pick.params[1].type == "object"
    assert pick.params[2].type == "room"
    assert pick.params[3].type == "gripper"
    assert ["free", "r", "g"] in pick.delete


def test_logistics_sorts(logistics_schema):
    assert set(logistics_schema.registry.sorts) == {
        "obj",
        "truck",
        "airplane",
        "location",
        "city",
    }


def test_logistics_predicates(logistics_schema):
    preds = logistics_schema.predicates
    assert set(preds) == {"at", "in", "in-city"}


def test_logistics_actions(logistics_schema):
    actions = logistics_schema.actions
    assert set(actions) == {
        "load-truck",
        "load-airplane",
        "unload-truck",
        "unload-airplane",
        "drive-truck",
        "fly-airplane",
    }
    drive = actions["drive-truck"]
    assert len(drive.params) == 4
    assert drive.params[0].type == "truck"
    assert drive.params[3].type == "city"


# --- JSON Schema of the file formats ---

import json
import re
from pathlib import Path

import pytest

from lmdl.schema import ProblemSpec, domain_profile_json_schema, load_domain_schema

DOMAINS = Path(__file__).parent.parent / "experiments" / "domains"
FORMATS_RST = Path(__file__).parent.parent / "docs" / "formats.rst"


def test_domain_profile_schema_shape():
    schema = domain_profile_json_schema()
    assert set(schema["properties"]) == {
        "sorts",
        "supertypes",
        "predicates",
        "functions",
        "actions",
    }
    pred = schema["properties"]["predicates"]["additionalProperties"]
    act = schema["properties"]["actions"]["additionalProperties"]
    # names live in the JSON keys, not the values
    assert "name" not in pred["properties"]
    assert "name" not in act["properties"]
    assert set(act["properties"]) >= {"params", "pre", "add", "delete"}
    # the PDDL-extension fields are advertised on the action schema
    assert {"neg_pre", "cond_effects", "num_pre", "num_effects", "cost"} <= set(
        act["properties"]
    )
    # the arg/param and extension component models are hoisted to the root $defs
    assert {"PredicateArg", "ActionParam", "CondEffect", "NumericCondition"} <= set(
        schema["$defs"]
    )


def test_shipped_profiles_validate_against_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = domain_profile_json_schema()
    for profile in sorted(DOMAINS.glob("*/domain.lmdl.json")):
        jsonschema.validate(json.loads(profile.read_text()), schema)


def test_problem_spec_schema_shape():
    schema = ProblemSpec.model_json_schema()
    assert set(schema["properties"]) == {
        "name",
        "domain",
        "objects",
        "init",
        "init_num",
        "goal",
    }


def _docs_json_blocks() -> list:
    """Extract the JSON code blocks from the formats page."""
    text = FORMATS_RST.read_text()
    blocks = []
    for m in re.finditer(r"\.\. code-block:: json\n\n((?:   .*\n|\n)+)", text):
        blocks.append(json.loads(m.group(1)))
    return blocks


def test_docs_format_examples_are_valid(tmp_path):
    """Every JSON example on the formats page must load for real.

    Blocks are classified as problems (they carry ``objects``/``init``/
    ``goal``) or domain profiles (everything else, including the extension
    fragments), and each is loaded through the real loader.
    """
    blocks = _docs_json_blocks()
    assert len(blocks) >= 2

    profiles, problems = [], []
    for block in blocks:
        if {"objects", "init", "goal"} & set(block):
            problems.append(ProblemSpec.model_validate(block))
        else:
            path = tmp_path / "d.lmdl.json"
            path.write_text(json.dumps(block))
            profiles.append(load_domain_schema(path))

    # the canonical minimal profile and problem are among the examples
    assert any(
        "open-box" in p.actions
        and p.predicates.get("open")
        and p.predicates["open"].template == "box {b} is open"
        for p in profiles
    )
    assert any(pr.goal_atoms() == (("open", "a"),) for pr in problems)
