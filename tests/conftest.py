from pathlib import Path
import pytest
from lmdl.schema import load_domain_schema

DOMAINS_DIR = Path(__file__).parent.parent / "experiments" / "domains"
APB_DATA = Path(__file__).parent.parent / "experiments" / "autoplanbench" / "data"


@pytest.fixture(scope="session")
def blocksworld_schema():
    return load_domain_schema(DOMAINS_DIR / "blocksworld" / "domain.lmdl.json")


@pytest.fixture(scope="session")
def gripper_schema():
    return load_domain_schema(DOMAINS_DIR / "gripper" / "domain.lmdl.json")


@pytest.fixture(scope="session")
def logistics_schema():
    return load_domain_schema(DOMAINS_DIR / "logistics" / "domain.lmdl.json")


@pytest.fixture(scope="session")
def blocksworld_ref_pddl():
    return (APB_DATA / "blocksworld" / "domain.pddl").read_text()


@pytest.fixture(scope="session")
def gripper_ref_pddl():
    return (APB_DATA / "gripper" / "domain.pddl").read_text()


@pytest.fixture(scope="session")
def logistics_ref_pddl():
    return (APB_DATA / "logistics" / "domain.pddl").read_text()
