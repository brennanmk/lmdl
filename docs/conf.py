"""Sphinx configuration for the LMDL documentation."""

from __future__ import annotations

import os
import sys
from importlib.metadata import version as dist_version
from pathlib import Path

# The Nix devshell sets SOURCE_DATE_EPOCH to 1980 for reproducible package
# builds; Sphinx would substitute that year into the copyright line. The
# copyright year here is authored, not build-derived, so drop the override.
os.environ.pop("SOURCE_DATE_EPOCH", None)

# Make the lmdl package importable for autodoc regardless of whether it is
# pip-installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Generate the JSON Schemas shown on the formats page from the live models.
import json

from lmdl.schema import ProblemSpec, domain_profile_json_schema

_generated = Path(__file__).parent / "_generated"
_generated.mkdir(exist_ok=True)
(_generated / "domain-profile.schema.json").write_text(
    json.dumps(domain_profile_json_schema(), indent=2) + "\n"
)
(_generated / "problem.schema.json").write_text(
    json.dumps(ProblemSpec.model_json_schema(), indent=2) + "\n"
)

project = "LMDL"
author = "brennanmk"
copyright = "2026, brennanmk"
try:
    release = dist_version("lmdl")
except Exception:
    release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

# Types come from the annotations (the docstrings deliberately omit them);
# merge them into the rendered :param:/:returns: fields.
autodoc_typehints = "description"
autodoc_member_order = "bysource"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

html_theme = "furo"
html_title = "LMDL"
