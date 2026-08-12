# LMDL — Language-Model Domain Language

[![CI](https://github.com/brennanmk/lmdl/actions/workflows/ci.yml/badge.svg)](https://github.com/brennanmk/lmdl/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/brennanmk/lmdl/branch/main/graph/badge.svg)](https://codecov.io/gh/brennanmk/lmdl)
[![Docs](https://img.shields.io/badge/docs-brennanmk.github.io%2Flmdl-blue)](https://brennanmk.github.io/lmdl/)
[![PyPI](https://img.shields.io/pypi/v/lmdl)](https://pypi.org/project/lmdl/)

A meta-language for the LLM/symbolic-planner interface. LMDL lets you define a planning domain as typed, pydantic-validated JSON that LLMs can generate reliably, with PDDL as a compilation target and template-driven natural-language rendering.

## Documentation

Full documentation is at **<https://brennanmk.github.io/lmdl/>**.

Install the latest release from [PyPI](https://pypi.org/project/lmdl/):

```bash
pip install lmdl
```


## Repository layout

```
lmdl/               the installable package. Source code for the package lives here. 


docs/               Sphinx docs

experiments/           the LLM study suite — not part of the installed package
  autoplanbench/       AutoPlanBench submodule: benchmark PDDL + APB's NL pipeline
  domains/             LMDL domain profiles (*.lmdl.json) for the IPC benchmark domains
  harness/             importable experiment library
  run_all.py           reproduces the full study in its standard config
  run_experiment.py    plan-generation experiment (lmdl / pddl / apb_nl pipelines)
  run_generation.py    action- and predicate-generation experiment
  run_repair.py        domain-model repair experiment (lmdl vs pddl)
  generate_instances.py  write generated instance banks (easy/medium/hard)
  compare_sizes.py     representation size comparison (PDDL vs LMDL vs NL)
  summarize_results.py results table from a .jsonl results file
```


## Dev setup

### Nix
Requires [Nix](https://nixos.org/) with flakes enabled and [direnv](https://direnv.net/).

```bash
cd ~/lmdl
direnv allow          # activates the flake devshell (Python 3.12 + deps)
python3.12 -m venv .venv
pip install -e .
pytest
```

The devshell registers `.githooks/` as the git hooks path; the pre-commit hook formats staged Python files with black. CI (`.github/workflows/ci.yml`) runs `black --check` and the test suite on pushes and PRs. Without the devshell, enable the hook manually with `git config core.hooksPath .githooks`.

Without direnv, use `nix develop` directly:

```bash
nix develop --command bash -c "python3.12 -m venv .venv && source .venv/bin/activate && pip install -e . && pytest"
```

### Other
Make sure python3.12 is installed and install the projects deps using:

```bash
cd ~/lmdl
python3.12 -m venv .venv
pip install -e .
pytest
```
