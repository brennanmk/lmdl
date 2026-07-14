"""
The LMDL experiment suite: everything needed to reproduce the LMDL vs PDDL
LLM studies, kept out of the installable ``lmdl`` package. Layout::

  autoplanbench/   the AutoPlanBench submodule -- benchmark PDDL domains,
                   problem instances, and APB's own NL-encoding pipeline
  harness/         the importable experiment library: domain contexts,
                   plan and generation evaluators, and result metrics
  run_*.py         runnable entry points (see each module's usage docstring);
                   run_all.py reproduces the full study in its standard config
  compare_sizes.py / summarize_results.py   analysis utilities

Run entry points from the repository root, e.g.::

    python experiments/run_all.py
"""
