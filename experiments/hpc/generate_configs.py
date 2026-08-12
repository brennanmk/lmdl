#!/usr/bin/env python3
"""
Generate per-cell JSON configs (and the instance banks they need) for an HPC sweep.

One config = one SLURM array task = one (model, experiment, ...) cell. The
default sweep is the *initial* run requested: three local Ollama models across
the plan and repair experiments -- the two ~30B models share one A100 and the
70B gets its own (see ``MODELS``). Edit ``MODELS`` and the grid below
for other sweeps; mark a model ``ollama: True`` to route it through the shared
Ollama GPU server, or give it ``base_url``/``api_key_env`` for a hosted endpoint
(no GPU). Both kinds can appear in one sweep -- submit_jobs.py only launches the
GPU server if some cell needs it.

  python experiments/hpc/generate_configs.py --out-dir generated_configs/
  python experiments/hpc/submit_jobs.py generated_configs/ --dry-run

The instance banks (easy/medium) are generated here too, so the cluster jobs
find them; bank generation is deterministic and LLM-free.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The initial local-model ladder, served by Ollama on A100s. Tags are what
# `ollama pull` fetches. Each model names a ``server`` group: the two ~30B
# models co-reside on one 80GB A100 (~19 + ~22 GB), but deepseek-r1:70b (~43GB)
# gets its OWN card -- all three together (~84GB) exceed 80GB. submit_jobs.py
# launches one Ollama server per distinct group; cells route to their group's.
MODELS = [
    {
        "name": "gemma4-31b",
        "model": "gemma4:31b",
        "ollama": True,
        "server": "a100-pair",
    },
    {
        "name": "qwen3.6-35b",
        "model": "qwen3.6:35b",
        "ollama": True,
        "server": "a100-pair",
    },
    {
        "name": "deepseek-r1-70b",
        "model": "deepseek-r1:70b",
        "ollama": True,
        "server": "a100-r1",
    },
]

DOMAINS = ["blocksworld", "gripper", "logistics"]
PLAN_DIFFICULTIES = ["easy", "medium"]  # these ~30-70B models won't clear hard
PIPELINES = ["lmdl", "pddl", "apb_nl"]

# CPU-only walltimes -- generous, since local inference (esp. the 70B reasoning
# model) is slow and free of our control; the LLM is remote to a shared GPU.
PLAN_WALLTIME = "12:00:00"
REPAIR_WALLTIME = "08:00:00"
SLURM = {"cpus": 8, "mem": "16G"}


def _endpoint_fields(m: dict) -> dict:
    """The endpoint fields for a model spec (ollama or hosted)."""
    if m.get("ollama"):
        # ``server`` names the Ollama GPU group this cell's model lives on.
        return {"ollama": True, "model": m["model"], "server": m["server"]}
    return {
        "ollama": False,
        "model": m["model"],
        "base_url": m["base_url"],
        "api_key_env": m["api_key_env"],
    }


def _cell(name, runner, args, walltime, model, results):
    """Build one cell config dict."""
    cell = {
        "name": name,
        "runner": runner,
        "args": args,
        "output": f"{results}/{name}.jsonl",
        "slurm": {"walltime": walltime, **SLURM},
        **_endpoint_fields(model),
    }
    return cell


def build_cells(results: str, n_instances: int) -> list[dict]:
    """Build the sweep's cell configs.

    :param results: Results root (each cell writes ``<results>/<name>.jsonl``).
    :param n_instances: Problem instances per plan cell.
    :returns: The cell configs.
    """
    cells = []
    for m in MODELS:
        # Plan experiment: one cell per (model, domain, difficulty).
        for domain in DOMAINS:
            for diff in PLAN_DIFFICULTIES:
                name = f"plan__{m['name']}__{domain}__{diff}"
                args = [
                    "--domains",
                    domain,
                    "--difficulty",
                    diff,
                    "--pipelines",
                    *PIPELINES,
                    "--n-instances",
                    str(n_instances),
                    "--n-trials",
                    "1",
                    "--apb-seeds",
                    "1",
                ]
                cells.append(
                    _cell(name, "run_experiment.py", args, PLAN_WALLTIME, m, results)
                )

        # Repair experiment: one cell per model (all domains inside).
        name = f"repair__{m['name']}"
        args = [
            "--domains",
            *DOMAINS,
            "--n-defects",
            "1",
            "--distractors",
            "0",
            "--granularity",
            "full",
            "targeted",
            "--problem-difficulty",
            "easy",
            "--n-instances",
            "5",
        ]
        cells.append(_cell(name, "run_repair.py", args, REPAIR_WALLTIME, m, results))
    return cells


def generate_banks(root: Path) -> None:
    """Generate the instance banks the plan/repair cells reference (LLM-free)."""
    cmd = [
        sys.executable,
        str(ROOT / "experiments" / "generate_instances.py"),
        "--domains",
        *DOMAINS,
        "--difficulties",
        *sorted(set(PLAN_DIFFICULTIES) | {"easy"}),
        "--n",
        "10",
        "--root",
        str(root),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main() -> None:
    """Write the sweep's cell configs and generate the banks they need."""
    ap = argparse.ArgumentParser(description="Generate HPC cell configs + banks")
    ap.add_argument("--out-dir", default="generated_configs")
    ap.add_argument("--results", default="results/hpc")
    ap.add_argument("--n-instances", type=int, default=5)
    ap.add_argument(
        "--skip-banks", action="store_true", help="Do not (re)generate instance banks"
    )
    args = ap.parse_args()

    if not args.skip_banks:
        generate_banks(ROOT / "experiments" / "generated")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = build_cells(args.results, args.n_instances)
    for i, cell in enumerate(cells, start=1):
        (out_dir / f"{i:03d}_{cell['name']}.json").write_text(
            json.dumps(cell, indent=2)
        )
    n_ollama = sum(c["ollama"] for c in cells)
    print(
        f"wrote {len(cells)} cell configs to {out_dir} "
        f"({n_ollama} ollama, {len(cells) - n_ollama} hosted)"
    )


if __name__ == "__main__":
    main()
