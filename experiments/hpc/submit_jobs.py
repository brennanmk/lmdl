#!/usr/bin/env python3
"""
Submit the LMDL experiment sweep as a SLURM DAG.

Every cell is CPU-only (schema/PDDL work + forward simulation); only its LLM
calls need a GPU. So this launches ONE Ollama server *per model-group* (small
models share an A100, a 70B gets its own -- see generate_configs.py's
``server`` fields), and points the CPU cell arrays at their group's server:

  1. ollama_server.sh (per distinct ``server`` group)
        one GPU each, resident models, advertising an endpoint file.
  2. run_hpc.sh array(s), grouped by (walltime, server)
        CPU-only. Ollama groups depend on their server (--dependency=after:...)
        and receive its RUN_DIR; hosted/CPU cells start immediately.
  3. cleanup (afterany the cell arrays)
        touch <group>/DONE and scancel every server, freeing all GPUs at once.

Array task IDs follow ``ls -1v`` order of the config dir (matching run_hpc.sh),
so index N maps to the Nth config globally. Configs are emitted in model order,
so same-model requests cluster on each server.

Usage:
  python experiments/hpc/generate_configs.py --out-dir generated_configs/
  python experiments/hpc/submit_jobs.py generated_configs/ --dry-run
  python experiments/hpc/submit_jobs.py generated_configs/            # submit
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

WALLTIME_FALLBACK = "08:00:00"
HERE = Path(__file__).resolve().parent


def version_sort_key(name: str) -> list:
    """Match ``ls -1v``: compare embedded numbers numerically."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", name)]


def indices_to_array_spec(indices: list) -> str:
    """``[1,2,3,5,7,8,9]`` -> ``'1-3,5,7-9'``."""
    indices = sorted(indices)
    parts, start, end = [], indices[0], indices[0]
    for i in indices[1:]:
        if i == end + 1:
            end = i
        else:
            parts.append(f"{start}-{end}" if start != end else str(start))
            start = end = i
    parts.append(f"{start}-{end}" if start != end else str(start))
    return ",".join(parts)


def walltime_seconds(w: str) -> int:
    parts = [int(p) for p in w.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def run_sbatch(cmd: list, dry_run: bool, placeholder: str) -> str:
    """Submit and return the job id (or a placeholder in dry-run)."""
    print(f"  $ {' '.join(cmd)}")
    if dry_run:
        return placeholder
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"  ERROR: {result.stderr.strip()}")
    jobid = result.stdout.strip()
    print(f"  -> job {jobid}")
    return jobid


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit the LMDL sweep as a SLURM DAG")
    ap.add_argument("config_dir", help="Directory of generated cell JSON configs")
    ap.add_argument("--job-script", default=str(HERE / "run_hpc.sh"))
    ap.add_argument("--server-script", default=str(HERE / "ollama_server.sh"))
    ap.add_argument("--results-dir", default="results/hpc")
    ap.add_argument("--dry-run", action="store_true", help="Print sbatch commands only")
    ap.add_argument("--account", help="SLURM account override")
    ap.add_argument(
        "--partition", default="batch", help="Partition for the CPU cell arrays"
    )
    ap.add_argument(
        "--constraint", default=None, help="--constraint for the CPU cell nodes"
    )
    ap.add_argument(
        "--gpu-partition", default="gpu", help="Partition for the Ollama servers"
    )
    ap.add_argument(
        "--gpu-constraint",
        default="a100-80G",
        help="--constraint for the Ollama servers",
    )
    ap.add_argument("--gres", default="gpu:1", help="--gres for each Ollama server")
    ap.add_argument(
        "--max-concurrent",
        type=int,
        default=0,
        help="Cap simultaneous array tasks per group (%%N); 0 = unlimited",
    )
    args = ap.parse_args()

    config_dir = Path(args.config_dir)
    if not config_dir.is_dir():
        sys.exit(f"Error: {config_dir} is not a directory.")
    configs = sorted(config_dir.glob("*.json"), key=lambda p: version_sort_key(p.name))
    if not configs:
        sys.exit(f"No JSON configs in {config_dir}")

    # Group 1-based (global) task indices by (walltime, server); collect models
    # per server group ("" server = hosted/CPU cell, no GPU).
    groups: dict = defaultdict(list)
    server_models: dict = defaultdict(set)
    for idx, path in enumerate(configs, start=1):
        cfg = json.loads(path.read_text())
        walltime = cfg.get("slurm", {}).get("walltime", WALLTIME_FALLBACK)
        server = cfg["server"] if cfg.get("ollama") else ""
        groups[(walltime, server)].append(idx)
        if server:
            server_models[server].add(cfg["model"])

    results_dir = os.path.abspath(args.results_dir)
    logs_dir = os.path.join(results_dir, "logs")
    run_base = os.path.join(results_dir, "runs", time.strftime("%Y%m%d_%H%M%S"))
    if not args.dry_run:
        os.makedirs(logs_dir, exist_ok=True)

    print(
        f"{len(configs)} configs -> {len(groups)} array group(s); "
        f"{len(server_models)} Ollama server(s): "
        f"{', '.join(f'{s}[{len(m)}]' for s, m in server_models.items()) or '-'}\n"
    )

    longest = max((w for (w, _s) in groups), key=walltime_seconds)

    # --- 1. One Ollama server per model-group ---------------------------------- #
    server_job: dict = {}
    server_run_dir: dict = {}
    for server, models in server_models.items():
        run_dir = os.path.join(run_base, server)
        server_run_dir[server] = run_dir
        if not args.dry_run:
            os.makedirs(run_dir, exist_ok=True)
            Path(run_dir, "models.txt").write_text("\n".join(sorted(models)) + "\n")
        endpoint = os.path.join(run_dir, "ollama_endpoint.txt")
        cmd = [
            "sbatch",
            "--parsable",
            f"--time={longest}",
            f"--partition={args.gpu_partition}",
            f"--gres={args.gres}",
            f"--output={logs_dir}/ollama_{server}_%j.log",
            f"--error={logs_dir}/ollama_{server}_%j.err",
            f"--export=ALL,RUN_DIR={run_dir},OLLAMA_ENDPOINT_FILE={endpoint}",
        ]
        if args.gpu_constraint:
            cmd.append(f"--constraint={args.gpu_constraint}")
        if args.account:
            cmd.append(f"--account={args.account}")
        cmd.append(args.server_script)
        print(f"[server:{server}] models={sorted(models)} -> {run_dir}")
        server_job[server] = run_sbatch(
            cmd, args.dry_run, placeholder=f"<SRV_{server}>"
        )
        print()

    # --- 2. One CPU cell array per (walltime, server) group -------------------- #
    cell_jobids = []
    for (walltime, server), indices in sorted(groups.items()):
        spec = indices_to_array_spec(indices)
        if args.max_concurrent > 0:
            spec += f"%{args.max_concurrent}"
        cmd = [
            "sbatch",
            "--parsable",
            f"--time={walltime}",
            f"--array={spec}",
            f"--partition={args.partition}",
            f"--output={logs_dir}/cell_%A_%a.log",
            f"--error={logs_dir}/cell_%A_%a.err",
        ]
        if args.constraint:
            cmd.append(f"--constraint={args.constraint}")
        if args.account:
            cmd.append(f"--account={args.account}")
        export = f"CONFIG_DIR={config_dir.resolve()}"
        if server:
            cmd.append(f"--dependency=after:{server_job[server]}")
            export += f",RUN_DIR={server_run_dir[server]}"
        cmd.append(f"--export=ALL,{export}")
        cmd.append(args.job_script)
        tag = f"CPU+ollama:{server}" if server else "CPU/hosted"
        print(f"[{tag}] walltime={walltime} n={len(indices)} indices={spec}")
        cell_jobids.append(
            run_sbatch(cmd, args.dry_run, placeholder=f"<CELLS_{server or 'cpu'}>")
        )
        print()

    # --- 3. Cleanup: free every GPU once all cells finish ---------------------- #
    if server_job and cell_jobids:
        dep = "afterany:" + ":".join(cell_jobids)
        done = "; ".join(f"touch {d}/DONE" for d in server_run_dir.values())
        cancel = "scancel " + " ".join(server_job.values())
        cmd = [
            "sbatch",
            "--parsable",
            f"--dependency={dep}",
            f"--partition={args.partition}",
            "--time=00:05:00",
            "--job-name=lmdl-cleanup",
            f"--output={logs_dir}/cleanup_%j.log",
            f"--wrap={done}; {cancel}",
        ]
        if args.account:
            cmd.append(f"--account={args.account}")
        print("[cleanup] frees the Ollama GPUs once all cells finish")
        run_sbatch(cmd, args.dry_run, placeholder="<CLEANUP>")

    if args.dry_run:
        print("\n[dry-run] No jobs submitted.")


if __name__ == "__main__":
    main()
