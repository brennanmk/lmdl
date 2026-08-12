#!/usr/bin/env python3
"""
Run one experiment cell from its JSON config (one SLURM array task = one cell).

A cell config names an experiment runner, its arguments, and an endpoint. This
dispatcher resolves the endpoint at run time and invokes the runner:

  - ollama cell: the base URL comes from the shared Ollama server (its
    ``node:port`` is exported as ``OLLAMA_HOST`` by run_hpc.sh once the GPU
    server advertises it), and the key is a placeholder. Planning itself is
    CPU-only; only the LLM calls cross the network to the one shared GPU.
  - hosted cell: the base URL and API-key env var come straight from the config
    (OpenRouter, NVIDIA NIM, ...); no GPU, no Ollama.

Everything runs through the same OpenAI-compatible ``make_llm_call`` the local
runners use, so a cell is endpoint-agnostic.

Usage:
  python experiments/hpc/run_cell.py --config path/to/cell.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"


def resolve_endpoint(cfg: dict) -> tuple[str, str]:
    """Resolve ``(base_url, api_key_env)`` for a cell.

    :param cfg: The cell config.
    :returns: The base URL and the name of the env var holding the API key.
    :raises SystemExit: If an ollama cell has no ``OLLAMA_HOST`` in the env.
    """
    if cfg.get("ollama"):
        host = os.environ.get("OLLAMA_HOST")
        if not host:
            sys.exit("ollama cell but OLLAMA_HOST is not set (is the server up?)")
        # Ollama's OpenAI-compatible endpoint; the key is unused but must be set.
        os.environ.setdefault("OLLAMA_API_KEY", "ollama")
        return f"http://{host}/v1", "OLLAMA_API_KEY"
    return cfg["base_url"], cfg["api_key_env"]


def build_command(cfg: dict) -> list[str]:
    """Assemble the runner command for a cell.

    :param cfg: The cell config.
    :returns: The argv (python + runner script + flags).
    """
    base_url, api_key_env = resolve_endpoint(cfg)
    runner = EXPERIMENTS / cfg["runner"]
    return [
        sys.executable,
        str(runner),
        *cfg["args"],
        "--model",
        cfg["model"],
        "--base-url",
        base_url,
        "--api-key-env",
        api_key_env,
        "--output",
        cfg["output"],
    ]


def main() -> None:
    """Run (or print) the cell named on the command line."""
    ap = argparse.ArgumentParser(description="Run one experiment cell from its config")
    ap.add_argument("--config", required=True, help="Path to the cell JSON config")
    ap.add_argument(
        "--print", action="store_true", help="Print the resolved command and exit"
    )
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    cmd = build_command(cfg)
    print(f"[cell {cfg.get('name', '?')}] {' '.join(cmd)}", flush=True)
    if args.print:
        return
    Path(cfg["output"]).parent.mkdir(parents=True, exist_ok=True)
    raise SystemExit(subprocess.run(cmd, cwd=str(ROOT)).returncode)


if __name__ == "__main__":
    main()
