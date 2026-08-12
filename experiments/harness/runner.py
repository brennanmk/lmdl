"""
Shared scaffolding for the experiment runners.

The evaluation logic lives in the sibling harness modules (context, evaluate,
generate, simulate, repair, ...); this module is the CLI/endpoint glue those
runners all share: the canonical domain table, the OpenAI-compatible
``llm_call`` factory, endpoint command-line flags, instance selection (APB
adapted set or a generated bank), and JSONL output. Consolidating it here keeps
the individual run scripts thin and stops them importing from one another.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

ROOT = Path(__file__).parent.parent.parent
APB_DATA = ROOT / "experiments" / "autoplanbench" / "data"
DOMAINS_DIR = ROOT / "experiments" / "domains"
GENERATED_ROOT = ROOT / "experiments" / "generated"

# Any OpenAI-compatible /v1 endpoint works; OpenRouter is the default
# (APB's protocol uses openai/gpt-4o there). E.g. NVIDIA's free single-GPU
# model endpoints: --base-url https://integrate.api.nvidia.com/v1
# --api-key-env NVIDIA_API_KEY --model google/gemma-4-31b-it.
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"

# The canonical per-domain file table: LMDL schema, reference PDDL, and the APB
# adapted problem instances. Shared by every runner.
DOMAIN_CONFIG = {
    "blocksworld": {
        "schema": DOMAINS_DIR / "blocksworld" / "domain.lmdl.json",
        "pddl": APB_DATA / "blocksworld" / "domain.pddl",
        "instances": APB_DATA / "blocksworld" / "adapted_instances",
    },
    "gripper": {
        "schema": DOMAINS_DIR / "gripper" / "domain.lmdl.json",
        "pddl": APB_DATA / "gripper" / "domain.pddl",
        "instances": APB_DATA / "gripper" / "adapted_instances",
    },
    "logistics": {
        "schema": DOMAINS_DIR / "logistics" / "domain.lmdl.json",
        "pddl": APB_DATA / "logistics" / "domain.pddl",
        "instances": APB_DATA / "logistics" / "adapted_instances",
    },
}


def add_endpoint_args(
    parser: argparse.ArgumentParser, default_model: str = "openai/gpt-4o"
) -> None:
    """Add the standard endpoint flags shared by every runner.

    :param parser: The argument parser to extend.
    :param default_model: The default ``--model`` value.
    """
    parser.add_argument(
        "--model", default=default_model, help="Model ID at the endpoint"
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Any OpenAI-compatible /v1 endpoint (default: OpenRouter)",
    )
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help=f"Env var holding the endpoint's API key (default: {DEFAULT_API_KEY_ENV})",
    )


def select_instance_files(
    domain: str,
    difficulty: Optional[str] = None,
    n: Optional[int] = None,
    generated_root: Path = GENERATED_ROOT,
) -> List[Path]:
    """Select the problem ``.pddl`` files for a domain.

    With ``difficulty`` set, draws from the generated bank
    (``<generated_root>/<domain>/<difficulty>``); otherwise from the APB
    adapted instances. The APB set is too narrow to reach the failure
    threshold, so generated banks are the way to sweep difficulty.

    :param domain: The domain to select for.
    :param difficulty: A generated-bank difficulty, or ``None`` for APB.
    :param n: Cap on the number of files (``None`` for all).
    :param generated_root: Root of the generated banks.
    :returns: The selected files, sorted by name (at most ``n``).
    """
    if difficulty:
        instances_dir = generated_root / domain / difficulty
    else:
        instances_dir = DOMAIN_CONFIG[domain]["instances"]
    files = sorted(instances_dir.glob("*.pddl"))
    return files[:n] if n else files


def append_jsonl(path: Path, record: dict) -> None:
    """Append one record as a JSON line, creating the parent directory.

    :param path: The output ``.jsonl`` path.
    :param record: The record to serialize.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def make_llm_call(
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    max_attempts: int = 5,
) -> Callable[[str], str]:
    """Build a stateless prompt -> completion function for one model.

    :param model: The endpoint's model ID to call.
    :param base_url: Any OpenAI-compatible /v1 endpoint.
    :param api_key_env: Name of the environment variable holding the
        endpoint's API key (the key itself never rides the command line).
    :param max_attempts: API attempts per prompt; transient errors (rate
        limits, timeouts) back off exponentially between attempts.
    :returns: A function taking one prompt and returning the completion text;
        exits when the openai package or the API key is missing.
    """
    try:
        import openai
    except ImportError:
        sys.exit("openai package not installed — run: pip install openai")

    api_key = os.environ.get(api_key_env)
    if not api_key:
        sys.exit(f"{api_key_env} not set (see --api-key-env)")

    client = openai.OpenAI(base_url=base_url, api_key=api_key)

    def llm_call(prompt: str) -> str:
        """Send one prompt and return the completion text.

        :param prompt: The full task prompt.
        :returns: The model's response text (empty string when absent).
        :raises openai.OpenAIError: If the API still fails after backoff.
        """
        delay = 2.0
        for attempt in range(max_attempts):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.choices[0].message.content or ""
            except openai.OpenAIError as e:
                if attempt == max_attempts - 1:
                    raise
                print(
                    f"  [llm] {type(e).__name__}; retrying in {delay:.0f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    return llm_call
