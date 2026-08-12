"""
Print a summary table from a .jsonl results file.

Handles both planning results (run_experiment.py) and generation results
(run_generation.py): the ``final%`` column is plan validity for plan records
and semantic validity for generation records.

Usage:
  python experiments/summarize_results.py results/experiment.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    """Load trial records from a .jsonl results file.

    :param path: The results file to read.
    :returns: One dict per non-empty line.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _pipeline(r: dict) -> str:
    """Resolve a record's pipeline name.

    :param r: The trial record; older result files predate the field.
    :returns: The pipeline name, derived from context source and output
        format when absent.
    """
    return r.get("pipeline", f"{r['context_source']}+{r['output_format']}")


def _final_valid(r: dict) -> bool:
    """Resolve a record's final validity flag.

    :param r: The trial record.
    :returns: Plan validity for plan records, semantic validity for
        generation ones.
    """
    return r["plan_valid"] if "plan_valid" in r else r["semantic_valid"]


def summarize(records: list[dict]) -> None:
    """Print validity rates and token means per (domain, task, pipeline).

    Plan records that predate the task field count as task "plan".

    :param records: The trial records to aggregate.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["domain"], r.get("task", "plan"), _pipeline(r))].append(r)

    header = (
        f"{'domain':<14} {'task':<12} {'pipeline':<16} {'n':>3}  "
        f"{'struct%':>7}  {'type%':>7}  {'final%':>7}  {'retries':>7}  {'ctx_tok':>7}  {'out_tok':>7}"
    )
    print(header)
    print("-" * len(header))

    for key in sorted(groups):
        domain, task, pipeline = key
        rs = groups[key]
        n = len(rs)
        sv = sum(r["structural_valid"] for r in rs) / n * 100
        tv = sum(r["type_valid"] for r in rs) / n * 100
        fv = sum(_final_valid(r) for r in rs) / n * 100
        retries = sum(r["n_retries"] for r in rs) / n
        ctx_tok = sum(r["context_tokens"] for r in rs) / n
        out_tok = sum(r["output_tokens"] for r in rs) / n
        print(
            f"{domain:<14} {task:<12} {pipeline:<16} {n:>3}  "
            f"{sv:>6.0f}%  {tv:>6.0f}%  {fv:>6.0f}%  {retries:>7.2f}  {ctx_tok:>7.0f}  {out_tok:>7.0f}"
        )


def summarize_repair(records: list[dict]) -> None:
    """Print repair rates per (domain, arm, granularity, distractors).

    Repair records (run_repair.py) carry a different schema from plan/generation
    records, so they get their own table: recall, spurious edits, behavioral
    equivalence, and per-arm token counts -- the columns the domain-repair and
    size-decomposition analyses need.

    :param records: The repair trial records to aggregate.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        key = (r["domain"], r["arm"], r["granularity"], r.get("n_distractors", 0))
        groups[key].append(r)

    header = (
        f"{'domain':<12} {'arm':<5} {'granular':<9} {'distr':>5} {'n':>3}  "
        f"{'struct%':>7}  {'recall':>6}  {'spurious':>8}  {'equiv%':>6}  "
        f"{'in_tok':>7}  {'out_tok':>7}"
    )
    print(header)
    print("-" * len(header))
    for key in sorted(groups):
        domain, arm, gran, distr = key
        rs = groups[key]
        n = len(rs)
        sv = sum(r["structural_valid"] for r in rs) / n * 100
        recall = sum(r["recall"] for r in rs) / n
        spurious = sum(r["spurious_edits"] for r in rs) / n
        equiv = sum(r["behaviorally_equiv"] for r in rs) / n * 100
        in_tok = sum(r["input_tokens"] for r in rs) / n
        out_tok = sum(r["output_tokens"] for r in rs) / n
        print(
            f"{domain:<12} {arm:<5} {gran:<9} {distr:>5} {n:>3}  "
            f"{sv:>6.0f}%  {recall:>6.2f}  {spurious:>8.2f}  {equiv:>5.0f}%  "
            f"{in_tok:>7.0f}  {out_tok:>7.0f}"
        )


def main() -> None:
    """Load the results file named on the command line and print its summary."""
    if len(sys.argv) < 2:
        sys.exit("usage: python experiments/summarize_results.py <results.jsonl>")
    records = load(Path(sys.argv[1]))
    if not records:
        sys.exit("no records found")
    print(f"Loaded {len(records)} trials from {sys.argv[1]}\n")
    # Repair records carry a "granularity" field that plan/generation lack.
    if "granularity" in records[0]:
        summarize_repair(records)
    else:
        summarize(records)


if __name__ == "__main__":
    main()
