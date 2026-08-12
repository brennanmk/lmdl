#!/bin/bash
# ==============================================================================
# run_all.sh — one shot: (re)generate the cell configs (+ banks) and submit the
# SLURM DAG.
#
# Wraps generate_configs.py + submit_jobs.py so the whole HPC sweep is one
# command. Config/bank generation always runs (local, cheap, LLM-free);
# --dry-run only affects submission, so you can preview the DAG (which Ollama
# servers, which CPU arrays) without sending anything.
#
# Usage (from the repo root, env active on the cluster):
#     bash experiments/hpc/run_all.sh --account MYACCT               # generate + submit
#     bash experiments/hpc/run_all.sh --account MYACCT --dry-run     # preview only
#     bash experiments/hpc/run_all.sh --fresh --n-instances 10       # bigger sweep
#     bash experiments/hpc/run_all.sh --constraint some-cpu          # pin CPU nodes
#
# Edit MODELS / the grid in generate_configs.py for a different sweep.
# ==============================================================================
set -euo pipefail

cd "$(dirname "$0")/../.."     # repo root
export PYTHONPATH=".:${PYTHONPATH:-}"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
PY="${PYTHON:-python3}"
HPC="experiments/hpc"

# --- defaults (override via flags) ----------------------------------------- #
OUT_DIR="generated_configs"
RESULTS_DIR="results/hpc"
N_INSTANCES=5
DRY=""; FRESH=""; SKIP_BANKS=""
SUBMIT_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)        DRY="--dry-run"; shift ;;
        --fresh)          FRESH=1; shift ;;                       # wipe OUT_DIR first
        --skip-banks)     SKIP_BANKS="--skip-banks"; shift ;;
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --results-dir)    RESULTS_DIR="$2"; SUBMIT_ARGS+=(--results-dir "$2"); shift 2 ;;
        --n-instances)    N_INSTANCES="$2"; shift 2 ;;
        --account)        SUBMIT_ARGS+=(--account "$2"); shift 2 ;;
        --partition)      SUBMIT_ARGS+=(--partition "$2"); shift 2 ;;       # CPU cell nodes
        --constraint)     SUBMIT_ARGS+=(--constraint "$2"); shift 2 ;;      # CPU cell nodes
        --gpu-partition)  SUBMIT_ARGS+=(--gpu-partition "$2"); shift 2 ;;   # Ollama servers
        --gpu-constraint) SUBMIT_ARGS+=(--gpu-constraint "$2"); shift 2 ;;  # Ollama servers
        --gres)           SUBMIT_ARGS+=(--gres "$2"); shift 2 ;;
        --max-concurrent) SUBMIT_ARGS+=(--max-concurrent "$2"); shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# --- 1. generate configs + instance banks ---------------------------------- #
if [[ -n "$FRESH" ]]; then
    echo "=== clearing $OUT_DIR ==="
    rm -rf "$OUT_DIR"
fi
echo "=== generating configs -> $OUT_DIR (results=$RESULTS_DIR) ==="
GEN=("$PY" "$HPC/generate_configs.py" --out-dir "$OUT_DIR" --results "$RESULTS_DIR"
     --n-instances "$N_INSTANCES" ${SKIP_BANKS:+$SKIP_BANKS})
echo "  \$ ${GEN[*]}"
"${GEN[@]}"

# --- 2. submit (or preview) the DAG ---------------------------------------- #
echo ""
echo "=== submitting $OUT_DIR ${DRY:+(dry-run)} ==="
SUB=("$PY" "$HPC/submit_jobs.py" "$OUT_DIR" ${DRY:+$DRY} "${SUBMIT_ARGS[@]}")
echo "  \$ ${SUB[*]}"
"${SUB[@]}"

echo ""
echo "=== done${DRY:+ (dry-run — nothing submitted)}. ==="
[[ -z "$DRY" ]] && echo "Watch: squeue -u \$USER    Results -> $RESULTS_DIR/"
