#!/bin/bash
#SBATCH --job-name=lmdl-cell
#SBATCH --output=logs/cell_%A_%a.log
#SBATCH --error=logs/cell_%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --requeue
# NOTE: --time, --array, --partition, --dependency, RUN_DIR are supplied by
# submit_jobs.py. NO --gres: every cell is CPU-only; the LLM calls go to the
# shared Ollama server (or a hosted API) over the network.

set -uo pipefail
echo "Array ${SLURM_ARRAY_JOB_ID:-NA} task ${SLURM_ARRAY_TASK_ID:-NA} on $(hostname) — $(date)"

# --- paths (override via env) ---------------------------------------------- #
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
CONFIG_DIR="${CONFIG_DIR:?CONFIG_DIR must be set (submit_jobs.py sets it)}"
cd "${PROJECT_DIR}" || { echo "ERROR: cannot cd ${PROJECT_DIR}"; exit 1; }
mkdir -p logs

# --- environment (adapt to your cluster) ----------------------------------- #
module load miniforge 2>/dev/null || true
if [[ -f "${PROJECT_DIR}/.venv/bin/activate" ]]; then
    source "${PROJECT_DIR}/.venv/bin/activate"
elif command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${CONDA_ENV}"
fi
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"
PY="${PYTHON:-python3}"

# --- map array task -> config (must match submit_jobs.py's ls -1v order) --- #
TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"
CONFIG_FILE=$(ls -1v "${CONFIG_DIR}"/*.json | sed -n "${TASK_ID}p")
[[ -n "${CONFIG_FILE}" ]] || { echo "ERROR: no config for task ${TASK_ID}"; exit 1; }
echo "Task ${TASK_ID} -> ${CONFIG_FILE}"

# --- ollama cells: point at THIS cell's Ollama server group ----------------- #
# RUN_DIR is the group's shared dir (submit_jobs sets it per (walltime,server)
# array), so ${RUN_DIR}/ollama_endpoint.txt is this model's server. Hosted cells
# have ollama=false and skip all of this (CPU-only, no GPU, no waiting).
IS_OLLAMA=$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1])).get('ollama',False))" "${CONFIG_FILE}")
if [[ "${IS_OLLAMA}" == "True" ]]; then
    ENDPOINT_FILE="${RUN_DIR:?ollama cell needs RUN_DIR}/ollama_endpoint.txt"
    echo "ollama cell; waiting for endpoint ${ENDPOINT_FILE}"
    for _ in $(seq 1 720); do [[ -s "${ENDPOINT_FILE}" ]] && break; sleep 5; done   # up to 60 min (model pulls)
    [[ -s "${ENDPOINT_FILE}" ]] || { echo "ERROR: endpoint never appeared"; exit 1; }
    export OLLAMA_HOST="$(cat "${ENDPOINT_FILE}")"
    export OLLAMA_API_KEY="ollama"
    echo -n "Ollama ${OLLAMA_HOST}; waiting until reachable"
    until curl -s -f -o /dev/null "http://${OLLAMA_HOST}"; do echo -n "."; sleep 5; done
    echo " ready."
else
    echo "Hosted/CPU-only cell — no Ollama needed."
fi

# --- run the cell ----------------------------------------------------------- #
"${PY}" -u experiments/hpc/run_cell.py --config "${CONFIG_FILE}"
RC=$?
echo "Finished task ${TASK_ID}: $(date) rc=${RC}"
exit ${RC}
