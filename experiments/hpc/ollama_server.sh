#!/bin/bash
#SBATCH --job-name=lmdl-ollama
# Log paths are supplied by submit_jobs.py; these are fallbacks for direct sbatch.
#SBATCH --output=logs/ollama_%j.log
#SBATCH --error=logs/ollama_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --constraint=a100-80G
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

# ==============================================================================
# ONE shared Ollama inference server for the LMDL experiments.
#
# Each experiment cell is CPU-bound (schema/PDDL work + forward simulation);
# only the LLM calls need a GPU. So instead of a GPU per cell, ONE A100 hosts
# Ollama and every CPU cell queries it over the cluster network. submit_jobs.py
# launches this first (only if some cell uses a local model), makes the ollama
# cells depend on it, and a cleanup job frees the A100 when they finish.
#
# Passed in via --export by submit_jobs.py:
#   OLLAMA_ENDPOINT_FILE  path to write "<node-ip>:<port>" for the cell jobs
#   RUN_DIR               shared run dir; holds models.txt, and DONE when finished
#
# The three initial models (gemma4:31b, qwen3.6:35b, deepseek-r1:70b) are large;
# they do not all stay resident on one 80GB card, so MAX_LOADED_MODELS keeps the
# two most-recent loaded and Ollama swaps the rest. Cell configs are emitted in
# model order (see generate_configs.py), so same-model requests cluster and
# reloads are rare.
# ==============================================================================

echo "Ollama server job ${SLURM_JOB_ID:-NA} on node $(hostname) — $(date)"
mkdir -p logs

CLUSTER_BASE="${CLUSTER_BASE:-$HOME}"

command -v ollama >/dev/null 2>&1 || { echo "ERROR: 'ollama' not on PATH"; exit 1; }
export OLLAMA_MODELS="${OLLAMA_MODELS:-${CLUSTER_BASE}/ollama_models}"
mkdir -p "${OLLAMA_MODELS}/manifests"

OLLAMA_PORT="${OLLAMA_PORT:-11434}"
export OLLAMA_HOST="0.0.0.0:${OLLAMA_PORT}"   # bind all interfaces for other nodes
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"

echo "Starting Ollama (OLLAMA_HOST=${OLLAMA_HOST}, max_loaded=${OLLAMA_MAX_LOADED_MODELS})..."
ollama serve &
OLLAMA_PID=$!

until curl -s -f -o /dev/null "http://127.0.0.1:${OLLAMA_PORT}"; do echo -n "."; sleep 2; done
echo " Ollama ready."

# Pull every model the configs reference (submit_jobs.py writes one tag per line).
MODELS_FILE="${RUN_DIR:+${RUN_DIR}/models.txt}"
if [[ -n "$MODELS_FILE" && -f "$MODELS_FILE" ]]; then
    mapfile -t MODELS < "$MODELS_FILE"
else
    IFS=',' read -ra MODELS <<< "${OLLAMA_PULL_MODELS:-}"
fi
for m in "${MODELS[@]}"; do
    m="$(echo "$m" | xargs)"; [[ -z "$m" ]] && continue
    echo "Pulling ${m}..."; ollama pull "$m"
done

# Advertise the endpoint (routable IP : port) for the cell jobs.
NODE_IP=$(hostname -i | awk '{print $1}')
ENDPOINT_FILE="${OLLAMA_ENDPOINT_FILE:-./ollama_endpoint.txt}"
mkdir -p "$(dirname "$ENDPOINT_FILE")"
TMP="${ENDPOINT_FILE}.tmp.$$"
echo "${NODE_IP}:${OLLAMA_PORT}" > "$TMP" && mv "$TMP" "$ENDPOINT_FILE"
echo "Endpoint advertised: $(cat "$ENDPOINT_FILE") -> ${ENDPOINT_FILE}"

trap "echo 'Stopping Ollama...'; kill ${OLLAMA_PID} 2>/dev/null; rm -f '$ENDPOINT_FILE'" EXIT

# Serve until the cell array signals completion (cleanup touches DONE) or walltime.
DONE_FILE="${RUN_DIR:+${RUN_DIR}/DONE}"
echo "Serving. Waiting for ${DONE_FILE:-walltime}..."
while true; do
    [[ -n "$DONE_FILE" && -f "$DONE_FILE" ]] && { echo "DONE received."; break; }
    kill -0 "$OLLAMA_PID" 2>/dev/null || { echo "Ollama exited."; break; }
    sleep 30
done
echo "Ollama server shutting down — $(date)"
