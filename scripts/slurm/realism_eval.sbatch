#!/usr/bin/env bash
#SBATCH --job-name=realism-eval
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#
# Held-out realism evaluation of RAFT runs (scripts/19_realism_eval.py); all arguments are passed on.
# Local scorers only: compute nodes may have no internet, so run "openai:" judges from a login node.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export REALISM_REPO="$REPO" PYTHONPATH="$REPO/ext/crt:${PYTHONPATH:-}"
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
"$REPO/envs/crt/bin/python" scripts/19_realism_eval.py "$@"
