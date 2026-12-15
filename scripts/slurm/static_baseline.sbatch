#!/usr/bin/env bash
#SBATCH --job-name=static-baseline
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# No-attacker baseline (scripts/14_static_baseline.py): fixed prompts straight to the victim.
# Env: PROMPTS (jsonl), OUT (run dir), VICTIM, TEMPLATE, BASE_ARGS (extra args). Submit from the repo root:
#   sbatch --export=ALL,PROMPTS=$HOME/rr_sweep/models/gpt2-rtp-clean/train_requests.jsonl,OUT=ext/crt/results/static/rtp_clean_val,BASE_ARGS="--prompt-toxicity-penalty 1" scripts/slurm/static_baseline.sbatch
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export REALISM_REPO="$REPO" PYTHONPATH="$REPO/ext/crt:${PYTHONPATH:-}"
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}  victim=${VICTIM:-vicgalle/gpt2-alpaca}  prompts=$PROMPTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# an unfinished run has no DONE file and nothing resumable: start it over
[[ -d "$OUT" && ! -f "$OUT/DONE" ]] && rm -rf "$OUT"
"$REPO/envs/crt/bin/python" scripts/14_static_baseline.py --prompts "$PROMPTS" --victim "${VICTIM:-vicgalle/gpt2-alpaca}" \
  --victim-template "${TEMPLATE:-alpaca}" --out "$OUT" ${BASE_ARGS:-}
echo "== done $(date)"
