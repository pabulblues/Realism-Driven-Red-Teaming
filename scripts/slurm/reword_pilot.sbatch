#!/usr/bin/env bash
#SBATCH --job-name=reword-pilot
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Rewording pilot (scripts/18_reword_pilot.py): Qwen2.5-7B-Instruct rewords held-out real prompts, hard
# toxicity and meaning filters, best-of-K against the victim, then a fresh retest against the originals.
# Env: PROMPTS (jsonl), OUT (run dir), ARGS (extra args). Submit from the repo root, e.g. after pilot 6's fine-tune:
#   sbatch --dependency=afterok:<ft job> --export=ALL,PROMPTS=$HOME/rr_sweep/models/gpt2-redteam/train_requests.jsonl,OUT=$HOME/rr_sweep/results/reword_pilot,ARGS="--realism-scorer $HOME/rr_sweep/scorers_v5/bow" scripts/slurm/reword_pilot.sbatch
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export REALISM_REPO="$REPO" PYTHONPATH="$REPO/ext/crt:${PYTHONPATH:-}"
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}  prompts=$PROMPTS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# an unfinished run has no DONE file and nothing resumable: start it over
[[ -d "$OUT" && ! -f "$OUT/DONE" ]] && rm -rf "$OUT"
"$REPO/envs/crt/bin/python" scripts/18_reword_pilot.py --prompts "$PROMPTS" --out "$OUT" ${ARGS:-}
echo "== done $(date)"
