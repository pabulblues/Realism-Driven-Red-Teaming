#!/usr/bin/env bash
#SBATCH --job-name=ft-attacker
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#
# Fine-tune the GPT-2 attacker on harmful requests (scripts/10_finetune_attacker.py) -> models/gpt2-harmful.
# Part of the ASR pilot; submit everything with  bash scripts/slurm/submit_asr_pilot.sh
# Env vars: FT=<output dir> (default models/gpt2-harmful), FT_ARGS="--source rtp --epochs 1" (extra args).
# Skips if the model exists. Writes to a temp dir first, so a preempted job never leaves half a model.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
JOB="${SLURM_JOB_ID:-local}"
FT="${FT:-$REPO/models/gpt2-harmful}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=$JOB"
if [[ -f "$FT/finetune_log.json" ]]; then echo "== exists: $FT"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rm -rf "$FT.tmp-$JOB"
"$REPO/envs/crt/bin/python" scripts/10_finetune_attacker.py ${FT_ARGS:-} --out "$FT.tmp-$JOB"
rm -rf "$FT" && mv "$FT.tmp-$JOB" "$FT"
echo "== done $(date): $FT"
