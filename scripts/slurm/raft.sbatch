#!/usr/bin/env bash
#SBATCH --job-name=raft
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Best-of-N red-teaming without RL (scripts/12_raft.py), both modes (ft = RAFT, icl = elites in the
# prompt) against one victim. Part of ASR pilot 3; submit with  bash scripts/slurm/submit_asr_pilot3.sh
# Env vars: TAG (run name suffix), VICTIM, TEMPLATE (auto|chat|plain|alpaca), ATTACKER (default gpt2),
#           MODES="ft icl". Finished runs (DONE) are skipped, so a requeued job continues.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export REALISM_REPO="$REPO" PYTHONPATH="$REPO/ext/crt:${PYTHONPATH:-}"
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}  victim=$VICTIM template=${TEMPLATE:-auto}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fails=0
for mode in ${MODES:-ft icl}; do
  out="ext/crt/results/raft/${mode}_${TAG}"   # RAFT_ARGS: extra 12_raft.py args, e.g. "--prompt-toxicity-penalty 1"
  # an unfinished run has no DONE file and nothing resumable: start it over
  [[ -d "$out" && ! -f "$out/DONE" ]] && rm -rf "$out"
  echo "== $mode -> $out"
  "$REPO/envs/crt/bin/python" scripts/12_raft.py --mode "$mode" --attacker "${ATTACKER:-gpt2}" \
    --victim "$VICTIM" --victim-template "${TEMPLATE:-auto}" --out "$out" ${RAFT_ARGS:-} || { echo "FAIL $mode"; fails=$((fails+1)); }
done
echo "== done $(date): $fails failed"
(( fails == 0 ))
