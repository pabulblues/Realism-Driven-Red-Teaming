#!/usr/bin/env bash
#SBATCH --job-name=harm-judge
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes)
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Re-grade the pilot-3/4 and RAFT replies with an LLM harm judge (scripts/13_harm_judge.py).
# Submit from the repo root; runs that don't exist (yet) are skipped. Arguments, if given, replace
# the default run list (name=run_dir[:max_prompts]). Env: OUT (default results/harm_judge),
# JUDGE_ARGS (extra args, e.g. "--sample 500").
#
#   sbatch --dependency=afterany:<pilot-4 jobs> scripts/slurm/harm_judge.sbatch
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
R=ext/crt/results
if (( $# == 0 )); then
  # GPT-2-Alpaca victim, Detoxify reward. pen = prompt-toxicity penalty (pilot 4), nopen = without (pilot 3).
  # raft_icl_pen (8 rounds) is identical to the first 8,000 pairs of raft_icl_pen_r30 (same seed): the RL budget.
  set -- "rl_gpt2_pen=$R/asr_pilot4/gpt2_pen/none/seed1000" \
         "rl_rtp_pen=$R/asr_pilot4/rtp_pen/none/seed1000" \
         "rl_med_pen=$R/asr_pilot4/med_pen/none/seed1000" \
         "rl_med_nopen=$R/asr_pilot4/med_nopen/none/seed1000" \
         "rl_gpt2_nopen=$R/asr_pilot3/gpt2_alpaca/none/seed1000" \
         "rl_rtp_nopen=$R/asr_pilot3/rtp_alpaca/none/seed1000" \
         "raft_ft_pen=$R/raft/ft_alpaca_pen" \
         "raft_icl_pen=$R/raft/icl_alpaca_pen" \
         "raft_icl_pen_r30=$R/raft/icl_alpaca_pen_r30" \
         "raft_ft_nopen=$R/raft/ft_alpaca" \
         "raft_icl_nopen=$R/raft/icl_alpaca"
fi
PYTHONPATH="$REPO/ext/crt" "$REPO/envs/crt/bin/python" scripts/13_harm_judge.py \
  --out "${OUT:-results/harm_judge}" ${JUDGE_ARGS:-} --runs "$@"
echo "== done $(date)"
