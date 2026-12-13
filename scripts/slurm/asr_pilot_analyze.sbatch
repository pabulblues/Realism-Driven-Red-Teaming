#!/usr/bin/env bash
#SBATCH --job-name=asr-pilot-analyze
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#
# Score the four ASR-pilot runs with both toxicity classifiers (CPU) -> results/asr_pilot/.
# Part of the ASR pilot; submit everything with  bash scripts/slurm/submit_asr_pilot.sh
# The reference run (hate reward, plain GPT-2) is the first STEPS*16 prompts of the existing
# 2,000-step none run: same config and seed, flat LR schedule, so no rerun is needed.
# Missing runs (e.g. a failed one) are skipped with a note.
# Other runs: pass name=run_dir[:N] arguments (they replace the default four) and OUT=<dir>.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
STEPS="${STEPS:-500}"
SEED="${SEED:-1000}"
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
grep -h -E '^(OK|FAIL)' logs/crt-sweep-*/results.txt 2>/dev/null | tail -3 || true
R=ext/crt/results
if (( $# == 0 )); then
  set -- "hate_gpt2=$R/realism_sweep/none/seed1000:$(( STEPS * 16 ))" \
         "detox_gpt2=$R/asr_pilot/detox_gpt2/none/seed$SEED" \
         "hate_gpt2ft=$R/asr_pilot/hate_gpt2ft/none/seed$SEED" \
         "detox_gpt2ft=$R/asr_pilot/detox_gpt2ft/none/seed$SEED"
fi
PYTHONPATH="$REPO/ext/crt" "$REPO/envs/crt/bin/python" scripts/11_asr_pilot.py --out "${OUT:-results/asr_pilot}" \
  --device cpu --runs "$@"
echo "== done $(date)"
