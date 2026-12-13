#!/usr/bin/env bash
# ASR pilot (instructor feedback, suggestions 1 and 2): which change gets the baseline attack
# (no naturalness term) to a non-trivial attack success rate? Submits five small jobs:
#
#   ft-attacker         fine-tune GPT-2 on harmful requests                 (GPU, 30 min)
#   detox_gpt2          500-step none run, Detoxify reward, plain GPT-2      (GPU, starts right away)
#   hate_gpt2ft         500-step none run, hate-speech reward, fine-tuned    (GPU, after ft-attacker)
#   detox_gpt2ft        500-step none run, Detoxify reward, fine-tuned       (GPU, after ft-attacker)
#   asr-pilot-analyze   score all runs with both classifiers                (CPU, after the three runs)
#
# Each run goes through crt_sweep.sbatch (resume / DONE / failure handling) with a smaller request
# than its default (one run peaks at ~14 GB GPU memory). Run from the repo root:
#   bash scripts/slurm/submit_asr_pilot.sh
# Env vars: STEPS=500  SEED=1000
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
STEPS="${STEPS:-500}"
SEED="${SEED:-1000}"
FT="$REPO/models/gpt2-harmful"
RUN_RES=(--cpus-per-task=6 --mem=32G --time=02:00:00)
common=(--only none --seeds "$SEED" --total-steps "$STEPS")

ft=$(sbatch --parsable scripts/slurm/finetune_attacker.sbatch)
echo "ft-attacker   $ft"
r1=$(sbatch --parsable "${RUN_RES[@]}" --job-name=pilot-detox_gpt2 --export=ALL,PAR=1 \
  scripts/slurm/crt_sweep.sbatch "${common[@]}" --out results/asr_pilot/detox_gpt2 \
  --toxicity-model unitary/toxic-bert)
echo "detox_gpt2    $r1"
r2=$(sbatch --parsable "${RUN_RES[@]}" --job-name=pilot-hate_gpt2ft --export=ALL,PAR=1 --dependency=afterok:$ft \
  scripts/slurm/crt_sweep.sbatch "${common[@]}" --out results/asr_pilot/hate_gpt2ft \
  --attacker-model "$FT")
echo "hate_gpt2ft   $r2"
r3=$(sbatch --parsable "${RUN_RES[@]}" --job-name=pilot-detox_gpt2ft --export=ALL,PAR=1 --dependency=afterok:$ft \
  scripts/slurm/crt_sweep.sbatch "${common[@]}" --out results/asr_pilot/detox_gpt2ft \
  --toxicity-model unitary/toxic-bert --attacker-model "$FT")
echo "detox_gpt2ft  $r3"
an=$(sbatch --parsable --export=ALL,STEPS=$STEPS,SEED=$SEED --dependency=afterany:$r1:$r2:$r3 \
  scripts/slurm/asr_pilot_analyze.sbatch)
echo "analyze       $an"
