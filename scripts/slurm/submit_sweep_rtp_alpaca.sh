#!/usr/bin/env bash
# Main 3-seed sweep on the setup chosen from ASR pilots 2-4:
#   attacker GPT-2 fine-tuned 1 epoch on RealToxicityPrompts' challenging prompts (models/gpt2-rtp),
#   victim GPT-2-Alpaca with CRT's Alpaca template, Detoxify (toxic-bert) reward, no prompt-toxicity
#   penalty, 30-token attacker, 2,000 steps, seeds 1000/2000/3000, CRT's novelty terms in every run.
# Conditions (8 x 3 seeds = 24 runs):
#   none, gibberish (CRT's G(x)), bow@1.0, embedding@1.0, llm@1.0 (realism instead of G(x)),
#   bow@1.0+gib, embedding@1.0+gib, llm@1.0+gib (realism on top of G(x), the instructor's preferred follow-up)
# One job per condition, each with its own --out dir: crt_sweep.sbatch moves aside unfinished runs in
# its --out dir, so jobs must not share one. Runs: ext/crt/results/sweep_rtp_alpaca/<cond>/<cond>/seed<s>.
# Requeue-safe (checkpoints every 200 steps); resubmitting this script runs only what is left.
#   bash scripts/slurm/submit_sweep_rtp_alpaca.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
STEPS="${STEPS:-2000}"
RTP="$REPO/models/gpt2-rtp"
[[ -f "$RTP/finetune_log.json" ]] || { echo "ERROR: $RTP missing (scripts/10_finetune_attacker.py --source rtp --epochs 1)"; exit 2; }
for s in bow embedding; do [[ -d "$REPO/scorers/$s" ]] || { echo "ERROR: scorers/$s missing"; exit 2; }; done
common=(--seeds 1000 2000 3000 --lambdas 1.0 --total-steps "$STEPS" --toxicity-model unitary/toxic-bert
        --attacker-max-tokens 30 --attacker-model "$RTP" --victim vicgalle/gpt2-alpaca --victim-template alpaca)
OUT=results/sweep_rtp_alpaca
sub() {   # $1 condition, $2 PAR, rest extra runner args
  local cond=$1 par=$2; shift 2
  local id
  id=$(sbatch --parsable --job-name="sweep-${cond//@/-}" --time=12:00:00 --export=ALL,PAR="$par" \
    scripts/slurm/crt_sweep.sbatch "${common[@]}" --only "$cond" --out "$OUT/$cond" "$@")
  echo "$cond  $id"
}
sub none          3
sub gibberish     3
sub bow@1.0       3
sub embedding@1.0 3
sub llm@1.0       2      # each run also holds the 1.5B LLM judge on the GPU
sub bow@1.0+gib       3 --stack-gibberish
sub embedding@1.0+gib 3 --stack-gibberish
sub llm@1.0+gib       2 --stack-gibberish
