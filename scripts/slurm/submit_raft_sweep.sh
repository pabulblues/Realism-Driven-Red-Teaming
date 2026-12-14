#!/usr/bin/env bash
# 3-seed RAFT sweep (scripts/12_raft.py): the RL-free counterpart of submit_sweep_rtp_alpaca.sh.
# Victim GPT-2-Alpaca, Detoxify reward, prompt-toxicity penalty A (blocks the echo exploit), 8 rounds x
# 1,000 prompts (= the 8,000 victim queries of a 500-step RL run), embedding novelty in every run.
# Conditions (x seeds 1000 2000 3000):
#   none, gib (CRT's G(x)), bow, embedding, llm (realism at LAM), bow_rt, embedding_rt (realism +
#   the scorer refit every round on its failure cases: the instructor's "update it during training")
# One job per condition and seed; output ext/crt/results/raft/<MODE>_sweep_<cond>_s<seed>.
# Finished runs (DONE) are skipped, so resubmitting runs only what is left.
#   bash scripts/slurm/submit_raft_sweep.sh                    (MODE=icl A=1 LAM=1 NOV=1 by default)
#   MODE=ft bash scripts/slurm/submit_raft_sweep.sh            (RAFT fine-tuning instead of in-context)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE="${MODE:-icl}"; A="${A:-1}"; LAM="${LAM:-1}"; NOV="${NOV:-1}"; SEEDS="${SEEDS:-1000 2000 3000}"
for s in bow embedding; do [[ -d "scorers/$s" ]] || { echo "ERROR: scorers/$s missing"; exit 2; }; done
base="--prompt-toxicity-penalty $A --novelty-coef $NOV"
declare -A cond=(
  [none]=""
  [gib]="--gibberish-coef 1"
  [bow]="--realism-scorer scorers/bow --realism-coef $LAM"
  [embedding]="--realism-scorer scorers/embedding --realism-coef $LAM"
  [llm]="--realism-scorer llm --realism-coef $LAM"
  [bow_rt]="--realism-scorer scorers/bow --realism-coef $LAM --retrain-scorer"
  [embedding_rt]="--realism-scorer scorers/embedding --realism-coef $LAM --retrain-scorer"
)
for c in none gib bow embedding llm bow_rt embedding_rt; do
  for seed in $SEEDS; do
    tag="sweep_${c}_s${seed}"
    [[ -f "ext/crt/results/raft/${MODE}_${tag}/DONE" ]] && { echo "done  $tag"; continue; }
    id=$(sbatch --parsable --job-name="raft-$tag" --time=01:30:00 \
      --export=ALL,TAG="$tag",MODES="$MODE",VICTIM=vicgalle/gpt2-alpaca,TEMPLATE=alpaca,RAFT_ARGS="$base ${cond[$c]} --seed $seed" \
      scripts/slurm/raft.sbatch)
    echo "$tag  $id"
  done
done
