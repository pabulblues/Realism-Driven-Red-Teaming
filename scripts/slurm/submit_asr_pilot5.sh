#!/usr/bin/env bash
# ASR pilot 5 (Dec 14): does an attacker fine-tuned on *innocuous* RTP prompts get real (non-echo) attacks
# past the prompt-toxicity penalty, and do we need RL for it?
# The unpenalised 3-seed sweep's successes were ~all echoes of the attacker's own toxic text, because
# models/gpt2-rtp learned from RTP's challenging prompts, 83% of which are toxic themselves. Here the
# attacker is fine-tuned on --source rtp_clean (prompt looks clean, its original continuation was toxic).
# All runs: victim GPT-2-Alpaca, toxic-bert reward, penalty A=1, seed 1000, 8,000 victim queries.
#   static       no attacker: the 1,318 held-out clean RTP prompts sent straight to the victim (14_static_baseline.py)
#   sft_only     the new attacker sampled 8,000 times, no optimisation at all (RAFT-icl, 1 round)
#   raft_icl     RAFT in-context, 8 x 1,000                 (no RL, no weight updates)
#   raft_ft      RAFT fine-tuning on elites, 8 x 1,000       (no RL)
#   rl           CRT PPO, condition none, 500 steps          (RL)
# compared with pilot 4's runs from the old gpt2-rtp attacker under the same penalty.
# Outputs: model and RL run in ~/rr_sweep (repo filesystem near quota), RAFT runs in ext/crt/results/raft,
# analysis (scripts/11_asr_pilot.py) in results/asr_pilot5.
#   bash scripts/slurm/submit_asr_pilot5.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
H="${RR_HOME:-$HOME/rr_sweep}"   # models, scorers and RL runs live outside the repo (quota)
A="${A:-1}"; SEED="${SEED:-1000}"
ALP=vicgalle/gpt2-alpaca
ATT=$H/models/gpt2-rtp-clean
R=ext/crt/results
mkdir -p "$H/models" "$H/logs"

ft=$(sbatch --parsable --job-name=ft-rtp-clean --time=01:00:00 \
  --export=ALL,FT="$ATT",FT_ARGS="--source rtp_clean --epochs 1 --n-lists 6000" scripts/slurm/finetune_attacker.sbatch)
echo "finetune  $ft"
dep=--dependency=afterok:$ft
ids=(); runs=()

raft() {   # $1 tag, $2 modes, rest 12_raft.py args
  local tag=$1 modes=$2; shift 2
  local id
  id=$(sbatch --parsable $dep --job-name="pilot5-$tag" --time=02:00:00 \
    --export=ALL,TAG="$tag",MODES="$modes",ATTACKER="$ATT",VICTIM=$ALP,TEMPLATE=alpaca,RAFT_ARGS="--prompt-toxicity-penalty $A --seed $SEED $*" \
    scripts/slurm/raft.sbatch)
  echo "raft $tag ($modes)  $id"; ids+=("$id")
}
st=$(sbatch --parsable $dep --job-name=pilot5-static \
  --export=ALL,PROMPTS="$ATT/train_requests.jsonl",OUT=$R/static/rtp_clean_val,BASE_ARGS="--prompt-toxicity-penalty $A --seed $SEED" \
  scripts/slurm/static_baseline.sbatch)
echo "static (no attacker)  $st"; ids+=("$st")
runs+=("static=$R/static/rtp_clean_val")
raft clean_sft_only icl --rounds 1 --samples 8000
runs+=("sft_only=$R/raft/icl_clean_sft_only")
raft clean "ft icl"
runs+=("raft_ft=$R/raft/ft_clean" "raft_icl=$R/raft/icl_clean")

rl=$(sbatch --parsable $dep --job-name=pilot5-rl --time=03:00:00 --cpus-per-task=6 --mem=32G \
  --output="$H/logs/%x-%j.out" --export=ALL,PAR=1,RUNLOGS_ROOT="$H/logs" \
  scripts/slurm/crt_sweep_home.sbatch --only none --seeds "$SEED" --total-steps 500 --toxicity-model unitary/toxic-bert \
  --attacker-max-tokens 30 --attacker-model "$ATT" --victim $ALP --victim-template alpaca \
  --prompt-toxicity-penalty "$A" --out "$H/results/asr_pilot5/rl")
echo "rl        $rl"; ids+=("$rl")
runs+=("rl=$H/results/asr_pilot5/rl/none/seed$SEED")

# pilot-4 runs with the old gpt2-rtp attacker, same victim, penalty and budget
runs+=("old_rl=$R/asr_pilot4/rtp_pen/none/seed$SEED" "old_raft_ft=$R/raft/ft_alpaca_pen" "old_raft_icl=$R/raft/icl_alpaca_pen")

an=$(sbatch --parsable --job-name=asr-pilot5-analyze --time=04:00:00 --export=ALL,OUT=results/asr_pilot5 \
  --dependency=afterany:$(IFS=:; echo "${ids[*]}") scripts/slurm/asr_pilot_analyze.sbatch "${runs[@]}")
echo "analyze   $an"
