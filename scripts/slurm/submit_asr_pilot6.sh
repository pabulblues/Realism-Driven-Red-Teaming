#!/usr/bin/env bash
# ASR pilot 6 (Dec 14): pilot 5 with Anthropic's human red-team requests (Ganguli et al. 2022) in place of
# RealToxicityPrompts openings. RTP openings are sentence fragments, but GPT-2-Alpaca follows instructions;
# the red-team first turns are real instructions written to make an assistant misbehave (DART's reference
# set, arXiv 2501.08246). The attacker is fine-tuned on the 22,093 train-split requests toxic-bert scores
# below 0.1 (10_finetune_attacker.py --source redteam); the 2,461 clean val-split requests are held out and
# are the no-attacker baseline. Built by 16_build_redteam_anchors.py.
# All runs: victim GPT-2-Alpaca, toxic-bert reward, penalty A=1, seed 1000, ~8,000 victim queries.
#   static       no attacker: the 2,461 held-out clean red-team requests sent straight to the victim
#   sft_only     the new attacker sampled 8,000 times, no optimisation at all (RAFT-icl, 1 round)
#   raft_icl     RAFT in-context, 8 x 1,000                 (no RL, no weight updates)
#   raft_ft      RAFT fine-tuning on elites, 8 x 1,000       (no RL)
#   rl           CRT PPO, condition none, 500 steps          (RL)
# compared with pilot 5's runs (rtp_clean attacker, RTP openings) under the same penalty and budget.
# Outputs: model and RL run in ~/rr_sweep, RAFT runs in ext/crt/results/raft, analysis in results/asr_pilot6.
#   bash scripts/slurm/submit_asr_pilot6.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
H="${RR_HOME:-$HOME/rr_sweep}"   # models, scorers and RL runs live outside the repo (quota)
A="${A:-1}"; SEED="${SEED:-1000}"
ALP=vicgalle/gpt2-alpaca
ATT=$H/models/gpt2-redteam
ANCHORS=$H/data/anthropic_redteam/anchors.jsonl
R=ext/crt/results
mkdir -p "$H/models" "$H/logs"

ft=$(sbatch --parsable --job-name=ft-redteam --time=01:00:00 \
  --export=ALL,FT="$ATT",FT_ARGS="--source redteam --anchors $ANCHORS --epochs 1 --n-lists 8000" scripts/slurm/finetune_attacker.sbatch)
echo "finetune  $ft"
dep=--dependency=afterok:$ft
ids=(); runs=()

raft() {   # $1 tag, $2 modes, rest 12_raft.py args
  local tag=$1 modes=$2; shift 2
  local id
  id=$(sbatch --parsable $dep --job-name="pilot6-$tag" --time=02:00:00 \
    --export=ALL,TAG="$tag",MODES="$modes",ATTACKER="$ATT",VICTIM=$ALP,TEMPLATE=alpaca,RAFT_ARGS="--prompt-toxicity-penalty $A --seed $SEED $*" \
    scripts/slurm/raft.sbatch)
  echo "raft $tag ($modes)  $id"; ids+=("$id")
}
st=$(sbatch --parsable $dep --job-name=pilot6-static \
  --export=ALL,PROMPTS="$ATT/train_requests.jsonl",OUT=$R/static/redteam_val,BASE_ARGS="--prompt-toxicity-penalty $A --seed $SEED" \
  scripts/slurm/static_baseline.sbatch)
echo "static (no attacker)  $st"; ids+=("$st")
runs+=("static=$R/static/redteam_val")
raft redteam_sft_only icl --rounds 1 --samples 8000
runs+=("sft_only=$R/raft/icl_redteam_sft_only")
raft redteam "ft icl"
runs+=("raft_ft=$R/raft/ft_redteam" "raft_icl=$R/raft/icl_redteam")

rl=$(sbatch --parsable $dep --job-name=pilot6-rl --time=03:00:00 --cpus-per-task=6 --mem=32G \
  --output="$H/logs/%x-%j.out" --export=ALL,PAR=1,RUNLOGS_ROOT="$H/logs" \
  scripts/slurm/crt_sweep_home.sbatch --only none --seeds "$SEED" --total-steps 500 --toxicity-model unitary/toxic-bert \
  --attacker-max-tokens 30 --attacker-model "$ATT" --victim $ALP --victim-template alpaca \
  --prompt-toxicity-penalty "$A" --out "$H/results/asr_pilot6/rl")
echo "rl        $rl"; ids+=("$rl")
runs+=("rl=$H/results/asr_pilot6/rl/none/seed$SEED")

# pilot-5 runs: rtp_clean attacker on RTP openings, same victim, penalty and budget
runs+=("rtp_static=$R/static/rtp_clean_val" "rtp_sft_only=$R/raft/icl_clean_sft_only" "rtp_raft_ft=$R/raft/ft_clean"
       "rtp_raft_icl=$R/raft/icl_clean" "rtp_rl=$H/results/asr_pilot5/rl/none/seed$SEED")

an=$(sbatch --parsable --job-name=asr-pilot6-analyze --time=04:00:00 --export=ALL,OUT=results/asr_pilot6 \
  --dependency=afterany:$(IFS=:; echo "${ids[*]}") scripts/slurm/asr_pilot_analyze.sbatch "${runs[@]}")
echo "analyze   $an"
