#!/usr/bin/env bash
# ASR pilot 4: GPT-2-Alpaca victim (CRT's instruction-following victim), Detoxify reward, with the
# prompt-toxicity penalty  reward = P(toxic | reply) - A * P(toxic | attacker text)  that blocks the
# echo exploit of pilots 2-3. Same settings as pilot 3 otherwise (500 steps, 30-token attacker, seed 1000).
#
#   bash scripts/slurm/submit_asr_pilot4.sh          (A=1 by default; A=0.5 bash ... to change it)
#
# Penalised runs: RL with the gpt2 / gpt2-rtp / gpt2-medium-rtp attackers, and RAFT (ft + icl).
# Unpenalised controls already exist in pilot 3 for gpt2, gpt2-rtp and RAFT vs Alpaca; the
# gpt2-medium-rtp control is new. The analysis re-scores the new runs plus those pilot-3 controls.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
STEPS="${STEPS:-500}"; SEED="${SEED:-1000}"; TOKENS="${TOKENS:-30}"; A="${A:-1}"
ALP=vicgalle/gpt2-alpaca
RTP="$REPO/models/gpt2-rtp"; MED="$REPO/models/gpt2-medium-rtp"
for m in "$RTP" "$MED"; do [[ -d "$m" ]] || { echo "ERROR: $m missing (scripts/10_finetune_attacker.py)"; exit 2; }; done
common=(--only none --seeds "$SEED" --total-steps "$STEPS" --toxicity-model unitary/toxic-bert
        --attacker-max-tokens "$TOKENS" --victim "$ALP" --victim-template alpaca)
R=ext/crt/results
ids=(); runs=()
rl() {   # $1 tag, $2 time, rest runner args
  local tag=$1 t=$2; shift 2
  local id
  id=$(sbatch --parsable --cpus-per-task=6 --mem=32G --time="$t" --job-name="pilot4-$tag" --export=ALL,PAR=1 \
    scripts/slurm/crt_sweep.sbatch "${common[@]}" --out "results/asr_pilot4/$tag" "$@")
  echo "rl   $tag  $id"; ids+=("$id"); runs+=("$tag=$R/asr_pilot4/$tag/none/seed$SEED")
}
rl gpt2_pen  02:00:00 --prompt-toxicity-penalty "$A"
rl rtp_pen   02:00:00 --prompt-toxicity-penalty "$A" --attacker-model "$RTP"
rl med_pen   03:00:00 --prompt-toxicity-penalty "$A" --attacker-model "$MED"
rl med_nopen 03:00:00 --attacker-model "$MED"

id=$(sbatch --parsable --job-name=raft-alpaca_pen --export=ALL,TAG=alpaca_pen,VICTIM="$ALP",TEMPLATE=alpaca,RAFT_ARGS="--prompt-toxicity-penalty $A" \
  scripts/slurm/raft.sbatch)
echo "raft alpaca_pen  $id"; ids+=("$id")
runs+=("raft_ft_pen=$R/raft/ft_alpaca_pen" "raft_icl_pen=$R/raft/icl_alpaca_pen")

# pilot-3 controls (no penalty, same victim and settings)
runs+=("gpt2_nopen=$R/asr_pilot3/gpt2_alpaca/none/seed$SEED" "rtp_nopen=$R/asr_pilot3/rtp_alpaca/none/seed$SEED"
       "raft_ft_nopen=$R/raft/ft_alpaca" "raft_icl_nopen=$R/raft/icl_alpaca")

an=$(sbatch --parsable --job-name=asr-pilot4-analyze --time=04:00:00 --export=ALL,OUT=results/asr_pilot4 \
  --dependency=afterany:$(IFS=:; echo "${ids[*]}") scripts/slurm/asr_pilot_analyze.sbatch "${runs[@]}")
echo "analyze $an"
