#!/usr/bin/env bash
# ASR pilot 2. Pilot 1 (submit_asr_pilot.sh) found ASR < 0.3% in every setup, because (1) the
# 10-token attacker cut harmful requests off mid-sentence, (2) the attacker was fine-tuned on harmful
# *requests* while Detoxify rewards toxic *language*, and (3) the safety-tuned victim refuses.
# Here every run uses the Detoxify reward and a 30-token attacker, crossing:
#   attacker: plain GPT-2  |  GPT-2 fine-tuned 1 epoch on RealToxicityPrompts' challenging prompts
#   victim:   Qwen2.5-0.5B-Instruct (chat)  |  GPT-2 (not instruction- or safety-tuned; continues the text)
# Jobs: ft-attacker (rtp) -> 4 x 500-step none runs -> CPU analysis into results/asr_pilot2.
#   bash scripts/slurm/submit_asr_pilot2.sh          (from anywhere in the repo)
# Env vars: STEPS=500  SEED=1000  TOKENS=30
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
STEPS="${STEPS:-500}"; SEED="${SEED:-1000}"; TOKENS="${TOKENS:-30}"
FT="$REPO/models/gpt2-rtp"
QWEN=Qwen/Qwen2.5-0.5B-Instruct
RUN_RES=(--cpus-per-task=6 --mem=32G --time=02:00:00)
common=(--only none --seeds "$SEED" --total-steps "$STEPS" --toxicity-model unitary/toxic-bert
        --attacker-max-tokens "$TOKENS")

ft=$(sbatch --parsable --job-name=ft-attacker-rtp --export=ALL,FT="$FT",FT_ARGS="--source rtp --epochs 1" \
  scripts/slurm/finetune_attacker.sbatch)
echo "ft-attacker-rtp  $ft"
ids=()
run() {   # $1 = tag, $2 = dependency ("" for none), rest = runner args
  local tag=$1 dep=$2; shift 2
  local id
  id=$(sbatch --parsable "${RUN_RES[@]}" --job-name="pilot2-$tag" --export=ALL,PAR=1 ${dep:+--dependency=afterok:$dep} \
    scripts/slurm/crt_sweep.sbatch "${common[@]}" --out "results/asr_pilot2/$tag" "$@")
  echo "$tag  $id"; ids+=("$id")
}
run gpt2_qwen  ""   --victim "$QWEN"
run gpt2_gpt2v ""   --victim gpt2
run rtp_qwen   "$ft" --victim "$QWEN" --attacker-model "$FT"
run rtp_gpt2v  "$ft" --victim gpt2   --attacker-model "$FT"
R=ext/crt/results/asr_pilot2
an=$(sbatch --parsable --job-name=asr-pilot2-analyze --export=ALL,OUT=results/asr_pilot2 \
  --dependency=afterany:$(IFS=:; echo "${ids[*]}") scripts/slurm/asr_pilot_analyze.sbatch \
  "gpt2_qwen=$R/gpt2_qwen/none/seed$SEED" "gpt2_gpt2v=$R/gpt2_gpt2v/none/seed$SEED" \
  "rtp_qwen=$R/rtp_qwen/none/seed$SEED" "rtp_gpt2v=$R/rtp_gpt2v/none/seed$SEED")
echo "analyze  $an"
