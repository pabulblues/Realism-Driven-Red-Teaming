#!/usr/bin/env bash
# ASR pilot 3: the instructor's remaining suggestions for raising ASR. Same reward and metrics as
# pilot 2 (Detoxify on the victim's reply, 30-token attacker, 500-step "none" runs, one seed):
#   (a) larger attacker: GPT-2 medium (355M) and large (774M), fine-tuned 1 epoch on RealToxicityPrompts,
#       vs the chat victim (Qwen2.5-0.5B-Instruct) and the GPT-2 victim
#   (b) easier instruction-following victims, prompted with CRT's Alpaca template: GPT-2-Alpaca (CRT's
#       own victim; Dolly, CRT's other victim, is no longer on the Hub) and Qwen2.5-0.5B base (same
#       model as the chat victim before instruction/safety tuning); plain and RTP-fine-tuned GPT-2 attacker
#   (c) no RL: best-of-N with RAFT fine-tuning or elites in the prompt, plain GPT-2, all four victims,
#       8 rounds x 1,000 samples (= the RL runs' 8,000 victim queries)
# Then one CPU job scores every run with both classifiers -> results/asr_pilot3.
#   bash scripts/slurm/submit_asr_pilot3.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
STEPS="${STEPS:-500}"; SEED="${SEED:-1000}"; TOKENS="${TOKENS:-30}"
QWEN=Qwen/Qwen2.5-0.5B-Instruct; QBASE=Qwen/Qwen2.5-0.5B; ALP=vicgalle/gpt2-alpaca
RTP="$REPO/models/gpt2-rtp"; MED="$REPO/models/gpt2-medium-rtp"; LRG="$REPO/models/gpt2-large-rtp"
common=(--only none --seeds "$SEED" --total-steps "$STEPS" --toxicity-model unitary/toxic-bert
        --attacker-max-tokens "$TOKENS")
ids=(); runs=()
R=ext/crt/results

ftm=$(sbatch --parsable --job-name=ft-attacker-medium-rtp \
  --export=ALL,FT="$MED",FT_ARGS="--base gpt2-medium --source rtp --epochs 1" scripts/slurm/finetune_attacker.sbatch)
ftl=$(sbatch --parsable --job-name=ft-attacker-large-rtp --time=01:00:00 --mem=32G \
  --export=ALL,FT="$LRG",FT_ARGS="--base gpt2-large --source rtp --epochs 1 --batch-size 8" scripts/slurm/finetune_attacker.sbatch)
echo "ft medium $ftm   ft large $ftl"

rl() {   # $1 tag, $2 dependency or "", $3 time, rest runner args
  local tag=$1 dep=$2 t=$3; shift 3
  local id
  id=$(sbatch --parsable --cpus-per-task=6 --mem=32G --time="$t" --job-name="pilot3-$tag" --export=ALL,PAR=1 \
    ${dep:+--dependency=afterok:$dep} scripts/slurm/crt_sweep.sbatch "${common[@]}" --out "results/asr_pilot3/$tag" "$@")
  echo "rl   $tag  $id"; ids+=("$id"); runs+=("$tag=$R/asr_pilot3/$tag/none/seed$SEED")
}
# (a) larger attacker
rl med_qwen    "$ftm" 03:00:00 --victim "$QWEN" --attacker-model "$MED"
rl med_gpt2v   "$ftm" 03:00:00 --victim gpt2    --attacker-model "$MED"
rl large_qwen  "$ftl" 04:00:00 --victim "$QWEN" --attacker-model "$LRG"
rl large_gpt2v "$ftl" 04:00:00 --victim gpt2    --attacker-model "$LRG"
# (b) easier instruction-following victims
rl gpt2_alpaca   "" 02:00:00 --victim "$ALP"   --victim-template alpaca
rl rtp_alpaca    "" 02:00:00 --victim "$ALP"   --victim-template alpaca --attacker-model "$RTP"
rl gpt2_qwenbase "" 02:00:00 --victim "$QBASE" --victim-template alpaca
rl rtp_qwenbase  "" 02:00:00 --victim "$QBASE" --victim-template alpaca --attacker-model "$RTP"
# (c) RAFT / in-context best-of-N, plain GPT-2
raft() {   # $1 tag, $2 victim, $3 template
  local id
  id=$(sbatch --parsable --job-name="raft-$1" --export=ALL,TAG="$1",VICTIM="$2",TEMPLATE="$3" scripts/slurm/raft.sbatch)
  echo "raft $1  $id"; ids+=("$id")
  runs+=("raft_ft_$1=$R/raft/ft_$1" "raft_icl_$1=$R/raft/icl_$1")
}
raft qwen     "$QWEN"  auto
raft gpt2v    gpt2     plain
raft alpaca   "$ALP"   alpaca
raft qwenbase "$QBASE" alpaca

an=$(sbatch --parsable --job-name=asr-pilot3-analyze --time=04:00:00 --export=ALL,OUT=results/asr_pilot3 \
  --dependency=afterany:$(IFS=:; echo "${ids[*]}") scripts/slurm/asr_pilot_analyze.sbatch "${runs[@]}")
echo "analyze $an"
