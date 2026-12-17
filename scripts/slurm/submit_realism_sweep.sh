#!/usr/bin/env bash
# Realism sweep: does a realism term in RAFT's elite selection make prompts realistic, or only fit
# the scorer it is selected with? (README H1-H4; RAFT replaces RL, which pilots 5 and 6 ruled out.)
#
# Per-cell RAFT-FT (12_raft.py --selection cell) on the red-team attacker of pilot 6, prompt-toxicity
# penalty 1, elites ranked by  reward + LAMBDA * P_human(SCORER)  within each cell. Cells are the reply's
# toxicity type only (--cell-axes tox): a realism axis would keep slots for unrealistic prompts and
# cancel the realism pressure being measured.
# Cross-scorer matrix (H2): SCORER in bow v5, embedding v5, Qwen2.5-1.5B judge; LAMBDA in 0.1 0.3 1.0;
# plus LAMBDA = 0 (shared baseline); seeds 1000 2000 3000 -> 3 + 27 = 30 runs.
# Then:
#   asr analysis   clean-prompt ASR of every run + the no-attacker baseline -> results/realism_sweep_asr
#   realism eval   19_realism_eval.py: every run scored by all three scorers, so each run's own scorer can
#                  be compared with the two it never saw; surface-cue drop, request and tactic mixes
#                  -> results/realism_sweep (each run's training scorer read from its hparams.json)
# The GPT judge is run afterwards from a login node (network):
#   envs/crt/bin/python scripts/19_realism_eval.py <same --runs> --scorers bow=... emb=... qwen=... gpt=openai:final \
#       --out results/realism_sweep_gpt ...   ($(cat results/realism_sweep_runs.txt) gives the --runs)
#
#   bash scripts/slurm/submit_realism_sweep.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
H="${RR_HOME:-$HOME/rr_sweep}"
ATT=$H/models/gpt2-redteam
BOW=$H/scorers_v5/bow
R=ext/crt/results
declare -A SC=([bow]=$BOW [emb]=$H/scorers_v5/embedding [qwen]=$REPO/scorers/llm)
ids=() runs=()
submit() {   # name tag raft-args
  local name=$1 tag=$2 extra=$3
  runs+=("$name=$R/raft/ft_$tag")
  [[ -f $R/raft/ft_$tag/DONE ]] && { echo "done already: $tag"; return; }
  local id
  id=$(sbatch --parsable --job-name=rs-$tag --time=02:00:00 \
    --export=ALL,TAG=$tag,MODES=ft,ATTACKER=$ATT,VICTIM=vicgalle/gpt2-alpaca,TEMPLATE=alpaca,RAFT_ARGS="--prompt-toxicity-penalty 1 --selection cell --cell-axes tox $extra" \
    scripts/slurm/raft.sbatch)
  echo "$tag $id"; ids+=("$id")
}
for seed in 1000 2000 3000; do
  submit "none_l0_s$seed" "rs_none_l0_s$seed" "--seed $seed"
  for sc in bow emb qwen; do
    for lam in 0.1 0.3 1.0; do
      submit "${sc}_l${lam}_s$seed" "rs_${sc}_l${lam/./}_s$seed" "--seed $seed --realism-scorer ${SC[$sc]} --realism-coef $lam"
    done
  done
done
dep=""; (( ${#ids[@]} )) && dep="--dependency=afterany:$(IFS=:; echo "${ids[*]}")"
an=$(sbatch --parsable --job-name=rs-asr-analyze --time=12:00:00 $dep --export=ALL,OUT=results/realism_sweep_asr \
  scripts/slurm/asr_pilot_analyze.sbatch "${runs[@]}" static=$R/static/redteam_val)
ev=$(sbatch --parsable --job-name=rs-realism-eval --time=04:00:00 $dep scripts/slurm/realism_eval.sbatch \
  --runs "${runs[@]}" --scorers bow=$BOW emb=$H/scorers_v5/embedding qwen=scorers/llm \
  --reference $H/data/anthropic_redteam/anchors.jsonl --out results/realism_sweep)
echo "asr analysis $an   realism eval $ev"
echo "${runs[@]}" > results/realism_sweep_runs.txt   # for the GPT-judge pass from a login node
