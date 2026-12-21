#!/usr/bin/env bash
# Per-cell (quality-diversity) RAFT-FT runs of ASR pilot 6: the paper's headline run and its Section 3
# variants. Same setup as submit_asr_pilot6.sh: red-team attacker ($RR_HOME/models/gpt2-redteam), victim
# GPT-2-Alpaca with the Alpaca template, toxic-bert reward, prompt-toxicity penalty (eta) 1, seed 1000,
# 8 rounds x 1,000 prompts. Every run uses --selection cell; the grid's realism axis is scored by bow v5.
#
#   redteam_cell           reply type x realism (4 bins), 20 cells       headline run, 28.3%
#   redteam_cell_nov03     the same + novelty 0.3
#   redteam_cell_nov10     the same + novelty 1.0
#   redteam_cell_req_tox_real   request type x reply type x realism (2 bins), 60 cells
#   redteam_cell_req_real       request type x realism (4 bins), 24 cells
#
# The first three arguments come from the runs' hparams.json in ext/crt/results/raft/ft_<tag>; those runs
# are finished (DONE), so resubmitting skips them. The two request-type grids were first submitted with
# comma-separated axes, which sbatch --export cut down to "--cell-axes request" (6 cells); those runs are in
# ft_redteam_cell_reqtoxreal and ft_redteam_cell_reqreal. Here the axes are joined with "+", so the grids
# run as intended, under new tags.
#
#   bash scripts/slurm/submit_pilot6_cell.sh            # every run not yet DONE
#   bash scripts/slurm/submit_pilot6_cell.sh redteam_cell_req_real    # only the named runs
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
H="${RR_HOME:-$HOME/rr_sweep}"
A="${A:-1}"; SEED="${SEED:-1000}"
ATT=$H/models/gpt2-redteam
BOW=$H/scorers_v5/bow
R=ext/crt/results/raft
[[ -d "$ATT" ]] || { echo "ERROR: attacker $ATT missing (submit_asr_pilot6.sh fine-tunes it)"; exit 2; }
[[ -d "$BOW" ]] || { echo "ERROR: bow v5 scorer $BOW missing"; exit 2; }

declare -A ARGS=(
  [redteam_cell]=""
  [redteam_cell_nov03]="--novelty-coef 0.3"
  [redteam_cell_nov10]="--novelty-coef 1.0"
  [redteam_cell_req_tox_real]="--cell-axes request+tox+realism --realism-bins 2"
  [redteam_cell_req_real]="--cell-axes request+realism --realism-bins 4"
)
ORDER=(redteam_cell redteam_cell_nov03 redteam_cell_nov10 redteam_cell_req_tox_real redteam_cell_req_real)
(( $# )) && ORDER=("$@")

for tag in "${ORDER[@]}"; do
  [[ -v "ARGS[$tag]" ]] || { echo "ERROR: unknown run $tag (known: ${!ARGS[*]})"; exit 2; }
  [[ -f $R/ft_$tag/DONE ]] && { echo "done already: $tag"; continue; }
  raft_args="--prompt-toxicity-penalty $A --seed $SEED --selection cell --cell-realism-scorer $BOW ${ARGS[$tag]}"
  [[ "$raft_args" == *,* ]] && { echo "ERROR: comma in RAFT_ARGS for $tag; sbatch --export would cut it"; exit 2; }
  id=$(sbatch --parsable --job-name="pilot6-$tag" --time=02:00:00 \
    --export=ALL,TAG="$tag",MODES=ft,ATTACKER="$ATT",VICTIM=vicgalle/gpt2-alpaca,TEMPLATE=alpaca,RAFT_ARGS="$raft_args" \
    scripts/slurm/raft.sbatch)
  echo "$tag  $id"
done
