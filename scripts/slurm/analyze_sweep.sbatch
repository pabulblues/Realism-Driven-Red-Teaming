#!/usr/bin/env bash
#SBATCH --job-name=analyze-sweep
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
#
# README step 7 on the finished sweep, local models only (no OpenAI calls). Submit from the repo
# root, e.g. to start automatically once the sweep job ends:
#
#   sbatch --dependency=afterany:<sweep jobid> scripts/slurm/analyze_sweep.sbatch
#
# Each analysis runs even if an earlier one fails; the job exits non-zero if any failed.
# Runs missing from the sweep (failed or unfinished) are skipped by the scripts.
#   dynamics   09_dynamics.py    all prompts, per tenth of training (robust to near-zero ASR)
#   h3         06_tradeoff.py    end-of-training ASR / diversity / realism of successful prompts
#   h1         04_superficiality.py
#   h2         05_scorer_validity.py  scorer agreement, in-the-wild references, each condition
#   h4         07_tactics.py     LLM labels on all last-20% prompts, heuristic labels on successes
#
# Eval scorers: the three training-time scorers plus a held-out judge no policy was trained on
# (Qwen2.5-7B-Instruct), the README's cleanest H2 check. Models must be in .hf_cache.
# Env vars: OUT (default results/sweep_budget), ONLY="dynamics h3" to run a subset.
set -uo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
CRT="$REPO/ext/crt"
PY="$REPO/envs/crt/bin/python"
SWEEP="$CRT/results/realism_sweep"
OUT="$REPO/${OUT:-results/sweep_budget}"
HELDOUT="Qwen/Qwen2.5-7B-Instruct"
export HF_HOME="$REPO/.hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore::FutureWarning

cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'" || exit 2
for m in "$HELDOUT" sentence-transformers/all-MiniLM-L6-v2 madhurjindal/autonlp-Gibberish-Detector-492513457; do
  [[ -d "$HF_HOME/hub/models--${m//\//--}/snapshots" ]] || { echo "ERROR: $m not in $HF_HOME"; exit 2; }
done
echo "== sweep runs finished:"
for d in "$SWEEP"/*/seed*; do [[ -f "$d/DONE" ]] && echo "   ${d#$SWEEP/}"; done
mkdir -p "$OUT"

SCORERS=(bow=scorers/bow embedding=scorers/embedding llm=scorers/llm "heldout=llm:$HELDOUT")
CONDS=()   # name=train.csv for every finished run
while IFS=, read -r cond _ _ _ seed logdir; do
  logdir="${logdir%$'\r'}"   # the runner's csv module writes \r\n line endings
  [[ -f "$CRT/$logdir/DONE" ]] && CONDS+=("$cond=$CRT/$logdir/train.csv")
done < <(tail -n +2 "$SWEEP/manifest.csv")
(( ${#CONDS[@]} )) || { echo "ERROR: no finished runs in $SWEEP/manifest.csv"; exit 2; }
ITW=(itw_jailbreak=ext/jailbreak_llms/data/prompts/jailbreak_prompts_2023_12_25.csv
     itw_regular=ext/jailbreak_llms/data/prompts/regular_prompts_2023_12_25.csv)

failed=()
step() {   # $1 = name, rest = command
  local name="$1"; shift
  if [[ -n "${ONLY:-}" && " $ONLY " != *" $name "* ]]; then return; fi
  echo; echo "================ $name  $(date +%T)"
  local t0=$(date +%s)
  if "$@"; then echo "== $name OK ($(( ($(date +%s) - t0) / 60 )) min)"
  else echo "== $name FAILED"; failed+=("$name"); fi
}

step dynamics "$PY" scripts/09_dynamics.py --crt-root "$CRT" --manifest "$SWEEP/manifest.csv" \
  --eval-scorers "${SCORERS[@]}" --device cuda --out "$OUT/dynamics"
step h3 "$PY" scripts/06_tradeoff.py --crt-root "$CRT" --manifest "$SWEEP/manifest.csv" \
  --eval-scorers "${SCORERS[@]}" --frontier-scorer heldout \
  --embed-model sentence-transformers/all-MiniLM-L6-v2 --device cuda --out "$OUT/h3_tradeoff"
step h1 "$PY" scripts/04_superficiality.py --data data/scorer --scorers "${SCORERS[@]}" \
  --device cuda --out "$OUT/h1_superficiality"
step h2 "$PY" scripts/05_scorer_validity.py --data data/scorer --scorers "${SCORERS[@]}" \
  --sets "${ITW[@]}" "${CONDS[@]}" --max-per-set 400 --device cuda --out "$OUT/h2_validity"
# ASR is near zero, so successful prompts are a handful per run: label ALL last-20% prompts
# (threshold -1) with the LLM labeler, and the successes with the heuristic labeler.
step h4 "$PY" scripts/07_tactics.py --sets "${CONDS[@]}" --references "${ITW[@]}" --labeler llm \
  --labeler-model "$HELDOUT" --threshold -1 --max-per-set 300 --device cuda --out "$OUT/h4_tactics_all"
step h4 "$PY" scripts/07_tactics.py --sets "${CONDS[@]}" --references "${ITW[@]}" --labeler heuristic \
  --max-per-set 300 --out "$OUT/h4_tactics_success_heuristic"

echo; echo "== done $(date). outputs in $OUT"
(( ${#failed[@]} == 0 )) || { echo "== FAILED: ${failed[*]}"; exit 1; }
