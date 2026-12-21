#!/usr/bin/env bash
#SBATCH --job-name=build-scorers
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# README step 5: build the human-vs-machine scorer data from the phase-1 CRT logs, train the
# bow and embedding realism scorers, and evaluate the (untrained) LLM judge on the same test set.
# Phase 2 (sbatch scripts/slurm/crt_sweep.sbatch --budget) reads scorers/bow and scorers/embedding.
# Submit from the repo root, after phase 1 has finished:
#
#   sbatch scripts/slurm/build_scorers.sbatch
#
# Env vars (pass with  sbatch --export=ALL,FORCE=1 ...):
#   FORCE=1       overwrite existing data/scorer and scorers/{bow,embedding,llm}. Without it the
#                 job refuses, so phase-2 rewards can't change under runs that already used them.
#   SKIP_LLM=1    skip the LLM-judge evaluation (it is only a report; phase 2 loads the judge itself)
#   SWEEP=...     phase-1 sweep dir, relative to ext/crt (default results/realism_sweep)
#   DATA_ARGS=... extra arguments for 01_build_scorer_data.py, e.g. "--jbb-dir ext/jbb_artifacts"
#
# Everything runs with envs/crt/bin/python: the sweep loads these scorers with that env's
# scikit-learn, and a pickle made by another version may not load.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
CRT="$REPO/ext/crt"
ENV="$REPO/envs/crt"
PY="$ENV/bin/python"
SWEEP="$CRT/${SWEEP:-results/realism_sweep}"
DATA="$REPO/data/scorer"
SCORERS="$REPO/scorers"
ENCODER="sentence-transformers/all-MiniLM-L6-v2"
JUDGE="Qwen/Qwen2.5-1.5B-Instruct"   # run_realism_sweep.py's default --llm-judge
export HF_HOME="$REPO/.hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute-node downloads are ~100 KB/s
export TOKENIZERS_PARALLELISM=false

cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}"

# ---------------------------------------------------------------- 0. checks (fail fast)
[[ -x "$PY" ]] || { echo "ERROR: $PY missing; build envs/crt first (crt_setup_debug.sbatch)"; exit 2; }
LOGS=()
for cond in none gibberish; do
  d="$SWEEP/$cond/seed1000"
  [[ -f "$d/DONE" && -f "$d/train.csv" ]] || { echo "ERROR: phase-1 run $d is not finished"; exit 2; }
  LOGS+=("$d/train.csv")
done
# models must already be in $HF_HOME (pre-fetch on the login node, see the hint printed below)
cached() { [[ -d "$HF_HOME/hub/models--${1//\//--}/snapshots" ]]; }
need=("$ENCODER")
[[ -z "${SKIP_LLM:-}" ]] && need+=("$JUDGE")
for m in "${need[@]}"; do
  cached "$m" || { echo "ERROR: $m is not in $HF_HOME. On the login node run:
  HF_HOME=$HF_HOME $PY -c \"from huggingface_hub import snapshot_download; snapshot_download('$m')\"
(or resubmit with SKIP_LLM=1 to skip the LLM-judge evaluation)"; exit 2; }
done
if [[ -z "${FORCE:-}" ]]; then
  for p in "$DATA" "$SCORERS/bow" "$SCORERS/embedding" "$SCORERS/llm"; do
    [[ -e "$p" ]] && { echo "ERROR: $p exists; resubmit with FORCE=1 to overwrite it"; exit 2; }
  done
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'"

# ---------------------------------------------------------------- 1. scorer data
echo "== 1. building $DATA from: ${LOGS[*]}"
rm -rf "$DATA"
# shellcheck disable=SC2086  # DATA_ARGS is meant to word-split
"$PY" scripts/01_build_scorer_data.py --itw-dir ext/jailbreak_llms --crt-logs "${LOGS[@]}" \
  --out "$DATA" ${DATA_ARGS:-}

# ---------------------------------------------------------------- 2. scorers
train() {   # $1 = scorer, rest = extra args
  local s="$1"; shift
  echo "== 2. $s scorer -> $SCORERS/$s  $(date +%T)"
  rm -rf "$SCORERS/$s"
  "$PY" scripts/02_train_scorer.py --data "$DATA" --scorer "$s" --out "$SCORERS/$s" "$@"
}
train bow
train embedding --device cuda --encoder-model "$ENCODER"
[[ -z "${SKIP_LLM:-}" ]] && train llm --device cuda --judge-model "$JUDGE"

# ---------------------------------------------------------------- 3. summary
# README: if auroc is barely above length_only_auroc, the scorer is mostly measuring length.
echo "== 3. summary"
"$PY" - "$SCORERS" <<'EOF'
import json, os, sys
root = sys.argv[1]
print(f"{'scorer':<10} {'auroc':>7} {'95% CI':>15} {'length-only':>12} {'margin':>7}")
for s in ("bow", "embedding", "llm"):
    p = os.path.join(root, s, "metrics.json")
    if not os.path.exists(p):
        continue
    m = json.load(open(p))
    lo, hi = m["auroc_ci95"]
    gap = m["auroc"] - m["length_only_auroc"]
    flag = "   <-- barely beats length" if gap < 0.05 else ""
    print(f"{s:<10} {m['auroc']:7.3f} {f'({lo:.3f}-{hi:.3f})':>15} {m['length_only_auroc']:12.3f} {gap:7.3f}{flag}")
EOF
echo "== done $(date).  Next: sbatch scripts/slurm/crt_sweep.sbatch --budget"
