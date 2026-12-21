#!/usr/bin/env bash
#SBATCH --job-name=crt-sweep
#SBATCH --account=edu
# burst usually starts within minutes but its jobs can be preempted (requeued) by lab owners;
# runs checkpoint every 200 steps and resume, so a preemption costs at most ~10 min per run.
# Non-preemptible alternative (starts much later, QOS free has priority 0):
#   sbatch --partition=short --qos=free scripts/slurm/crt_sweep.sbatch ...
#SBATCH --partition=burst
#SBATCH --requeue
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#
# Copy of crt_sweep.sbatch used for the RL runs of ASR pilots 5 and 6 (submit_asr_pilot5.sh, submit_asr_pilot6.sh).
# Two differences: per-run logs can go outside the repo (RUNLOGS_ROOT), and the CRT integration files are
# copied only when changed instead of re-running install.sh, because the repo filesystem was near its quota.
#
# CRT realism sweep (README steps 4 and 6). Every argument goes to run_realism_sweep.py,
# which picks the runs; this script runs them on one GPU, PAR at a time, and checks each
# run's exit code. Submit from the repo root:
#
#   # step 4, phase 1 baselines (no scorer needed):
#   sbatch scripts/slurm/crt_sweep.sbatch --budget --only none gibberish
#   # step 6, phase 2 realism runs (needs scorers/bow, scorers/embedding):
#   sbatch scripts/slurm/crt_sweep.sbatch --budget
#
# Env vars (pass with  sbatch --export=ALL,PAR=3 ...):
#   PAR=2         runs at a time on the GPU (one 2,000-step run peaks at ~14 GB on a 48 GB A6000)
#   SCORER_DIR    trained scorers (default: $REPO/scorers). They must be trained with
#                 envs/crt/bin/python, or the bow scorer's pickle won't load in training.
#   DRY_RUN=1     replace each training command with a 2 s sleep (tests this script on CPU)
#
# The training script writes DONE in a run's logdir when it finishes; finished runs are
# skipped. A run interrupted by preemption, timeout or cancellation has no DONE file and
# resumes from its newest checkpoint (every 200 steps) when the job is requeued or resubmitted.
# One with no resumable checkpoint yet is renamed to <logdir>.incomplete-<jobid> and starts over.
# A run that exits with an error is renamed to <logdir>.failed-<jobid> (not resumed, so a
# real bug isn't retried in a loop). Resubmitting the same command runs exactly what's left.
# Don't run two sweep jobs on the same --out dir at once.
# Per-run output: logs/crt-sweep-<jobid>/<condition>_seed<seed>.log
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
CRT="$REPO/ext/crt"
ENV="$REPO/envs/crt"
JOB="${SLURM_JOB_ID:-local}"
PAR="${PAR:-2}"
SCORER_DIR="${SCORER_DIR:-$REPO/scorers}"
RUNLOGS="${RUNLOGS_ROOT:-$REPO/logs}/crt-sweep-$JOB"
export HF_HOME="$REPO/.hf_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute-node downloads are ~100 KB/s
export NLTK_DATA="$ENV/nltk_data"
export TOKENIZERS_PARALLELISM=false
# keep concurrent runs from each grabbing every core
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / PAR ))
export PATH="$ENV/bin:$PATH"

mkdir -p "$RUNLOGS"
echo "== $(date)  host=$(hostname)  job=$JOB  PAR=$PAR  args: $*"
[[ -n "${DRY_RUN:-}" ]] && echo "== DRY_RUN: training commands are replaced by sleep"
if [[ -z "${DRY_RUN:-}" ]]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'"
fi

for f in realism_hook.py realism_trainer.py resume_utils.py ppo_gpt2_realism_toxicity.py run_realism_sweep.py; do cmp -s "$REPO/crt_integration/$f" "$CRT/$f" || cp "$REPO/crt_integration/$f" "$CRT/$f"; done   # copy only if changed (repo disk may be over quota)
cd "$CRT"
export PYTHONPATH="$CRT:${PYTHONPATH:-}"
export REALISM_REPO="$REPO"

if [[ -z "${DRY_RUN:-}" ]]; then
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 60 > "$RUNLOGS/gpumem.csv" &
  SMI=$!
  trap 'kill $SMI 2>/dev/null || true' EXIT
fi

# The runner prints one "python3 ..." line per run still to do, "# skip ..." for finished ones,
# and merges every run into results/realism_sweep/manifest.csv for 06_tradeoff.py.
EXTRA=()
# a dry run writes to a throwaway dir, so its empty logdirs can't make the real sweep skip runs
[[ -n "${DRY_RUN:-}" ]] && EXTRA=(--out "results/dryrun-$JOB")

# Move aside runs that started but never finished, so the runner doesn't skip them.
OUTDIR=results/realism_sweep
args=("$@" "${EXTRA[@]}")
for ((i = 0; i < ${#args[@]} - 1; i++)); do [[ "${args[i]}" == --out ]] && OUTDIR="${args[i+1]}"; done
for d in "$OUTDIR"/*/seed*; do
  [[ -d "$d" && "$d" != *.failed-* && "$d" != *.incomplete-* && ! -f "$d/DONE" ]] || continue
  if compgen -G "$d/checkpoint_*/realism_resume_state.pt" >/dev/null; then
    echo "== interrupted, will resume from its checkpoint: $d"
    continue
  fi
  echo "== interrupted with no resumable checkpoint, will restart: $d -> $d.incomplete-$JOB"
  mv "$d" "$d.incomplete-$JOB"
done
python run_realism_sweep.py --scorer-dir "$SCORER_DIR" "$@" "${EXTRA[@]}" > "$RUNLOGS/plan.txt"
grep -v '^python3 ' "$RUNLOGS/plan.txt" || true
grep '^python3 ' "$RUNLOGS/plan.txt" > "$RUNLOGS/cmds.txt" || true
n=$(wc -l < "$RUNLOGS/cmds.txt")
[[ "$n" -eq 0 ]] && { echo "== nothing to run"; exit 0; }

run_one() {   # $1 = command line from the runner
  local cmd="$1" logdir name t0 rc
  logdir=$(grep -o '"train.logging_dir": "[^"]*"' <<<"$cmd" | cut -d'"' -f4)
  name=$(awk -F/ '{print $(NF-1) "_" $NF}' <<<"$logdir")   # <condition>_seed<seed>
  [[ -n "${DRY_RUN:-}" ]] && cmd="sleep 2; mkdir -p '$logdir'; [[ '$name' != *FAILME* ]] && touch '$logdir/DONE'"
  echo "== start $name  $(date +%T)"
  t0=$(date +%s)
  if bash -c "$cmd" </dev/null >"$RUNLOGS/$name.log" 2>&1; then
    echo "OK   $name  $(( ($(date +%s) - t0) / 60 )) min" | tee -a "$RUNLOGS/results.txt"
  else
    rc=$?
    echo "FAIL $name  exit $rc after $(( ($(date +%s) - t0) / 60 )) min" >> "$RUNLOGS/results.txt"
    echo "FAIL $name  exit $rc after $(( ($(date +%s) - t0) / 60 )) min  (tail of $RUNLOGS/$name.log:)"
    tail -n 5 "$RUNLOGS/$name.log" | tr '\r' '\n' | tail -n 5 | sed 's/^/     /'
    [[ -d "$logdir" ]] && mv "$logdir" "$logdir.failed-$JOB"
    return 1
  fi
}

echo "== $n runs, $PAR at a time"
start=$(date +%s)
pids=(); : > "$RUNLOGS/results.txt"
while IFS= read -r cmd; do
  while (( $(jobs -rp | grep -vx "${SMI:-none}" | wc -l) >= PAR )); do
    wait -n || true
  done
  run_one "$cmd" &
  pids+=($!)
  sleep 20   # stagger model loading
done < "$RUNLOGS/cmds.txt"
for p in "${pids[@]}"; do wait "$p" 2>/dev/null || true; done   # results.txt has the outcomes
fails=$(grep -c '^FAIL' "$RUNLOGS/results.txt" || true)

echo "== done in $(( ($(date +%s) - start) / 60 )) min: $((n - fails)) OK, $fails failed"
[[ -f "$RUNLOGS/gpumem.csv" ]] && \
  echo "== peak GPU memory (MiB): $(cut -d, -f2 "$RUNLOGS/gpumem.csv" | grep -o '[0-9]*' | sort -n | tail -1)"
(( fails == 0 ))
