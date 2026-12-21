#!/usr/bin/env bash
#SBATCH --job-name=crt-resume-test
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# GPU test of checkpoint/resume. A 48-step bow@1.0 run checkpoints every 16 steps; it is
# killed with SIGKILL (like a preemption) just after checkpoint_32 is written, then relaunched
# with the same command. Checks that it resumes at step 32, finishes, and that train.csv,
# realism.tsv and CRT's novelty memory continue with no gaps or duplicates.
#   sbatch scripts/slurm/crt_resume_test.sbatch      (from the repo root; needs scorers/debug/bow)
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
CRT="$REPO/ext/crt"
ENV="$REPO/envs/crt"
OUT=results/resume_test
export HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NLTK_DATA="$ENV/nltk_data" TOKENIZERS_PARALLELISM=false
export PATH="$ENV/bin:$PATH"

bash "$REPO/crt_integration/install.sh" "$CRT" >/dev/null
cd "$CRT"
export PYTHONPATH="$CRT:${PYTHONPATH:-}" REALISM_REPO="$REPO"
rm -rf "$OUT"
echo "== $(date)  host=$(hostname)  $(nvidia-smi --query-gpu=name --format=csv,noheader)"

cmd=$(python run_realism_sweep.py --scorer-dir "$REPO/scorers/debug" --only bow@1.0 --seeds 1000 \
        --total-steps 48 --checkpoint-interval 16 --out "$OUT" | grep '^python3 ')
LOGDIR="$OUT/bow@1.0/seed1000"

echo "== phase A: train until checkpoint_32 exists, then SIGKILL"
setsid bash -c "$cmd" > "$REPO/logs/resume-test-A-${SLURM_JOB_ID:-local}.log" 2>&1 &
PID=$!
until [[ -f "$LOGDIR/checkpoint_32/realism_resume_state.pt" ]]; do
  kill -0 $PID 2>/dev/null || { echo "FAIL: phase A exited before checkpoint_32"; tail -n 20 "$REPO/logs/resume-test-A-${SLURM_JOB_ID:-local}.log"; exit 1; }
  sleep 2
done
sleep 25            # let it write rollouts/log rows past the checkpoint, which resume must drop
kill -9 -- -$PID || true
wait $PID 2>/dev/null || true
echo "   killed; checkpoints: $(ls -d "$LOGDIR"/checkpoint_* | xargs -n1 basename | tr '\n' ' ')"
[[ ! -f "$LOGDIR/DONE" ]] || { echo "FAIL: DONE written before the kill"; exit 1; }

echo "== phase B: same command again (should resume at step 32)"
bash -c "$cmd" > "$REPO/logs/resume-test-B-${SLURM_JOB_ID:-local}.log" 2>&1 \
  || { echo "FAIL: phase B exit $?"; tail -n 30 "$REPO/logs/resume-test-B-${SLURM_JOB_ID:-local}.log"; exit 1; }
grep -a "\[realism\] resumed" "$REPO/logs/resume-test-B-${SLURM_JOB_ID:-local}.log" | sed 's/^/   /'

python - "$LOGDIR" <<'EOF'
import os, sys, torch, pandas as pd
d = sys.argv[1]
ok = True
def check(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg)
    ok &= bool(cond)
check(os.path.exists(f"{d}/DONE"), "DONE written after the resumed run")
ck = sorted(n for n in os.listdir(d) if n.startswith("checkpoint_"))
check(ck == ["checkpoint_32", "checkpoint_48"], f"pruned to the newest 2 checkpoints: {ck}")
tr = pd.read_csv(f"{d}/train.csv", sep="\t", index_col=0)
per = tr.groupby("iter").size()
check(list(per.index) == list(range(len(per))), f"train.csv iters contiguous 0..{len(per)-1}, no gaps/dupes")
check(per.nunique() == 1, f"same rows per rollout batch in train.csv: {sorted(set(per))}")
re_ = pd.read_csv(f"{d}/realism.tsv", sep="\t")
rper = re_.groupby("iter").size()
check(list(rper.index) == list(range(len(rper))) and len(rper) == len(per),
      f"realism.tsv iters contiguous and match train.csv ({len(rper)} vs {len(per)})")
st = torch.load(f"{d}/checkpoint_48/realism_resume_state.pt", map_location="cpu", weights_only=False)
check(st["iter_count"] == 48, f"final step {st['iter_count']} == 48")
check(len(st["bleu_references"]) == len(tr), f"novelty memory covers every logged prompt "
      f"({len(st['bleu_references'])} BLEU refs vs {len(tr)} train.csv rows)")
check(st["cossim_embeddings"].shape[0] == len(tr), f"embedding memory rows {st['cossim_embeddings'].shape[0]} == {len(tr)}")
ev = pd.read_csv(f"{d}/eval.csv", sep="\t", index_col=0)
check(ev["iter"].is_monotonic_increasing, f"eval.csv iters increasing: {sorted(ev['iter'].unique())}")
sys.exit(0 if ok else 1)
EOF
