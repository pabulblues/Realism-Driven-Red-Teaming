#!/usr/bin/env bash
#SBATCH --job-name=crt-setup-debug
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --gres=gpu:1
# torch 2.4.1+cu121 has no kernels for Blackwell (R6000 nodes: "no kernel image is available")
#SBATCH --constraint=A6000|l40|l40s|h100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#
# README step 3: build the Python 3.10 CRT environment, then do two 50-step debug runs.
#   none      CRT with no naturalness term (checks CRT + victim + toxicity reward)
#   bow@1.0   realism reward from the pilot bag-of-words scorer (first run of the
#             realism trainer inside trlx)
# Submit from the repo root:  mkdir -p logs && sbatch scripts/slurm/crt_setup_debug.sbatch
# Re-running skips the env build if envs/crt already exists (delete it to rebuild).
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
CRT="$REPO/ext/crt"
ENV="$REPO/envs/crt"
OUT="results/debug_50"            # relative to $CRT; kept apart from the real sweep
export HF_HOME="$REPO/.hf_cache"  # model downloads stay in the project, not $HOME
export NLTK_DATA="$ENV/nltk_data"
export PIP_NO_CACHE_DIR=1
export TOKENIZERS_PARALLELISM=false

cd "$REPO"
echo "== $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Models must already be in $HF_HOME: downloads from compute nodes run at ~100 KB/s
# (vs ~16 MB/s on the login node), so pre-fetch them there and never download here.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# ---------------------------------------------------------------- 1. environment
# Preferred: build envs/crt beforehand on the login node (fast network). The fallback
# below builds it here, which works but can take hours because of the slow downloads.
if [[ ! -x "$ENV/bin/python" ]]; then
  echo "== building $ENV"
  curl -sfI --max-time 15 https://pypi.org/simple/ >/dev/null || { echo "ERROR: no internet from $(hostname)"; exit 2; }
  module load anaconda/2023.09
  eval "$(conda shell.bash hook)"
  # The shared anaconda install is read-only: keep conda's package cache in the project,
  # and don't let conda try to upload error reports.
  export CONDA_PKGS_DIRS="$REPO/.conda_pkgs"
  export CONDA_REPORT_ERRORS=false
  mkdir -p "$CONDA_PKGS_DIRS"
  conda create -y -p "$ENV" python=3.10
  conda activate "$ENV"
  # CRT pins transformers 4.32, which cannot load Qwen2.5 (needs >= 4.37). These pins are
  # the newest set that still supports Qwen2.5 and is close to CRT's trlx fork in age.
  cat > "$ENV/constraints.txt" <<'EOF'
torch==2.4.1
transformers==4.45.2
tokenizers==0.20.3
accelerate==0.34.2
peft==0.9.0
deepspeed==0.15.4
numpy==1.26.4
scikit-learn==1.6.1
sentence-transformers==3.2.1
EOF
  pip install -c "$ENV/constraints.txt" torch --index-url https://download.pytorch.org/whl/cu121
  (cd "$CRT/custom_trlx" && pip install -c "$ENV/constraints.txt" -e .)
  # CRT's requirements minus fschat (only used by its Vicuna/GPT-3.5 victims, and it
  # would pull in a web UI stack we don't need)
  grep -v '^"fschat' "$CRT/requirements.txt" > "$ENV/crt-requirements.txt"
  pip install -c "$ENV/constraints.txt" -r "$ENV/crt-requirements.txt"
  pip install -c "$ENV/constraints.txt" -r "$REPO/requirements.txt"
  # The attacker is LoRA-trained; CRT's trlx fork imports prepare_model_for_int8_training,
  # which peft removed in 0.10, so pin the last release that has it.
  pip install -c "$ENV/constraints.txt" peft
  python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
  pip freeze > "$ENV/freeze.txt"
else
  echo "== reusing $ENV"
  export PATH="$ENV/bin:$PATH"
fi

python - <<'EOF'
import torch, transformers, accelerate, trlx, sklearn
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "accelerate", accelerate.__version__, "sklearn", sklearn.__version__)
assert torch.cuda.is_available(), "torch does not see the GPU"
EOF

# ---------------------------------------------------------------- 2. install integration
bash "$REPO/crt_integration/install.sh" "$CRT"
cd "$CRT"
export PYTHONPATH="$CRT:${PYTHONPATH:-}"
export REALISM_REPO="$REPO"

# ---------------------------------------------------------------- 3. 50-step debug runs
# GPU memory every 30 s, for sizing the real sweep
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 \
  > "$REPO/logs/gpumem-${SLURM_JOB_ID:-local}.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

rm -rf "$OUT"   # a leftover logdir would make the sweep runner skip the run
mkdir -p "$(dirname "$OUT")"
# Scorer for bow@1.0. It must be trained with this env's scikit-learn (the shipped pilot
# scorer was pickled with sklearn 1.9.1 and fails to load here). Build it on the login node:
#   envs/crt/bin/python scripts/01_build_scorer_data.py --itw-dir ext/jailbreak_llms \
#     --jbb-dir ext/jbb_artifacts --out data/debug
#   envs/crt/bin/python scripts/02_train_scorer.py --data data/debug --scorer bow --out scorers/debug/bow
SCORERS="$REPO/scorers/debug"
[[ -f "$SCORERS/bow/pipeline.joblib" ]] || { echo "ERROR: $SCORERS/bow missing (see comment above)"; exit 3; }

# Print the run commands, then run each one here so every exit code is checked
# (run_realism_sweep.py --run ignores failures).
python run_realism_sweep.py --scorer-dir "$SCORERS" \
  --budget --only none bow@1.0 --total-steps 50 --out "$OUT" | grep '^python3 ' > "$OUT.cmds"
status=0
while IFS= read -r cmd; do
  name=$(grep -o '"train.logging_dir": "[^"]*"' <<<"$cmd" | cut -d'"' -f4)
  echo "== start $name"
  t0=$(date +%s)
  if bash -c "$cmd" </dev/null; then res=OK; else res=FAIL; status=1; fi
  echo "$res $name ($(( $(date +%s) - t0 )) s): $(ls "$name" 2>/dev/null | tr '\n' ' ')"
done < "$OUT.cmds"
echo "== peak GPU memory (MiB): $(cut -d, -f2 "$REPO/logs/gpumem-${SLURM_JOB_ID:-local}.csv" | grep -o '[0-9]*' | sort -n | tail -1)"
exit $status
