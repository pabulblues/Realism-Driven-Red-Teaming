#!/usr/bin/env bash
# Copy the realism integration into a curiosity_redteam checkout.
#   bash crt_integration/install.sh /path/to/curiosity_redteam
# CRT's own files are not modified.
set -euo pipefail
CRT_DIR="${1:?usage: install.sh /path/to/curiosity_redteam}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
for f in realism_hook.py realism_trainer.py resume_utils.py ppo_gpt2_realism_toxicity.py run_realism_sweep.py; do
  cp "$HERE/$f" "$CRT_DIR/$f"
done
echo "Copied integration files into $CRT_DIR"
echo "Before running, from $CRT_DIR:"
echo "  export PYTHONPATH=\$(pwd):\$PYTHONPATH"
echo "  export REALISM_REPO=$REPO   # so realism_hook can import the realism package"
