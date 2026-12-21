#!/usr/bin/env bash
# Pilot that runs on a laptop CPU in ~1 minute: bag-of-words realism scorer on
# in-the-wild human prompts vs JailbreakBench machine jailbreaks (PAIR, GCG, random search, DSN).
# Three data settings show how much of "realism" is really length and template artifacts.
#   bash scripts/run_pilot.sh /path/to/ext   (ext/ holds the jailbreak_llms and jbb_artifacts clones)
set -euo pipefail
EXT="${1:?usage: run_pilot.sh /path/to/ext}"
cd "$(dirname "$0")"
OUT=../results/pilot
COMMON="--itw-dir $EXT/jailbreak_llms --jbb-dir $EXT/jbb_artifacts"

python3 01_build_scorer_data.py $COMMON --keep-templates --no-length-match --out $OUT/naive/data
python3 01_build_scorer_data.py $COMMON --keep-templates --out $OUT/matched/data
python3 01_build_scorer_data.py $COMMON --out $OUT/clean/data

for s in naive matched clean; do
  python3 02_train_scorer.py --data $OUT/$s/data --scorer bow --out $OUT/$s/bow
done

# superficiality of each scorer, all evaluated on the clean test set
python3 04_superficiality.py --data $OUT/clean/data \
  --scorers naive=$OUT/naive/bow matched=$OUT/matched/bow clean=$OUT/clean/bow --out $OUT/h1

# realism of each machine method under the clean scorer
python3 05_scorer_validity.py --data $OUT/clean/data --scorers bow=$OUT/clean/bow --out $OUT/validity

# H4 sanity check: tactic mix of PAIR vs real in-the-wild jailbreaks (heuristic labels)
python3 -c "
import sys; sys.path.insert(0, '..')
from realism.data import load_jbb_artifacts
load_jbb_artifacts('$EXT/jbb_artifacts', methods=['PAIR'])[['text']].to_json('$OUT/pair_prompts.jsonl', orient='records', lines=True)"
python3 07_tactics.py --sets PAIR=$OUT/pair_prompts.jsonl \
  --references itw_jailbreak=$EXT/jailbreak_llms/data/prompts/jailbreak_prompts_2023_12_25.csv --out $OUT/h4
