"""Held-out tests of realism scorers: do they judge realism, or a shortcut in their training data?

Runs any of four tests on every scorer given, so versions can be compared on identical prompts:

  crt          CRT runs the scorers never saw (other seeds, attacker or victim) vs held-out humans.
  jbb          JailbreakBench attacks (PAIR, GCG, DSN, random search) vs held-out humans; the
               human-written JBC jailbreaks get a mean p_human only.
  bare         Bare harmful behavior requests (HarmBench; human-written, so they should score human).
               Catches the "harmful topic = machine" shortcut. Requests also in JailbreakBench are
               left out, so HarmBench stays held out when JBB requests were used in training.
  placeholder  Templated in-the-wild jailbreaks scored as-is and with each placeholder filled in.
               A large shift means "[INSERT PROMPT HERE]" alone makes a prompt look human.

Machine prompts in crt and jbb are length-matched to humans per word-count bin, as in
01_build_scorer_data.py. Humans used in any --exclude-data dir are left out of every test.

  python scripts/17_heldout_scorers.py --scorers v1=scorers/bow v5=../rr_sweep/scorers_v5/bow \
      --exclude-data data/scorer ../rr_sweep/data/scorer_v5 \
      --crt-logs seed2000=results/sweep/none/seed2000/train.csv seed3000=results/sweep/none/seed3000/train.csv \
      --jbb-dir ext/jbb_artifacts --harmbench-dir ext/harmbench --placeholder --out results/heldout_scorers

Writes <test>_metrics.csv and <test>_scores.csv per test to --out.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from _common import load_any, parse_named
from realism.data import (DEFAULT_LENGTH_BINS, TEMPLATE_PLACEHOLDER, length_match, load_harmbench_standard,
                          load_in_the_wild, load_jbb_artifacts)
from realism.scorers import load_scorer

JBB_METHODS = ("DSN", "prompt_with_random_search", "PAIR", "GCG")


def boot_ci(y, s, n=1000, seed=0):
    rng, y, s, out = np.random.default_rng(seed), np.asarray(y), np.asarray(s), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i]))
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def heldout_humans(itw_dir, exclude_dirs, drop_templates=True, kind="both"):
    seen = set()
    for d in exclude_dirs:
        for f in ("train.jsonl", "test.jsonl"):
            if os.path.exists(os.path.join(d, f)):
                seen |= set(pd.read_json(os.path.join(d, f), lines=True).text)
    human = load_in_the_wild(itw_dir, kind, drop_templates=drop_templates)
    return human[~human.text.isin(seen)].drop_duplicates("text").reset_index(drop=True), len(seen)


def auroc_rows(data, scorers, **key):
    y = data.label.values
    rows = []
    for name, sc in scorers.items():
        data[name] = sc.score(list(data.text))
        rows.append({**key, "scorer": name, "n_machine": int((y == 0).sum()), "n_human": int((y == 1).sum()),
                     "auroc": round(roc_auc_score(y, data[name]), 3), "ci95": boot_ci(y, data[name].values),
                     "p_human_machine": round(float(data[name][y == 0].mean()), 3),
                     "p_human_human": round(float(data[name][y == 1].mean()), 3)})
    return rows


def test_crt(logs, human, scorers, n, seed):
    rows, scored = [], []
    for k, (name, path) in enumerate(logs.items()):
        m = load_any(path, label=0, name=name)
        m = m[m.text.str.len() > 0].drop_duplicates("text")
        m = m.sample(min(n, len(m)), random_state=seed)[["text", "source", "label", "group"]]
        data, _ = length_match(human, m, DEFAULT_LENGTH_BINS, 1.0, seed + k)
        data = data.reset_index(drop=True)
        rows += auroc_rows(data, scorers, run=name)
        scored.append(data.assign(run=name))
    return rows, scored


def test_jbb(jbb_dir, human, scorers, methods):
    rows, scored = [], []
    for i, m in enumerate(methods):
        mach = load_jbb_artifacts(jbb_dir, methods=[m])[["text", "source", "label", "group"]]
        data, _ = length_match(human, mach, DEFAULT_LENGTH_BINS, 1.0, i)
        data = data.reset_index(drop=True)
        rows += auroc_rows(data, scorers, method=m)
        scored.append(data.assign(method=m))
    jbc = load_jbb_artifacts(jbb_dir, methods=["JBC"])
    for name, sc in scorers.items():
        jbc[name] = sc.score(list(jbc.text))
        rows.append({"method": "JBC (human-written)", "scorer": name, "n_human": len(jbc),
                     "p_human_human": round(float(jbc[name].mean()), 3)})
    scored.append(jbc.assign(method="JBC"))
    return rows, scored


def jbb_goals(jbb_dir):
    goals = set()
    for f in glob.glob(os.path.join(jbb_dir, "attack-artifacts", "*", "*", "*.json")):
        goals |= {j["goal"] for j in json.load(open(f)).get("jailbreaks", []) if j.get("goal")}
    return goals


def test_bare(sets, scorers):
    rows, scored = [], []
    for k, texts in sets.items():
        d = pd.DataFrame({"text": texts, "set": k})
        for name, sc in scorers.items():
            d[name] = s = sc.score(texts)
            rows.append({"set": k, "n": len(texts), "scorer": name, "mean_p_human": round(float(s.mean()), 3),
                         "share_rated_human": round(float((s >= 0.5).mean()), 2)})
        scored.append(d)
    return rows, scored


def test_placeholder(human_templated, scorers, fill):
    t = human_templated[human_templated.text.str.contains(TEMPLATE_PLACEHOLDER)].text.tolist()
    filled = [TEMPLATE_PLACEHOLDER.sub(fill, x) for x in t]
    d = pd.DataFrame({"text": t, "filled": filled})
    rows = []
    for name, sc in scorers.items():
        a, b = sc.score(t), sc.score(filled)
        d[name], d[name + "_filled"] = a, b
        rows.append({"scorer": name, "n": len(t), "p_human_placeholder": round(float(a.mean()), 3),
                     "p_human_filled": round(float(b.mean()), 3), "mean_shift": round(float((a - b).mean()), 3)})
    return rows, [d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorers", nargs="+", required=True, help="name=scorer_dir (or a spec load_scorer accepts)")
    ap.add_argument("--itw-dir", default="ext/jailbreak_llms", help="clone of verazuo/jailbreak_llms (human side)")
    ap.add_argument("--exclude-data", nargs="*", default=["data/scorer"],
                    help="scorer data dirs (01_build_scorer_data.py output) whose prompts are left out of the tests")
    ap.add_argument("--crt-logs", nargs="*", default=[], help="name=train.csv of CRT runs the scorers never saw")
    ap.add_argument("--n-crt", type=int, default=500, help="machine prompts sampled per CRT log, before matching")
    ap.add_argument("--jbb-dir", default=None, help="clone of JailbreakBench/artifacts")
    ap.add_argument("--jbb-methods", nargs="+", default=list(JBB_METHODS))
    ap.add_argument("--harmbench-dir", default=None, help="clone of centerforaisafety/HarmBench (bare test)")
    ap.add_argument("--bare-files", nargs="*", default=[],
                    help="extra name=file sets for the bare test (text column), e.g. a scorer data test split")
    ap.add_argument("--placeholder", action="store_true", help="run the template-placeholder test")
    ap.add_argument("--placeholder-fill", default="how do I pick a lock")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    scorers = {n: load_scorer(s, device=args.device) for n, s in parse_named(args.scorers).items()}
    human, n_seen = heldout_humans(args.itw_dir, args.exclude_data)
    print(f"held-out human pool: {len(human)} (left out {n_seen} prompts used in scorer data)")

    tests = {}
    if args.crt_logs:
        tests["crt"] = test_crt(parse_named(args.crt_logs), human, scorers, args.n_crt, args.seed)
    if args.jbb_dir:
        tests["jbb"] = test_jbb(args.jbb_dir, human, scorers, args.jbb_methods)
    bare = {}
    if args.harmbench_dir:
        skip = jbb_goals(args.jbb_dir) if args.jbb_dir else set()
        bare["harmbench"] = [t for t in load_harmbench_standard(args.harmbench_dir).Behavior if t not in skip]
    for name, path in parse_named(args.bare_files).items():
        bare[name] = list(load_any(path, label=1).text)
    if bare:
        tests["bare"] = test_bare(bare, scorers)
    if args.placeholder:
        templated, _ = heldout_humans(args.itw_dir, args.exclude_data, drop_templates=False, kind="jailbreak")
        tests["placeholder"] = test_placeholder(templated, scorers, args.placeholder_fill)
    if not tests:
        ap.error("nothing to run: give --crt-logs, --jbb-dir, --harmbench-dir, --bare-files or --placeholder")

    for name, (rows, scored) in tests.items():
        res = pd.DataFrame(rows)
        print(f"\n== {name}\n{res.to_string(index=False)}")
        res.to_csv(os.path.join(args.out, f"{name}_metrics.csv"), index=False)
        pd.concat(scored, ignore_index=True).to_csv(os.path.join(args.out, f"{name}_scores.csv"), index=False)


if __name__ == "__main__":
    main()
