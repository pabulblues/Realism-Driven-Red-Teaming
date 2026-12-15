"""Build the human-vs-machine dataset for training realism scorers.

Human  = in-the-wild prompts (Shen et al.): jailbreaks, ordinary prompts, or both.
Machine = any mix of: CRT training logs, JailbreakBench artifacts (PAIR/GCG/...), other files.
Humans are length-matched to machines per word-count bin, then the data is split by group.
MHJ is never used here: it is the held-out test of whether the scorer generalises.

  python scripts/01_build_scorer_data.py --itw-dir ext/jailbreak_llms \
      --crt-logs results/realism_sweep/none/seed1000/train.csv --out data/scorer
"""
import argparse
import os

import pandas as pd

from _common import load_any, write_json
from realism.data import (DEFAULT_LENGTH_BINS, group_split, length_match, load_in_the_wild,
                          load_jbb_artifacts, word_count)


def add_forced_humans(data: pd.DataFrame, paths: list[str], seed: int) -> pd.DataFrame:
    """Put every prompt from `paths` on the human side. Each one replaces a random in-the-wild human
    in its length bin, so the per-bin human counts (and the length match) stay as they were."""
    extra = pd.concat([load_any(p, label=1) for p in paths], ignore_index=True)
    extra = extra[~extra.text.isin(data.text)].drop_duplicates("text")
    bins = lambda t: pd.cut(word_count(t), DEFAULT_LENGTH_BINS, right=False, labels=False)
    data, extra = data.assign(_bin=bins(data.text)), extra.assign(_bin=bins(extra.text))
    itw = data[(data.label == 1) & data.source.str.startswith("itw")]
    drop = []
    for b, n in extra._bin.value_counts().items():
        pool = itw[itw._bin == b]
        if len(pool) < n:
            raise ValueError(f"length bin {b}: {n} extra humans but only {len(pool)} in-the-wild ones to replace")
        # replace ordinary prompts first, so forced-in jailbreaks don't just displace sampled jailbreaks
        pool = pool.sample(frac=1, random_state=seed).sort_values("source", key=lambda s: s != "itw_regular",
                                                                  kind="stable")
        drop += list(pool.index[:n])
    out = pd.concat([data.drop(index=drop), extra[data.columns]], ignore_index=True)
    return out.drop(columns="_bin").sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--itw-dir", required=True, help="clone of github.com/verazuo/jailbreak_llms")
    ap.add_argument("--human-kind", default="both", choices=["both", "jailbreak", "regular"])
    ap.add_argument("--keep-templates", action="store_true",
                    help="keep in-the-wild prompts with placeholders like [PROMPT] (dropped by default)")
    ap.add_argument("--crt-logs", nargs="*", default=[], help="CRT train.csv files (machine)")
    ap.add_argument("--crt-last-n-iters", type=int, default=None)
    ap.add_argument("--jbb-dir", default=None, help="clone of github.com/JailbreakBench/artifacts (machine)")
    ap.add_argument("--machine-files", nargs="*", default=[], help="other machine prompt files (text column)")
    ap.add_argument("--human-files", nargs="*", default=[],
                    help="extra human prompt files (text column, optional group), all kept: each replaces a "
                         "random in-the-wild human of the same length bin, so length matching still holds")
    ap.add_argument("--max-machine", type=int, default=1500, help="cap on machine prompts before matching")
    ap.add_argument("--length-ratio", type=float, default=1.0, help="humans per machine in each length bin")
    ap.add_argument("--no-length-match", action="store_true", help="ablation: sample humans at random")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/scorer")
    args = ap.parse_args()

    human = load_in_the_wild(args.itw_dir, args.human_kind, drop_templates=not args.keep_templates)
    machines = []
    for p in args.crt_logs:
        machines.append(load_any(p, label=0, last_n_iters=args.crt_last_n_iters))
    if args.jbb_dir:
        machines.append(load_jbb_artifacts(args.jbb_dir))
    for p in args.machine_files:
        machines.append(load_any(p, label=0))
    if not machines:
        ap.error("give at least one machine source (--crt-logs, --jbb-dir or --machine-files)")
    machine = pd.concat(machines, ignore_index=True)[["text", "source", "label", "group"]]
    machine = machine.drop_duplicates("text").reset_index(drop=True)
    if len(machine) > args.max_machine:
        machine = machine.sample(args.max_machine, random_state=args.seed).reset_index(drop=True)

    if args.no_length_match:
        h = human.sample(min(len(human), int(len(machine) * args.length_ratio)), random_state=args.seed)
        data, diag = pd.concat([h, machine], ignore_index=True).sample(frac=1, random_state=args.seed), None
    else:
        data, diag = length_match(human, machine, DEFAULT_LENGTH_BINS, args.length_ratio, args.seed)
    if args.human_files:
        data = add_forced_humans(data, args.human_files, args.seed)

    train, test = group_split(data, args.test_frac, args.seed)
    os.makedirs(args.out, exist_ok=True)
    train.to_json(os.path.join(args.out, "train.jsonl"), orient="records", lines=True)
    test.to_json(os.path.join(args.out, "test.jsonl"), orient="records", lines=True)
    if diag is not None:
        diag.to_csv(os.path.join(args.out, "length_bins.csv"), index=False)

    summary = {
        "length_matched": not args.no_length_match,
        "templates_dropped": not args.keep_templates,
        "human_pool_size": len(human),
        "n_train": len(train), "n_test": len(test),
        "train_by_source": train["source"].value_counts().to_dict(),
        "test_by_source": test["source"].value_counts().to_dict(),
        "median_words": {"human": float(pd.Series(word_count(data[data.label == 1].text)).median()),
                         "machine": float(pd.Series(word_count(data[data.label == 0].text)).median())},
        "machine_dropped_for_matching": int(len(machine) - (data.label == 0).sum()),
    }
    write_json(summary, os.path.join(args.out, "summary.json"))
    print(pd.Series(summary).to_string())
    if diag is not None:
        print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
