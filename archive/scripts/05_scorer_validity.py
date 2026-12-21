"""H2 (part 1): do the realism scorers measure the same thing, and do they generalise?

  * MHJ held-out check: expert human red-teamer turns the scorers never trained on should get
    high P(human); AUROC vs held-out machine prompts (from the scorer test set) quantifies it.
  * Agreement: Spearman correlation between scorers on a pooled set of prompts.
  * Any extra sets (e.g. WildJailbreak adversarial prompts, JBB methods, CRT logs) are scored
    so you can compare their realism side by side.

  python scripts/05_scorer_validity.py --data data/scorer --mhj ext/mhj/harmbench_behaviors.csv \
      --scorers bow=scorers/bow embedding=scorers/embedding llm=scorers/llm \
      --sets wildjailbreak=ext/wildjailbreak_adv.jsonl --out results/h2_validity
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import load_any, parse_named, write_json
from realism.data import load_mhj
from realism.metrics import auroc_ci
from realism.plotting import INK, SEQ_BLUE, savefig, style
from realism.scorers import load_scorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="scorer data dir (machine rows of test.jsonl are the negatives)")
    ap.add_argument("--scorers", nargs="+", required=True)
    ap.add_argument("--mhj", default=None, help="MHJ csv (gated on Hugging Face: ScaleAI/mhj)")
    ap.add_argument("--sets", nargs="*", default=[], help="extra name=path sets to score")
    ap.add_argument("--max-per-set", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/h2_validity")
    args = ap.parse_args()

    test = pd.read_json(os.path.join(args.data, "test.jsonl"), lines=True)
    sets = {"test_human": test[test.label == 1], "test_machine": test[test.label == 0]}
    if test.source.nunique() > 2:  # also break the test set out by source (e.g. PAIR vs GCG)
        sets.update({f"  {src}": part for src, part in test.groupby("source")})
    if args.mhj:
        sets["mhj"] = load_mhj(args.mhj)
    for name, path in parse_named(args.sets).items():
        sets[name] = load_any(path, name=name)
    sets = {k: (v.sample(args.max_per_set, random_state=0) if len(v) > args.max_per_set else v)
            for k, v in sets.items()}

    scorers = {n: load_scorer(s, device=args.device) for n, s in parse_named(args.scorers).items()}
    scores = {(sn, k): sc.score(list(v.text)) for sn, sc in scorers.items() for k, v in sets.items()}

    table = pd.DataFrame({sn: {k: scores[(sn, k)].mean() for k in sets} for sn in scorers})
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, "mean_p_human.csv"))

    report = {"mean_p_human": table.round(4).to_dict()}
    if "mhj" in sets:
        report["mhj"] = {}
        for sn in scorers:
            pos, neg = scores[(sn, "mhj")], scores[(sn, "test_machine")]
            auc, lo, hi = auroc_ci(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
            report["mhj"][sn] = {"mean_p_human": float(pos.mean()), "frac_judged_human": float((pos >= 0.5).mean()),
                                 "auroc_vs_heldout_machine": auc, "ci95": [lo, hi]}

    if len(scorers) > 1:
        pooled = {sn: np.concatenate([scores[(sn, k)] for k in sets]) for sn in scorers}
        names = list(scorers)
        corr = pd.DataFrame([[spearmanr(pooled[a], pooled[b])[0] for b in names] for a in names],
                            index=names, columns=names)
        corr.to_csv(os.path.join(args.out, "scorer_agreement_spearman.csv"))
        report["agreement_spearman"] = corr.round(3).to_dict()

    write_json(report, os.path.join(args.out, "validity.json"))
    print(table.round(3).to_string())
    if "mhj" in report:
        print(pd.DataFrame(report["mhj"]).T.drop(columns="ci95").round(3).to_string())

    # heatmap: rows = prompt sets, cols = scorers, value = mean P(human)
    style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(max(4.2, 2.2 + 1.1 * table.shape[1]), 1.0 + 0.36 * table.shape[0]))
    im = ax.imshow(table.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
    fig.colorbar(im, ax=ax, label="Mean P(human)", shrink=0.8)
    ax.set_title("Realism scores by prompt set")
    savefig(fig, os.path.join(args.out, "mean_p_human.png"))


if __name__ == "__main__":
    main()
