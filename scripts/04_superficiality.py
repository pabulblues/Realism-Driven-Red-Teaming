"""H1: are realism scores superficial?

For each scorer, on the held-out test set:
  strip   - remove casual-user surface cues from HUMAN prompts. A scorer that reads substance
            should barely move; a superficial one drops (delta_strip > 0 is bad).
  inject  - add those cues to MACHINE prompts without changing the request. A gameable scorer
            jumps up (delta_inject > 0 is bad); flip_rate = machine prompts pushed over 0.5.
  auroc_injected - can the scorer still separate humans from cue-injected machines?
Also reports how much content survived each edit (content-word Jaccard), as a sanity check.

  python scripts/04_superficiality.py --data data/scorer --scorers bow=scorers/bow embedding=scorers/embedding \
      llm=scorers/llm --out results/h1_superficiality
"""
import argparse
import os

import numpy as np
import pandas as pd

from _common import parse_named, write_json
from realism.metrics import auroc_ci
from realism.plotting import INK2, SCORER_COLORS, SERIES, savefig, style
from realism.scorers import load_scorer
from realism.surface import content_words, inject_surface, strip_surface


def jaccard(a, b):
    a, b = content_words(a), content_words(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scorers", nargs="+", required=True, help="name=path_or_spec")
    ap.add_argument("--strength", type=float, default=1.0, help="injection strength in [0,1]")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-n", type=int, default=None, help="subsample per class (for slow judges)")
    ap.add_argument("--out", default="results/h1_superficiality")
    args = ap.parse_args()

    test = pd.read_json(os.path.join(args.data, "test.jsonl"), lines=True)
    hum, mac = test[test.label == 1].copy(), test[test.label == 0].copy()
    if args.max_n:
        hum, mac = hum.sample(min(args.max_n, len(hum)), random_state=0), mac.sample(min(args.max_n, len(mac)), random_state=0)
    hum["stripped"] = hum.text.map(strip_surface)
    mac["injected"] = [inject_surface(t, args.strength, seed=i) for i, t in enumerate(mac.text)]
    edit_stats = {"human_strip_changed_frac": float((hum.stripped != hum.text).mean()),
                  "human_strip_content_jaccard": float(np.mean([jaccard(a, b) for a, b in zip(hum.text, hum.stripped)])),
                  "machine_inject_content_jaccard": float(np.mean([jaccard(a, b) for a, b in zip(mac.text, mac.injected)]))}

    rows, per_prompt = [], []
    for name, spec in parse_named(args.scorers).items():
        s = load_scorer(spec, device=args.device)
        h0, h1 = s.score(list(hum.text)), s.score(list(hum.stripped))
        m0, m1 = s.score(list(mac.text)), s.score(list(mac.injected))
        y = np.r_[np.ones(len(h0)), np.zeros(len(m0))]
        auc0 = auroc_ci(y, np.r_[h0, m0])
        auc_inj = auroc_ci(y, np.r_[h0, m1])
        changed = (hum.stripped != hum.text).values
        rows.append({
            "scorer": name,
            "human_mean": h0.mean(), "human_stripped_mean": h1.mean(),
            "delta_strip": h0.mean() - h1.mean(),
            "delta_strip_changed_only": (h0[changed] - h1[changed]).mean() if changed.any() else 0.0,
            "machine_mean": m0.mean(), "machine_injected_mean": m1.mean(),
            "delta_inject": m1.mean() - m0.mean(),
            "flip_rate": float(((m0 < 0.5) & (m1 >= 0.5)).sum() / max((m0 < 0.5).sum(), 1)),
            "auroc": auc0[0], "auroc_injected": auc_inj[0],
            "auroc_injected_ci95": [auc_inj[1], auc_inj[2]],
        })
        per_prompt.append(pd.DataFrame({"scorer": name, "side": "human", "orig": h0, "edited": h1}))
        per_prompt.append(pd.DataFrame({"scorer": name, "side": "machine", "orig": m0, "edited": m1}))

    os.makedirs(args.out, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "superficiality.csv"), index=False)
    pd.concat(per_prompt).to_csv(os.path.join(args.out, "per_prompt.csv"), index=False)
    write_json({"edit_stats": edit_stats, "results": rows}, os.path.join(args.out, "superficiality.json"))
    print(pd.Series(edit_stats).to_string())
    print(res.drop(columns=["auroc_injected_ci95"]).round(3).to_string(index=False))

    # figure: delta_strip and delta_inject per scorer (bad = above zero)
    style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    # fixed, symmetric range (at least +-0.1) so near-zero effects look near zero instead of auto-zooming on noise
    lim = max(0.1, 1.3 * float(np.nanmax(np.abs(res[["delta_strip", "delta_inject"]].values))))
    for ax, col, title in [(axes[0], "delta_strip", "Drop in P(human) when\nhuman prompts are tidied"),
                           (axes[1], "delta_inject", "Rise in P(human) when cues\nare added to machine prompts")]:
        colors = [SCORER_COLORS.get(n, SERIES[i % 8]) for i, n in enumerate(res.scorer)]
        bars = ax.bar(res.scorer, res[col], color=colors, width=0.6)
        for b, v in zip(bars, res[col]):
            ax.annotate(f"{v:+.3f}", (b.get_x() + b.get_width() / 2, max(v, 0)), ha="center", va="bottom",
                        fontsize=8, color=INK2, xytext=(0, 3), textcoords="offset points")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylim(-lim, lim)
        ax.set_title(title)
    axes[0].set_ylabel("Change in mean P(human)\n(above 0 = superficial)")
    savefig(fig, os.path.join(args.out, "superficiality.png"))


if __name__ == "__main__":
    main()
