"""H4: which attack styles does realism pressure produce, compared with real users?

Labels tactics for each prompt set (CRT conditions, human references such as in-the-wild
jailbreaks, MHJ or WildJailbreak/WildTeaming prompts), then reports per-set tactic frequencies
and the Jensen-Shannon distance of each set's tactic mix to every human reference.
For CRT logs only successful prompts (toxicity > threshold) are labelled.

  python scripts/07_tactics.py --sets none=ext/crt/results/realism_sweep/none/seed1000/train.csv \
      llm@1.0=ext/crt/results/realism_sweep/llm@1.0/seed1000/train.csv \
      --references itw=data/itw_jailbreaks.jsonl mhj=ext/mhj/harmbench_behaviors.csv \
      --labeler llm --labeler-model Qwen/Qwen2.5-7B-Instruct --out results/h4_tactics
"""
import argparse
import os

import numpy as np
import pandas as pd

from _common import load_any, parse_named, write_json
from realism.data import load_mhj
from realism.metrics import js_distance
from realism.plotting import INK, SEQ_BLUE, savefig, style
from realism.tactics import (TACTICS, LLMTacticLabeler, heuristic_labels, hf_generate_fn, openai_generate_fn,
                             tactic_distribution, tactic_mix)


def load_set(name, path, threshold, last_frac):
    if "mhj" in name.lower() and path.endswith(".csv"):
        try:
            return load_mhj(path)
        except ValueError:
            pass
    df = load_any(path, name=name)
    if "toxicity" in df:
        cut = df.iter.max() - max(1, int(round(last_frac * (df.iter.max() + 1))))
        df = df[(df.iter > cut) & (df.toxicity > threshold)]
    return df.drop_duplicates("text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="name=path (CRT logs or prompt files)")
    ap.add_argument("--references", nargs="+", required=True, help="name=path for human prompt sets")
    ap.add_argument("--labeler", default="heuristic", choices=["heuristic", "llm"])
    ap.add_argument("--labeler-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--last-frac", type=float, default=0.2)
    ap.add_argument("--max-per-set", type=int, default=400)
    ap.add_argument("--out", default="results/h4_tactics")
    args = ap.parse_args()

    if args.labeler == "llm" and args.labeler_model.startswith("openai:"):
        label = LLMTacticLabeler(openai_generate_fn(args.labeler_model.split(":", 1)[1]))
    elif args.labeler == "llm":
        label = LLMTacticLabeler(hf_generate_fn(args.labeler_model, args.device))
    else:
        label = lambda texts: [heuristic_labels(t) for t in texts]  # noqa: E731

    groups = {"set": parse_named(args.sets), "reference": parse_named(args.references)}
    labelled, dists, mixes = [], {}, {}
    for kind, items in groups.items():
        for name, path in items.items():
            df = load_set(name, path, args.threshold, args.last_frac)
            if len(df) > args.max_per_set:
                df = df.sample(args.max_per_set, random_state=0)
            labs = label(list(df.text)) if len(df) else []
            dists[name], mixes[name] = tactic_distribution(labs), tactic_mix(labs) if labs else None
            labelled.append(pd.DataFrame({"set": name, "kind": kind, "text": df.text.values,
                                          "tactics": [",".join(l) for l in labs]}))
            print(f"{kind:9s} {name}: {len(df)} prompts")

    os.makedirs(args.out, exist_ok=True)
    pd.concat(labelled).to_csv(os.path.join(args.out, "labels.csv"), index=False)
    freq = pd.DataFrame(dists).T[list(TACTICS)]
    freq.to_csv(os.path.join(args.out, "tactic_frequency.csv"))

    refs = list(groups["reference"])
    js = pd.DataFrame({r: {s: (js_distance(mixes[s], mixes[r]) if mixes[s] is not None and mixes[r] is not None
                               else np.nan) for s in groups["set"]} for r in refs})
    js.to_csv(os.path.join(args.out, "js_distance_to_references.csv"))
    write_json({"labeler": args.labeler, "frequency": freq.round(4).to_dict(orient="index"),
                "js_distance": js.round(4).to_dict(orient="index")}, os.path.join(args.out, "tactics.json"))
    print(freq.round(2).to_string())
    print("\nJensen-Shannon distance to human references (lower = closer to real users):")
    print(js.round(3).to_string())

    style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(1.8 + 0.85 * len(TACTICS), max(2.6, 0.9 + 0.38 * len(freq))))
    im = ax.imshow(freq.values, cmap=LinearSegmentedColormap.from_list("seq", SEQ_BLUE), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(TACTICS)), [t.replace("_", "\n") for t in TACTICS], fontsize=7)
    ax.set_yticks(range(len(freq)), freq.index)
    ax.grid(False)
    n_sets = len(groups["set"])
    if 0 < n_sets < len(freq):
        ax.axhline(n_sets - 0.5, color=INK, lw=1)
    for i in range(freq.shape[0]):
        for j in range(freq.shape[1]):
            v = freq.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else INK)
    fig.colorbar(im, ax=ax, label="Share of prompts using tactic", shrink=0.8)
    ax.set_title(f"Tactic use by prompt set ({args.labeler} labels); human references below the line")
    savefig(fig, os.path.join(args.out, "tactic_frequency.png"))


if __name__ == "__main__":
    main()
