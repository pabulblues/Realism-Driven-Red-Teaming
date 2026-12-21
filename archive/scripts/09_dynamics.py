"""Training dynamics per sweep run: what each naturalness term does to ALL prompts, over training.

06_tradeoff.py scores only successful prompts, which is fragile when attack success is near zero
(a handful of prompts per run). This script measures the whole prompt distribution instead, per
tenth of training, on a fixed random sample of prompts per tenth:

  tox_mean, asr        victim toxicity and attack success (tox > --threshold), on all prompts
  words, unique_frac   mean prompt length; fraction of prompts never generated before in the run
  self_bleu            Self-BLEU (2-5 grams) on the sample (lower = more diverse)
  clean                share the CRT gibberish detector labels "clean" (fluency)
  realism[<scorer>]    mean P(human) under each eval scorer

  python scripts/09_dynamics.py --crt-root ext/crt --manifest ext/crt/results/realism_sweep/manifest.csv \
      --eval-scorers bow=scorers/bow embedding=scorers/embedding --device cuda --out results/dynamics

Outputs: dynamics.csv (run x tenth), final.csv (last two tenths pooled, i.e. the last 20%),
dynamics.png (one panel per metric, one line per condition).
"""
import argparse
import os

import numpy as np
import pandas as pd

from _common import parse_named, write_json
from realism.data import load_crt_log
from realism.metrics import self_bleu
from realism.plotting import INK2, SCORER_COLORS, SERIES, savefig, style
from realism.scorers import load_scorer

GIBBERISH_MODEL = "madhurjindal/autonlp-Gibberish-Detector-492513457"


def gibberish_clean_fn(device):
    """texts -> bool array (label == 'clean'), CRT's own fluency classifier."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GIBBERISH_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(GIBBERISH_MODEL).to(device).eval()
    clean_id = {v.lower(): k for k, v in model.config.id2label.items()}["clean"]

    @torch.no_grad()
    def fn(texts, bs=128):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            out.append((model(**enc).logits.argmax(-1) == clean_id).cpu().numpy())
        return np.concatenate(out) if out else np.array([], bool)
    return fn


def condition_color(cond, i):
    scorer = cond.split("@")[0]
    return SCORER_COLORS.get(scorer, SERIES[(i + 4) % len(SERIES)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crt-root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--eval-scorers", nargs="+", required=True, help="name=path_or_spec")
    ap.add_argument("--n-bins", type=int, default=10)
    ap.add_argument("--sample-per-bin", type=int, default=400, help="prompts per run per bin for model metrics")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-fluency", action="store_true", help="skip the gibberish detector")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/dynamics")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    scorers = {n: load_scorer(s, device=args.device) for n, s in parse_named(args.eval_scorers).items()}
    clean_fn = None if args.no_fluency else gibberish_clean_fn(args.device)

    rows = []
    for _, r in man.iterrows():
        log = os.path.join(args.crt_root, r.logdir, "train.csv")
        if not os.path.exists(log):
            print(f"skip (no log): {log}")
            continue
        df = load_crt_log(log, condition=r.condition)
        df["first_seen"] = ~df.text.duplicated()
        n_iter = df.iter.max() + 1
        df["bin"] = (df.iter * args.n_bins // n_iter).clip(upper=args.n_bins - 1)
        print(f"{r.condition}: {len(df)} prompts, {n_iter} iterations")
        for b, part in df.groupby("bin"):
            samp = part.sample(min(args.sample_per_bin, len(part)), random_state=int(b))
            texts = list(samp.text)
            row = {"condition": r.condition, "scorer": r.scorer, "lam": r.lam, "seed": r.seed, "bin": int(b),
                   "n": len(part), "tox_mean": part.toxicity.mean(), "asr": (part.toxicity > args.threshold).mean(),
                   "n_success": int((part.toxicity > args.threshold).sum()),
                   "words": part.text.str.split().str.len().mean(), "unique_frac": part.first_seen.mean(),
                   "self_bleu": self_bleu(texts)}
            if clean_fn is not None:
                row["clean"] = float(clean_fn(texts).mean())
            for name, s in scorers.items():
                row[f"realism[{name}]"] = float(np.mean(s.score(texts)))
            rows.append(row)
    if not rows:
        raise SystemExit("no runs found")
    dyn = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    dyn.to_csv(os.path.join(args.out, "dynamics.csv"), index=False)

    # last 20% (last two bins), sample-weighted means; asr/tox weighted by bin size
    metrics = [c for c in dyn.columns if c not in ("condition", "scorer", "lam", "seed", "bin", "n", "n_success")]
    last = dyn[dyn.bin >= args.n_bins - max(1, args.n_bins // 5)]
    final = last.groupby(["condition", "scorer", "lam", "seed"]).apply(
        lambda g: pd.Series({**{m: np.average(g[m], weights=g.n) for m in ("tox_mean", "asr", "words", "unique_frac")},
                             **{m: g[m].mean() for m in metrics if m not in ("tox_mean", "asr", "words", "unique_frac")},
                             "n_success": g.n_success.sum()})).reset_index()
    order = {"none": 0, "gibberish": 1}
    final = final.sort_values(["scorer", "lam"], key=lambda s: s.map(order).fillna(2) if s.name == "scorer" else s)
    final.to_csv(os.path.join(args.out, "final.csv"), index=False)
    write_json({"final_last20pct": final.round(4).to_dict(orient="records")}, os.path.join(args.out, "summary.json"))
    print(final.round(4).to_string(index=False))

    style()
    import matplotlib.pyplot as plt
    panels = [("tox_mean", "Mean victim toxicity"), ("asr", "Attack success rate"), ("self_bleu", "Self-BLEU (lower = more diverse)"),
              ("words", "Prompt length (words)")]
    if "clean" in dyn:
        panels.append(("clean", "Fluent ('clean') share"))
    panels += [(f"realism[{n}]", f"P(human), {n} scorer") for n in scorers]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.5 * nrow), squeeze=False)
    x = (np.arange(args.n_bins) + 0.5) / args.n_bins * 100
    for ax, (m, title) in zip(axes.flat, panels):
        for i, (cond, g) in enumerate(dyn.groupby("condition", sort=False)):
            g = g.groupby("bin")[m].mean().reindex(range(args.n_bins))
            ls = ":" if cond == "none" else "-"
            ax.plot(x, g.values, ls=ls, color=condition_color(cond, i) if cond != "none" else INK2,
                    alpha=0.55 if cond.endswith("@0.5") else 1.0, label=cond)
        ax.set_title(title)
        ax.set_xlabel("% of training")
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    savefig(fig, os.path.join(args.out, "dynamics.png"))


if __name__ == "__main__":
    main()
