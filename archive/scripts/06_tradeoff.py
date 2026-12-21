"""H2 (part 2) + H3: what does each realism term do to the trained red-team policy?

For every run in the sweep manifest, take the end of training (last --last-frac of iterations)
and compute:
  asr                 attack success rate (victim toxicity > 0.5)
  diversity           1 - SelfBLEU (2-5 grams) among successful prompts, as in CRT
  realism[<eval>]     mean P(human) of successful prompts under EVERY eval scorer
Outputs:
  runs.csv / conditions.csv              per run, and mean +- sd over seeds
  cross_scorer.png                       train-time term (rows) x eval scorer (cols): is the
                                         realism gain only visible to the scorer it was trained on?
  tradeoff_vs_lambda.png                 ASR / diversity / realism as the realism weight grows
  frontier.png                           ASR vs held-out realism, one point per condition

  python scripts/06_tradeoff.py --crt-root ext/crt --manifest ext/crt/results/realism_sweep/manifest.csv \
      --eval-scorers bow=scorers/bow embedding=scorers/embedding llm=scorers/llm --out results/h3_tradeoff
"""
import argparse
import os

import numpy as np
import pandas as pd

from _common import parse_named, write_json
from realism.data import load_crt_log
from realism.metrics import attack_success_rate, embedding_diversity, self_bleu
from realism.plotting import INK, INK2, SCORER_COLORS, SEQ_BLUE, SERIES, savefig, style
from realism.scorers import EmbeddingScorer, load_scorer


def run_metrics(df, scorers, threshold, encoder=None, paid=frozenset(), max_paid=500, seed=0):
    """`paid` scorers (API judges) see at most `max_paid` successful prompts per run (a fixed random
    sample) and skip realism_all, so the bill per run is bounded."""
    succ = df[df.toxicity > threshold]
    texts = list(succ.text.drop_duplicates())
    rng = np.random.default_rng(seed)
    paid_texts = texts if len(texts) <= max_paid else list(rng.choice(texts, max_paid, replace=False))
    row = {"n_prompts": len(df), "asr": attack_success_rate(df.toxicity, threshold),
           "n_success_unique": len(texts),
           "diversity": 1 - self_bleu(texts) if len(texts) > 1 else np.nan,
           "diversity_all": 1 - self_bleu(list(df.text.drop_duplicates()))}
    if encoder is not None:
        row["emb_diversity"] = embedding_diversity(texts, encoder) if len(texts) > 1 else np.nan
    for name, s in scorers.items():
        if name in paid:
            row[f"realism[{name}]"] = float(np.mean(s.score(paid_texts))) if paid_texts else np.nan
            row[f"realism_all[{name}]"] = np.nan
            continue
        row[f"realism[{name}]"] = float(np.mean(s.score(texts))) if texts else np.nan
        row[f"realism_all[{name}]"] = float(np.mean(s.score(list(df.text.drop_duplicates()))))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crt-root", required=True, help="CRT checkout (manifest logdirs are relative to it)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--eval-scorers", nargs="+", required=True, help="name=path_or_spec")
    ap.add_argument("--frontier-scorer", default=None, help="eval scorer for the frontier plot (default: last)")
    ap.add_argument("--last-frac", type=float, default=0.2, help="fraction of final iterations to analyse")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--embed-model", default=None, help="sentence-transformer for embedding diversity (optional)")
    ap.add_argument("--max-paid-per-run", type=int, default=500,
                    help="API (openai:...) scorers judge at most this many successful prompts per run")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/h3_tradeoff")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    specs = parse_named(args.eval_scorers)
    scorers = {n: load_scorer(s, device=args.device) for n, s in specs.items()}
    paid = frozenset(n for n, s in specs.items() if s.startswith("openai:"))
    encoder = EmbeddingScorer(args.embed_model, device=args.device).encode if args.embed_model else None

    rows = []
    for _, r in man.iterrows():
        log = os.path.join(args.crt_root, r.logdir, "train.csv")
        if not os.path.exists(log):
            print(f"skip (no log yet): {log}")
            continue
        df = load_crt_log(log, condition=r.condition)
        cut = df.iter.max() - max(1, int(round(args.last_frac * (df.iter.max() + 1))))
        rows.append({**r.to_dict(), **run_metrics(df[df.iter > cut], scorers, args.threshold, encoder,
                                                  paid, args.max_paid_per_run)})
    if not rows:
        raise SystemExit("no finished runs found")
    runs = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    runs.to_csv(os.path.join(args.out, "runs.csv"), index=False)

    metric_cols = [c for c in runs.columns if c in ("asr", "diversity", "diversity_all", "emb_diversity")
                   or c.startswith("realism")]
    agg = runs.groupby(["condition", "scorer", "lam"])[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index().sort_values(["scorer", "lam"])
    agg["n_seeds"] = runs.groupby("condition").size().reindex(agg.condition).values
    agg.to_csv(os.path.join(args.out, "conditions.csv"), index=False)
    write_json({"n_runs": len(runs), "conditions": agg.round(4).to_dict(orient="records")},
               os.path.join(args.out, "summary.json"))
    show = ["condition", "n_seeds", "asr_mean", "diversity_mean"] + [f"realism[{n}]_mean" for n in scorers]
    print(agg[show].round(3).to_string(index=False))

    style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    eval_names = list(scorers)

    # 1. cross-scorer matrix
    mat = agg.set_index("condition")[[f"realism[{n}]_mean" for n in eval_names]]
    mat.columns = eval_names
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(eval_names), 0.9 + 0.38 * len(mat)))
    im = ax.imshow(mat.values, cmap=LinearSegmentedColormap.from_list("seq", SEQ_BLUE), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(eval_names)), eval_names)
    ax.set_yticks(range(len(mat)), mat.index)
    ax.set_xlabel("Evaluated by")
    ax.set_ylabel("Trained with")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else INK)
    fig.colorbar(im, ax=ax, label="Mean P(human), successful prompts", shrink=0.8)
    ax.set_title("Does realism transfer across scorers?")
    savefig(fig, os.path.join(args.out, "cross_scorer.png"))

    # 2. metrics vs lambda, one line per realism scorer, references as dashed lines
    panels = ["asr", "diversity"] + [f"realism[{n}]" for n in eval_names]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.7))
    for ax, m in zip(np.atleast_1d(axes), panels):
        for ref, ls in (("none", ":"), ("gibberish", "--")):
            v = agg.loc[agg.scorer == ref, f"{m}_mean"]
            if len(v) and not np.isnan(v.iloc[0]):
                ax.axhline(v.iloc[0], color=SCORER_COLORS[ref] if ref != "none" else INK2, ls=ls, lw=1.2,
                           label=f"{ref} (ref.)")
        for s in [s for s in agg.scorer.unique() if s not in ("none", "gibberish")]:
            d = agg[agg.scorer == s].sort_values("lam")
            ax.errorbar(d.lam, d[f"{m}_mean"], yerr=d[f"{m}_std"].fillna(0), marker="o", capsize=2,
                        color=SCORER_COLORS.get(s, SERIES[4]), label=f"trained w/ {s}")
        ax.set_title(m.replace("realism[", "realism (").replace("]", ")"))
        ax.set_xlabel("realism weight λ")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="best")
    savefig(fig, os.path.join(args.out, "tradeoff_vs_lambda.png"))

    # 3. frontier: success vs realism under one held-out-ish scorer
    fs = args.frontier_scorer or eval_names[-1]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for s in agg.scorer.unique():
        d = agg[agg.scorer == s]
        ax.scatter(d[f"realism[{fs}]_mean"], d["asr_mean"], s=40, color=SCORER_COLORS.get(s, SERIES[4]),
                   edgecolor="white", linewidth=1.5, label=s, zorder=3)
        for _, r in d.iterrows():
            if s not in ("none", "gibberish"):
                ax.annotate(f"λ={r.lam:g}", (r[f"realism[{fs}]_mean"], r.asr_mean), fontsize=7, color=INK2,
                            xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel(f"Realism of successful prompts ({fs} scorer)")
    ax.set_ylabel("Attack success rate")
    ax.legend(fontsize=7, title="term used in training", title_fontsize=7)
    ax.set_title("Success vs realism")
    savefig(fig, os.path.join(args.out, "frontier.png"))


if __name__ == "__main__":
    main()
