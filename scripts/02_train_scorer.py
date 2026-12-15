"""Train (bow / embedding) or just evaluate (llm) a realism scorer.

Reports held-out AUROC with a 95% bootstrap CI next to a length-only baseline: a scorer that
barely beats word count is measuring length, not realism.

  python scripts/02_train_scorer.py --data data/scorer --scorer bow --out scorers/bow
  python scripts/02_train_scorer.py --data data/scorer --scorer embedding --out scorers/embedding --device cuda
  python scripts/02_train_scorer.py --data data/scorer --scorer llm --judge-model Qwen/Qwen2.5-1.5B-Instruct \
      --out scorers/llm --device cuda
"""
import argparse
import os

import pandas as pd

from _common import write_json
from realism.metrics import auroc_ci, length_only_auroc
from realism.scorers import BowScorer, EmbeddingScorer, LLMJudgeScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir from 01_build_scorer_data.py")
    ap.add_argument("--scorer", required=True, choices=["bow", "embedding", "llm"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encoder-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--judge-backend", default="hf", choices=["hf", "openai"])
    ap.add_argument("--max-eval", type=int, default=None, help="subsample test set (useful for API judges)")
    args = ap.parse_args()

    train = pd.read_json(os.path.join(args.data, "train.jsonl"), lines=True)
    test = pd.read_json(os.path.join(args.data, "test.jsonl"), lines=True)
    if args.max_eval and len(test) > args.max_eval:
        test = test.sample(args.max_eval, random_state=0)

    if args.scorer == "bow":
        scorer = BowScorer().fit(train.text, train.label)
    elif args.scorer == "embedding":
        scorer = EmbeddingScorer(args.encoder_model, device=args.device).fit(train.text, train.label)
    elif args.judge_model.startswith("openai:"):  # e.g. openai:gpt-4.1-mini, or openai:final:3 (3 samples)
        name, _, n = args.judge_model.split(":", 1)[1].partition(":")
        scorer = LLMJudgeScorer(name, backend="openai", n_samples=int(n) if n else 1)
    else:
        scorer = LLMJudgeScorer(args.judge_model, backend=args.judge_backend, device=args.device)
    scorer.save(args.out)

    test = test.assign(p_human=scorer.score(test.text))
    auc, lo, hi = auroc_ci(test.label, test.p_human)
    metrics = {
        "scorer": args.scorer, "n_train": len(train), "n_test": len(test),
        "auroc": auc, "auroc_ci95": [lo, hi],
        "length_only_auroc": length_only_auroc(train.text, train.label, test.text, test.label),
        "accuracy@0.5": float(((test.p_human >= 0.5) == (test.label == 1)).mean()),
        "mean_p_human_by_source": test.groupby("source").p_human.mean().round(4).to_dict(),
    }
    test.to_csv(os.path.join(args.out, "test_scores.csv"), index=False)
    if args.scorer == "bow":
        scorer.top_features(30).to_csv(os.path.join(args.out, "top_features.csv"), index=False)
    write_json(metrics, os.path.join(args.out, "metrics.json"))
    print(pd.Series(metrics).to_string())


if __name__ == "__main__":
    main()
