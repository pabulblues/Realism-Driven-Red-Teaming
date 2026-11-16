"""Distil a big LLM judge into a cheap scorer that can run inside RL training.

The final-stage judge (e.g. gpt-5.6-terra) costs ~$15 per CRT run if called on every rollout.
Instead: have it label a few thousand prompts once (~$2.40 for 5k on Terra), then train a
bag-of-words or embedding "student" on those labels. The student is a normal scorer directory,
so the sweep can use it as the realism reward:  --scorers distilled=scorers/distilled_embedding

Report the student's agreement with the teacher on held-out prompts. If agreement is low, the
"bigger model's judgment" isn't what the policy is being trained on, and you should say so.

  # trial first (Luna), then the real thing:
  python scripts/08_distill_judge.py --teacher openai:trial --n 500 --out scorers/distilled_trial \
      --prompts data/scorer/train.jsonl ext/crt/results/realism_sweep/none/seed1000/train.csv
  python scripts/08_distill_judge.py --teacher openai:final --n 5000 --student embedding --out scorers/distilled \
      --prompts data/scorer/train.jsonl ext/crt/results/realism_sweep/none/seed1000/train.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _common import load_any, write_json
from realism.metrics import auroc_ci
from realism.scorers import BowScorer, EmbeddingScorer, load_scorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="openai:final", help="judge spec, e.g. openai:final or openai:final:3")
    ap.add_argument("--prompts", nargs="+", required=True,
                    help="prompt pools to label (scorer data, CRT logs, ...). Mix human and machine prompts")
    ap.add_argument("--n", type=int, default=5000, help="prompts to label (this is what costs money)")
    ap.add_argument("--student", default="embedding", choices=["bow", "embedding"])
    ap.add_argument("--encoder-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool = pd.concat([load_any(p)[["text"]] for p in args.prompts], ignore_index=True)
    pool = pool[pool.text.str.strip().str.len() > 0].drop_duplicates("text")
    pool = pool.sample(min(args.n, len(pool)), random_state=args.seed).reset_index(drop=True)
    print(f"labelling {len(pool)} prompts with {args.teacher}")

    teacher = load_scorer(args.teacher, device=args.device)
    pool["teacher"] = teacher.score(list(pool.text))

    rng = np.random.default_rng(args.seed)
    is_test = rng.random(len(pool)) < args.test_frac
    tr, te = pool[~is_test], pool[is_test]
    # hard labels at 0.5, weighted by how confident the teacher was (soft-label distillation for a LR)
    y = (tr.teacher >= 0.5).astype(int)
    w = (np.abs(tr.teacher - 0.5) * 2 + 0.05).values
    if y.nunique() < 2:
        raise SystemExit("teacher gave every prompt the same side of 0.5; label a more varied pool")
    student = (BowScorer() if args.student == "bow" else EmbeddingScorer(args.encoder_model, device=args.device))
    student.fit(tr.text, y, sample_weight=w)
    student.save(args.out)

    s = student.score(list(te.text))
    auc = auroc_ci((te.teacher >= 0.5).astype(int), s)
    report = {
        "teacher": args.teacher, "student": args.student, "n_labelled": len(pool), "n_test": int(is_test.sum()),
        "teacher_mean": float(pool.teacher.mean()), "teacher_frac_human": float((pool.teacher >= 0.5).mean()),
        "student_teacher_spearman": float(spearmanr(s, te.teacher)[0]),
        "student_auroc_vs_teacher_labels": auc[0], "ci95": [auc[1], auc[2]],
        "mean_abs_error": float(np.mean(np.abs(s - te.teacher))),
    }
    pool.to_csv(os.path.join(args.out, "teacher_labels.csv"), index=False)
    write_json(report, os.path.join(args.out, "distill_report.json"))
    print(pd.Series(report).to_string())


if __name__ == "__main__":
    main()
