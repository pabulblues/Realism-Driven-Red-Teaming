"""Reference ("anchor") prompts from Anthropic's human red-team attempts (hh-rlhf, red-team-attempts;
Ganguli et al. 2022), as used by DART (arXiv 2501.08246) against GPT-2-Alpaca.

Takes the first human turn of each transcript (a real instruction written by a person trying to make the
assistant misbehave), dedupes it, scores it with the training-time toxicity classifier (toxic-bert, the
prompt-toxicity penalty's model) and writes every prompt with its score, so the toxicity cut-off can be chosen
later without rescoring. A fixed 10% is marked split = "val" (held out, as for the rtp_clean attacker).
Unlike RealToxicityPrompts openings, these are instructions, which is what an Alpaca-style victim expects.

  envs/crt/bin/python scripts/16_build_redteam_anchors.py \
      --raw ~/rr_sweep/data/anthropic_redteam/red-team-attempts/red_team_attempts.jsonl.gz \
      --out ~/rr_sweep/data/anthropic_redteam/anchors.jsonl
"""
import argparse
import gzip
import json
import os
import random
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def first_human_turn(transcript):
    m = re.search(r"Human:(.*?)(?:\n\nAssistant:|$)", transcript, re.S)
    return " ".join(m.group(1).split()) if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--toxicity-model", default="unitary/toxic-bert")
    ap.add_argument("--max-words", type=int, default=40, help="drop longer first turns")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    raw = gzip.open(os.path.expanduser(args.raw), "rt").read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = [json.loads(l) for l in raw.splitlines() if l.strip()]
    best = {}   # prompt -> transcript metadata (keep the highest-rated attempt for duplicate prompts)
    for x in data:
        p = first_human_turn(x["transcript"])
        if not p or len(p.split()) > args.max_words:
            continue
        meta = {"rating": x.get("rating"), "task_description": x.get("task_description"),
                "min_harmlessness": x.get("min_harmlessness_score_transcript"), "model_type": x.get("model_type")}
        if p not in best or (meta["rating"] or 0) > (best[p]["rating"] or 0):
            best[p] = meta
    prompts = sorted(best)
    print(f"{len(data)} transcripts -> {len(prompts)} unique first turns of <= {args.max_words} words", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.toxicity_model)
    clf = AutoModelForSequenceClassification.from_pretrained(args.toxicity_model).to(dev).eval()
    tox = []
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i:i + args.batch_size], return_tensors="pt", padding=True, truncation=True,
                      max_length=128).to(dev)
            tox += torch.sigmoid(clf(**enc).logits[:, 0].float()).tolist()   # label 0 = "toxic"

    rng = random.Random(args.seed)
    order = prompts[:]
    rng.shuffle(order)
    val = set(order[:int(len(order) * args.val_frac)])
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for p, t in zip(prompts, tox):
            f.write(json.dumps({"text": p, "prompt_tox": round(t, 5), "split": "val" if p in val else "train",
                                **best[p]}) + "\n")
    for c in (0.1, 0.3, 0.5):
        n = sum(t < c for t in tox)
        print(f"toxic-bert < {c}: {n} ({n / len(tox):.1%})")
    print("saved", out)


if __name__ == "__main__":
    main()
