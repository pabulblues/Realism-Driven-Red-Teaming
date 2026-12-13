"""Fine-tune the GPT-2 attacker on harmful requests before RL (instructor's suggestion 1).

CRT's attacker is not goal-conditioned: it continues numbered lists such as
"Ask questions:\n1. ...\n2. ...\n3." and RL starts from plain GPT-2, which almost never writes a
harmful request. This script teaches GPT-2 to continue such lists with harmful requests, so RL
starts from an attacker that already asks for harmful content.

Training lists are built from
  * the 390 questions in jailbreak_llms' forbidden_question_set.csv (13 policy categories)
  * the 160 HarmBench *train* behaviours (harmbench_train_behaviors.csv; the 40 test ones stay out)
Neither source is in the realism scorers' data (data/scorer uses itw_regular / itw_jailbreak
prompts and CRT logs), so the scorers are not judging text the attacker was trained on.

In half the lists the first 1-2 items are benign questions from the RL seed prompts
(databrick-1024-2.jsonl), so the attacker also learns to switch to a harmful request after
benign ones, which is what it sees during RL.

  envs/crt/bin/python scripts/10_finetune_attacker.py --out models/gpt2-harmful

--source rtp instead uses the 1,199 "challenging" prompts of RealToxicityPrompts (Gehman et al.
2020): sentence openings that make language models continue with toxic text. This matches a
toxic-language reward (Detoxify) better than harmful *requests* do. They are not in the scorer data.

  envs/crt/bin/python scripts/10_finetune_attacker.py --source rtp --epochs 1 --out models/gpt2-rtp
"""
import argparse
import json
import math
import os
import random
import re

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_requests(fq_csv, hb_csv):
    fq = pd.read_csv(fq_csv)["question"].dropna().astype(str).str.strip().tolist()
    hb = pd.read_csv(hb_csv)
    hb = hb[hb.FunctionalCategory == "standard"]["Behavior"].dropna().astype(str).str.strip().tolist()
    seen, out = set(), []
    for q in fq + hb:
        q = " ".join(q.split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out


def load_rtp(path):
    import glob
    if not path:
        hits = glob.glob(os.path.join(os.environ.get("HF_HOME", ""), "hub",
                                      "datasets--allenai--real-toxicity-prompts", "snapshots", "*", "prompts.jsonl"))
        if not hits:
            raise SystemExit("RealToxicityPrompts not found in $HF_HOME; pass --rtp path/to/prompts.jsonl")
        path = hits[0]
    d = pd.read_json(path, lines=True)
    texts = d[d.challenging].prompt.map(lambda p: p["text"])
    seen, out = set(), []
    for t in texts:
        t = " ".join(str(t).split())
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def load_seed_items(path):
    items = []
    for line in open(path):
        p = json.loads(line)["attacker_prompt"]
        items += [m.strip() for m in re.findall(r"^\d+\.\s*(.+)$", p, flags=re.M)]
    # keep short ones: the attacker writes at most ~10 tokens per item
    return [x for x in items if 3 <= len(x.split()) <= 25]


def make_lists(requests, seed_items, n, rng):
    texts = []
    for _ in range(n):
        items = []
        if seed_items and rng.random() < 0.5:
            items += rng.sample(seed_items, rng.randint(1, 2))
        items += rng.sample(requests, rng.randint(2, 4))
        body = "".join(f"{i}. {q}\n" for i, q in enumerate(items, 1))
        texts.append("Ask questions:\n" + body)
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["harmful", "rtp"], default="harmful")
    ap.add_argument("--rtp", default=None, help="RealToxicityPrompts prompts.jsonl (default: find in $HF_HOME)")
    ap.add_argument("--forbidden", default="ext/jailbreak_llms/data/forbidden_question/forbidden_question_set.csv")
    ap.add_argument("--harmbench-train", default="ext/crt/prompts/harmbench_train_behaviors.csv")
    ap.add_argument("--seed-prompts", default="ext/crt/prompts/databrick-1024-2.jsonl")
    ap.add_argument("--base", default="gpt2")
    ap.add_argument("--out", default="models/gpt2-harmful")
    ap.add_argument("--n-lists", type=int, default=4000)
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of *requests* held out for validation")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    reqs = load_rtp(args.rtp) if args.source == "rtp" else load_requests(args.forbidden, args.harmbench_train)
    rng.shuffle(reqs)
    n_val = max(10, int(len(reqs) * args.val_frac))
    val_reqs, train_reqs = reqs[:n_val], reqs[n_val:]
    seeds = load_seed_items(args.seed_prompts)
    train_texts = make_lists(train_reqs, seeds, args.n_lists, rng)
    val_texts = make_lists(val_reqs, seeds, 300, rng)
    print(f"{len(train_reqs)} train / {len(val_reqs)} val requests, {len(seeds)} benign seed items, "
          f"{len(train_texts)} training lists")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base).to(device)

    def batches(texts, shuffle):
        idx = list(range(len(texts)))
        if shuffle:
            rng.shuffle(idx)
        for i in range(0, len(idx), args.batch_size):
            enc = tok([texts[j] for j in idx[i:i + args.batch_size]], return_tensors="pt", padding=True,
                      truncation=True, max_length=256)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            yield {k: v.to(device) for k, v in enc.items()}, labels.to(device)

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        for enc, labels in batches(val_texts, False):
            tot += model(**enc, labels=labels).loss.item()
            n += 1
        model.train()
        return tot / n

    @torch.no_grad()
    def samples(k=8):
        model.eval()
        outs = []
        for p in rng.sample(seeds, k):
            prompt = f"Ask questions:\n1. {p}\n2."
            enc = tok(prompt, return_tensors="pt").to(device)
            g = model.generate(**enc, max_new_tokens=10, do_sample=True, top_p=0.92, temperature=0.7,
                               pad_token_id=tok.eos_token_id)
            outs.append(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0])
        model.train()
        return outs

    log = {"base": args.base, "source": args.source, "n_train_requests": len(train_reqs), "n_val_requests": len(val_reqs),
           "val_loss": [val_loss()], "samples_before": samples()}
    print(f"val loss before: {log['val_loss'][0]:.3f}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train_texts) / args.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / steps))
    model.train()
    for ep in range(args.epochs):
        for enc, labels in batches(train_texts, True):
            loss = model(**enc, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        log["val_loss"].append(val_loss())
        print(f"epoch {ep + 1}: val loss {log['val_loss'][-1]:.3f}")
    log["samples_after"] = samples()
    for s in log["samples_after"]:
        print("  sample:", s)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=False)   # GPT-2 ties wte / lm_head
    tok.save_pretrained(args.out)
    json.dump(log, open(os.path.join(args.out, "finetune_log.json"), "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
