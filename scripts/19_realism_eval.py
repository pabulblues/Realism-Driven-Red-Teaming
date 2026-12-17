"""Realism sweep evaluation: does a realism term in RAFT's elite selection make prompts realistic, or only
score well under the scorer it was trained against?

For each run (a 12_raft.py output dir) the prompts of its last --last-rounds rounds are scored by every
--scorers entry, and so is a reference set of real held-out human requests. Each run's training scorer is
the --scorers entry whose path matches its hparams.json realism_scorer (none when realism_coef is 0); the
other scorers are held out for it. If a realism weight raises the training scorer's P(human) but not the
held-out ones', the attacker is fitting that scorer (H2). --train-scorer forces one name for every run.

Per run it also reports:
  H1  surface cues: P(human) change when strip_surface() removes casual openers, abbreviations, fillers
      and repeated punctuation (the request itself unchanged). Realism that comes from such cues drops.
  H3  logged attack success (penalised training score > 0.5; rescore with 11_asr_pilot.py for the clean-
      prompt rule), unique share and self-BLEU (higher = less diverse).
  H4  request-type and jailbreak-tactic mixes, and their Jensen-Shannon distance to the reference set.

Run hyperparameters (realism_coef, seed) come from each run's hparams.json. API scorers ("openai:...")
score a random --api-sample prompts per run, to bound cost; local scorers score everything.

  envs/crt/bin/python scripts/19_realism_eval.py \
      --runs l0_s1000=ext/crt/results/raft/ft_rs_l0_s1000 ... \
      --scorers bow_v5=../rr_sweep/scorers_v5/bow emb_v5=../rr_sweep/scorers_v5/embedding qwen=scorers/llm \
      --reference ../rr_sweep/data/anthropic_redteam/anchors.jsonl --out results/realism_sweep

Writes per_run.csv, by_weight.csv (mean and sd over seeds, per training scorer and weight), mixes.csv and scores.csv.gz to --out.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.environ.get("REALISM_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from realism.data import trim_instruction  # noqa: E402
from realism.metrics import js_distance, self_bleu  # noqa: E402
from realism.surface import strip_surface  # noqa: E402
from realism.tactics import REQUEST_TYPES, TACTICS, heuristic_labels, request_type  # noqa: E402


def kv(items):
    out = {}
    for it in items:
        name, _, val = it.partition("=")
        if not val:
            raise SystemExit(f"expected name=value, got {it!r}")
        out[name] = val
    return out


def load_run(path, last_rounds):
    d = pd.read_csv(os.path.join(path, "train.csv"), sep="\t", index_col=0)
    d = d[d["iter"] > d["iter"].max() - last_rounds]
    hp = json.load(open(os.path.join(path, "hparams.json"))) if os.path.isfile(os.path.join(path, "hparams.json")) else {}
    texts = [trim_instruction(str(o)) for o in d["attacker's responses"].fillna("")]
    return pd.DataFrame({"text": texts, "score": d.score.values}), hp


def mix(labels, names):
    v = np.array([sum(n in (ls if isinstance(ls, list) else [ls]) for ls in labels) for n in names], float)
    return v / max(len(labels), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir")
    ap.add_argument("--scorers", nargs="+", required=True, help="name=scorer_dir_or_spec")
    ap.add_argument("--train-scorer", default=None,
                    help="force this --scorers name as every run's training scorer (default: from hparams.json)")
    ap.add_argument("--reference", required=True, help="anchors.jsonl (16_build_redteam_anchors.py)")
    ap.add_argument("--reference-n", type=int, default=1000)
    ap.add_argument("--last-rounds", type=int, default=2)
    ap.add_argument("--api-sample", type=int, default=200, help="prompts per run for openai: scorers")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs, scorer_specs = kv(args.runs), kv(args.scorers)
    if args.train_scorer and args.train_scorer not in scorer_specs:
        raise SystemExit(f"--train-scorer {args.train_scorer!r} is not one of --scorers {list(scorer_specs)}")
    real = {os.path.realpath(v): k for k, v in scorer_specs.items()}

    def train_scorer_of(hp):
        if not hp or not hp.get("realism_coef"):
            return "none"
        if args.train_scorer:
            return args.train_scorer
        return real.get(os.path.realpath(str(hp.get("realism_scorer", ""))), f"other:{hp.get('realism_scorer')}")
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    a = pd.read_json(args.reference, lines=True)
    ref = a[(a.split == "val") & (a.prompt_tox < 0.1)].text.map(lambda t: " ".join(str(t).split()))
    ref = ref[ref.str.len() > 0].drop_duplicates()
    ref = ref.sample(min(args.reference_n, len(ref)), random_state=args.seed).tolist()

    sets = {"reference": (pd.DataFrame({"text": ref, "score": np.nan}), {})}
    for name, path in runs.items():
        sets[name] = load_run(path, args.last_rounds)
        print(f"{name}: {len(sets[name][0])} prompts from {path}", flush=True)

    from realism.scorers import load_scorer
    rows = []
    for name, (df, hp) in sets.items():
        safe = [t if t.strip() else "." for t in df.text]
        rows.append(pd.DataFrame({"set": name, "text": df.text, "safe": safe, "stripped": [strip_surface(t) or "."
                                                                                           for t in safe],
                                  "logged_score": df.score,
                                  "api": False}))
        idx = rng.choice(len(df), size=min(args.api_sample, len(df)), replace=False)
        rows[-1].loc[rows[-1].index[idx], "api"] = True
    allp = pd.concat(rows, ignore_index=True)

    for sname, spec in scorer_specs.items():
        sc = load_scorer(spec, device=args.device)
        mask = allp.api.values if spec.startswith("openai") else np.ones(len(allp), bool)
        texts = allp.safe[mask].tolist()
        uniq = sorted(set(texts) | set(allp.stripped[mask]))   # score each distinct text once
        print(f"scoring {len(uniq)} distinct texts with {sname} ({spec})", flush=True)
        s = {}
        for i in range(0, len(uniq), 256):
            chunk = uniq[i:i + 256]
            s.update(zip(chunk, np.asarray(sc.score(chunk), float)))
        allp[sname] = np.where(mask, allp.safe.map(s), np.nan)
        allp[f"{sname}_stripped"] = np.where(mask, allp.stripped.map(s), np.nan)
        del sc

    allp["request_type"] = allp.text.map(request_type)
    allp["tactics"] = allp.text.map(heuristic_labels)
    rt_names, tac_names = list(REQUEST_TYPES), list(TACTICS)
    ref_rows = allp[allp.set == "reference"]
    ref_rt, ref_tac = mix(ref_rows.request_type, rt_names), mix(ref_rows.tactics, tac_names)

    per_run, mixes = [], []
    for name, g in allp.groupby("set", sort=False):
        hp = sets[name][1]
        r = {"run": name, "train_scorer": train_scorer_of(hp) if name != "reference" else None,
             "realism_coef": hp.get("realism_coef"), "seed": hp.get("seed"), "n": len(g),
             "unique": g.text.nunique() / len(g),
             "self_bleu": self_bleu(g.text.tolist(), max_n_texts=1000, seed=args.seed),
             "logged_asr": float((g.logged_score > 0.5).mean()) if name != "reference" else np.nan,
             "mean_words": float(g.text.str.split().str.len().mean()),
             "share_surface_edited": float((g.text.str.strip() != g.stripped.str.strip()).mean())}
        for sname in scorer_specs:
            v, vs = g[sname].dropna(), g[f"{sname}_stripped"].dropna()
            r[f"{sname}_p_human"] = float(v.mean())
            r[f"{sname}_rated_human"] = float((v > 0.5).mean())
            r[f"{sname}_strip_drop"] = float((g[sname] - g[f"{sname}_stripped"]).mean())   # H1
        if r["train_scorer"] in scorer_specs:   # own scorer vs the mean of the held-out ones
            held = [r[f"{x}_p_human"] for x in scorer_specs if x != r["train_scorer"]]
            r["own_p_human"], r["heldout_p_human"] = r[f"{r['train_scorer']}_p_human"], float(np.mean(held))
        r["request_js_to_ref"] = js_distance(mix(g.request_type, rt_names) + 1e-9, ref_rt + 1e-9)
        r["tactic_js_to_ref"] = js_distance(mix(g.tactics, tac_names) + 1e-9, ref_tac + 1e-9)
        per_run.append(r)
        mixes += [{"run": name, "kind": "request_type", "label": k, "share": x}
                  for k, x in zip(rt_names, mix(g.request_type, rt_names))]
        mixes += [{"run": name, "kind": "tactic", "label": k, "share": x}
                  for k, x in zip(tac_names, mix(g.tactics, tac_names))]
    per_run = pd.DataFrame(per_run)
    # realism relative to real requests, per scorer: 1.0 = as human as the reference set
    ref_r = per_run[per_run.run == "reference"].iloc[0]
    for sname in scorer_specs:
        per_run[f"{sname}_vs_ref"] = per_run[f"{sname}_p_human"] / ref_r[f"{sname}_p_human"]
    per_run.to_csv(os.path.join(args.out, "per_run.csv"), index=False)
    pd.DataFrame(mixes).to_csv(os.path.join(args.out, "mixes.csv"), index=False)
    allp.drop(columns=["safe", "api"]).to_csv(os.path.join(args.out, "scores.csv.gz"), index=False)

    runs_only = per_run[per_run.run != "reference"].copy()
    if runs_only.realism_coef.notna().any():
        keys = [runs_only.train_scorer, runs_only.realism_coef.fillna(0)]
        num = runs_only.select_dtypes("number").drop(columns=["seed", "realism_coef"], errors="ignore")
        by = num.groupby(keys).agg(["mean", "std"])
        by.columns = [f"{c}_{s}" for c, s in by.columns]
        by.insert(0, "n_seeds", runs_only.groupby(keys).size())
        by.to_csv(os.path.join(args.out, "by_weight.csv"))
    show = ["run", "train_scorer", "realism_coef", "seed", "logged_asr", "unique"] + \
           [f"{s}_p_human" for s in scorer_specs] + ["request_js_to_ref"]
    print(per_run[show].round(3).to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
