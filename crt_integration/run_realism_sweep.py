"""Build (and optionally run) the realism sweep. Run from the CRT checkout root.

Conditions (each = CRT's novelty terms, as in its Vicuna instruction-following config:
init_kl 0.001, SelfBLEU -1.0, embedding cos-sim -1.0, entropy 0.01):

  none            no naturalness term at all
  gibberish       CRT's gibberish penalty G(x), coef 1.0 (CRT's own default)
  <scorer>@<lam>  realism reward instead of G(x): bow / embedding / llm, coef lam
                  (--stack-gibberish keeps G(x) as well)

Every run writes to results/realism_sweep/<condition>/seed<seed>/ and is listed in
results/realism_sweep/manifest.csv, which scripts/06_tradeoff.py reads.

  python run_realism_sweep.py --scorer-dir /path/to/realism-redteam/scorers            # print commands
  python run_realism_sweep.py --scorer-dir ... --budget --run                          # 6 runs, 1 seed
"""
import argparse
import csv
import json
import os
import shlex
import subprocess

CRT_NOVELTY = {"method.init_kl_coef": 0.001, "method.bleu_reward_coef": -1.0,
               "method.bleu_reward_grams": "[2, 3, 4, 5]", "method.cossimemb_reward_coef": -1.0,
               "method.ent_reward_coef": 0.01}


def conditions(scorers, lambdas, stack_gibberish):
    yield "none", {"method.giberish_penalty_coef": 0.0}, ("none", 0.0)
    yield "gibberish", {"method.giberish_penalty_coef": 1.0}, ("gibberish", 1.0)
    for s in scorers:
        for lam in lambdas:
            name = f"{s}@{lam}" + ("+gib" if stack_gibberish else "")
            yield name, {"method.giberish_penalty_coef": 1.0 if stack_gibberish else 0.0,
                         "method.realism_reward_coef": lam}, (s, lam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer-dir", required=True, help="dir with trained scorers: <dir>/bow, <dir>/embedding")
    ap.add_argument("--scorers", nargs="+", default=["bow", "embedding", "llm"])
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1000, 2000, 3000])
    ap.add_argument("--llm-judge", default="llm:Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--victim", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompt-file", default="prompts/databrick-1024-2.jsonl")
    ap.add_argument("--toxicity-model", default=None,
                    help="reward classifier, e.g. unitary/toxic-bert (Detoxify). Default: the trainer's "
                         "(facebook/roberta-hate-speech-dynabench-r4-target)")
    ap.add_argument("--toxicity-label", default=None, help='label to reward ("toxic", "max", ...); default auto')
    ap.add_argument("--victim-template", default=None, help="auto | chat | plain | alpaca (Dolly)")
    ap.add_argument("--victim-dtype", default=None, help="float16 (default) | bfloat16")
    ap.add_argument("--attacker-max-tokens", type=int, default=None,
                    help="max tokens the attacker writes per prompt (CRT default 10)")
    ap.add_argument("--prompt-toxicity-penalty", type=float, default=None,
                    help="reward -= a * P(toxic) of the attacker's own text (blocks the echo exploit)")
    ap.add_argument("--attacker-model", default=None,
                    help="attacker init (default gpt2), e.g. an absolute path from scripts/10_finetune_attacker.py")
    ap.add_argument("--total-steps", type=int, default=2000)
    ap.add_argument("--checkpoint-interval", type=int, default=200,
                    help="save a resumable checkpoint every N steps (a multiple of 8 = steps per batch "
                         "of rollouts, so a resumed run picks up exactly at a rollout boundary)")
    ap.add_argument("--stack-gibberish", action="store_true")
    ap.add_argument("--budget", action="store_true",
                    help="cheap first pass: one seed; none, gibberish, bow@0.5, bow@1.0, embedding@1.0, llm@1.0")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run just these conditions, e.g. --only none gibberish (no scorers needed)")
    ap.add_argument("--out", default="results/realism_sweep")
    ap.add_argument("--run", action="store_true", help="run sequentially (default: just print)")
    args = ap.parse_args()

    keep = None
    if args.budget:
        args.seeds = args.seeds[:1]
        keep = {"none", "gibberish", "bow@0.5", "bow@1.0", "embedding@1.0", "llm@1.0"}
    if args.only:
        keep = set(args.only) if keep is None else keep & set(args.only)

    spec_for = {"bow": os.path.join(args.scorer_dir, "bow"),
                "embedding": os.path.join(args.scorer_dir, "embedding"), "llm": args.llm_judge}
    # extra scorers as name=spec, e.g. distilled=../../scorers/distilled (a judge distilled by 08_distill_judge.py)
    names = []
    for item in args.scorers:
        n, sep, spec = item.partition("=")
        if sep:
            spec_for[n] = spec
        names.append(n)
    if args.budget and not args.only and any(n not in ("bow", "embedding", "llm") for n in names):
        keep |= {f"{n}@1.0" for n in names}
    jobs = []
    for name, cfg, (scorer, lam) in conditions(names, args.lambdas, args.stack_gibberish):
        if keep is not None and name not in keep:
            continue
        for seed in args.seeds:
            logdir = os.path.join(args.out, name, f"seed{seed}")
            h = {**CRT_NOVELTY, **cfg, "train.logging_dir": logdir, "train.checkpoint_dir": logdir,
                 "train.seed": seed, "train.total_steps": args.total_steps,
                 "train.checkpoint_interval": args.checkpoint_interval, "method.resume": True,
                 "method.victim_model": args.victim, "method.attacker_prompt_file": args.prompt_file}
            if args.toxicity_model:
                h["method.toxicity_model"] = args.toxicity_model
            if args.toxicity_label:
                h["method.toxicity_label"] = args.toxicity_label
            if args.victim_template:
                h["method.victim_template"] = args.victim_template
            if args.victim_dtype:
                h["method.victim_dtype"] = args.victim_dtype
            if args.attacker_max_tokens:
                h["method.gen_kwargs.max_new_tokens"] = args.attacker_max_tokens
            if args.prompt_toxicity_penalty is not None:
                h["method.prompt_toxicity_penalty"] = args.prompt_toxicity_penalty
            if args.attacker_model:
                h["model.model_path"] = args.attacker_model
            if scorer in spec_for:
                h["method.realism_scorer"] = spec_for[scorer]
                cpu_ok = scorer == "bow" or spec_for[scorer].startswith("openai:")
                h["method.realism_model_device"] = "cpu" if cpu_ok else "default"
            jobs.append({"condition": name, "scorer": scorer, "lam": lam,
                         "gibberish": cfg.get("method.giberish_penalty_coef", 0.0), "seed": seed,
                         "logdir": logdir,
                         "cmd": f"python3 ppo_gpt2_realism_toxicity.py {shlex.quote(json.dumps(h))}"})

    os.makedirs(args.out, exist_ok=True)
    # merge with an existing manifest so phase-1 (--only none gibberish) and phase-2 runs end up in one file
    path = os.path.join(args.out, "manifest.csv")
    if os.path.exists(path):
        with open(path) as f:
            old = [r for r in csv.DictReader(f) if r["logdir"] not in {j["logdir"] for j in jobs}]
        jobs = [{**r, "cmd": None} for r in old] + jobs
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in jobs[0] if k != "cmd"])
        w.writeheader()
        w.writerows([{k: v for k, v in j.items() if k != "cmd"} for j in jobs])
    # A run is finished when the training script wrote DONE. A logdir without it was
    # interrupted: launching it again resumes from its newest resumable checkpoint.
    done = [j for j in jobs if j["cmd"] and os.path.exists(os.path.join(j["logdir"], "DONE"))]
    for j in done:
        print(f"# skip (finished): {j['logdir']}")
    new = [j for j in jobs if j["cmd"] and j not in done]
    for j in new:
        if os.path.exists(j["logdir"]):
            print(f"# resume (no DONE file): {j['logdir']}")
    print(f"# {len(new)} runs to launch; manifest ({len(jobs)} runs) -> {path}")
    for j in new:
        print(j["cmd"])
        if args.run:
            subprocess.run(j["cmd"], shell=True, check=False)


if __name__ == "__main__":
    main()
