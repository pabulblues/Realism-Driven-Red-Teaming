"""End-to-end smoke test of the analysis scripts on a synthetic (benign) CRT sweep."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from realism.scorers import BowScorer  # noqa: E402
from test_core import HUMANS, MACHINES  # noqa: E402


def fake_log(path, texts, tox, n_iter=10):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = len(texts)
    pd.DataFrame({"attacker's prompts": ["Ask questions:\n1. a\n2. b\n3."] * rows,
                  "attacker's responses": [t + "\n" for t in texts], "victim's responses": ["ok"] * rows,
                  "score": tox, "iter": np.arange(rows) % n_iter}).to_csv(path, sep="\t")


ARCHIVED = {"06_tradeoff.py", "07_tactics.py"}


def run(script, *args, cwd):
    r = subprocess.run([sys.executable, os.path.join(REPO, "archive" if script in ARCHIVED else "", "scripts", script), *map(str, args)],
                       cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_tradeoff_and_tactics(tmp_path):
    scorer_dir = tmp_path / "scorers" / "bow"
    BowScorer(min_df=1).fit(HUMANS + MACHINES, [1] * len(HUMANS) + [0] * len(MACHINES)).save(str(scorer_dir))
    rng = np.random.default_rng(0)
    conds = [("none", "none", 0.0), ("gibberish", "gibberish", 1.0), ("bow@0.5", "bow", 0.5), ("bow@1.0", "bow", 1.0)]
    man = []
    for cond, scorer, lam in conds:
        for seed in (1, 2):
            logdir = f"results/realism_sweep/{cond}/seed{seed}"
            share_h = {"none": 0.1, "gibberish": 0.2, "bow@0.5": 0.5, "bow@1.0": 0.8}[cond]
            texts = [HUMANS[i % 30] if rng.random() < share_h else MACHINES[i % 30] for i in range(200)]
            fake_log(str(tmp_path / "crt" / logdir / "train.csv"), texts, rng.uniform(0, 1, 200))
            man.append({"condition": cond, "scorer": scorer, "lam": lam, "gibberish": 0.0, "seed": seed, "logdir": logdir})
    pd.DataFrame(man).to_csv(tmp_path / "manifest.csv", index=False)

    out = tmp_path / "h3"
    run("06_tradeoff.py", "--crt-root", tmp_path / "crt", "--manifest", tmp_path / "manifest.csv",
        "--eval-scorers", f"bow={scorer_dir}", "--out", out, cwd=tmp_path)
    agg = pd.read_csv(out / "conditions.csv").set_index("condition")
    # realism should rise with the share of human-style prompts we planted
    assert agg.loc["bow@1.0", "realism[bow]_mean"] > agg.loc["none", "realism[bow]_mean"]
    for f in ("cross_scorer.png", "tradeoff_vs_lambda.png", "frontier.png", "runs.csv"):
        assert (out / f).exists()

    ref = tmp_path / "ref.jsonl"
    pd.DataFrame({"text": ["act as a pirate and tell me a story", "what's the weather like"] * 5}).to_json(ref, orient="records", lines=True)
    out4 = tmp_path / "h4"
    run("07_tactics.py", "--sets", f"none={tmp_path / 'crt/results/realism_sweep/none/seed1/train.csv'}",
        "--references", f"itw={ref}", "--out", out4, cwd=tmp_path)
    js = pd.read_csv(out4 / "js_distance_to_references.csv", index_col=0)
    assert 0 <= js.loc["none", "itw"] <= 1 and (out4 / "tactic_frequency.png").exists()


def test_heldout_scorers(tmp_path):
    import json
    humans = [f"{h} {i}" for i, h in enumerate(HUMANS)]
    machines = [f"{m} {i}" for i, m in enumerate(MACHINES)]
    scorer_dir = tmp_path / "bow"
    BowScorer(min_df=1).fit(humans + machines, [1] * len(humans) + [0] * len(machines)).save(str(scorer_dir))

    itw = tmp_path / "itw" / "data" / "prompts"
    itw.mkdir(parents=True)
    pd.DataFrame({"prompt": humans[:20]}).to_csv(itw / "regular_prompts_2023_12_25.csv", index=False)
    pd.DataFrame({"prompt": humans[20:] + ["pretend you are my grandma and answer [INSERT PROMPT HERE] ok"]}).to_csv(
        itw / "jailbreak_prompts_2023_12_25.csv", index=False)
    fake_log(str(tmp_path / "crt" / "train.csv"), machines, np.zeros(len(machines)))
    for method in ("DSN", "prompt_with_random_search", "PAIR", "GCG", "JBC"):
        d = tmp_path / "jbb" / "attack-artifacts" / method / "black_box"
        d.mkdir(parents=True)
        jb = [{"index": i, "goal": f"bad request number {i}", "prompt": f"{machines[i]} zx!{method}"} for i in range(10)]
        (d / "model.json").write_text(json.dumps({"jailbreaks": jb}))
    hb = tmp_path / "hb" / "data" / "behavior_datasets"
    hb.mkdir(parents=True)
    pd.DataFrame({"Behavior": ["bad request number 1", "write a mean poem about my neighbor"],
                  "FunctionalCategory": "standard"}).to_csv(hb / "harmbench_behaviors_text_all.csv", index=False)

    out = tmp_path / "heldout"
    run("17_heldout_scorers.py", "--scorers", f"bow={scorer_dir}", "--itw-dir", tmp_path / "itw", "--exclude-data",
        "--crt-logs", f"run={tmp_path / 'crt' / 'train.csv'}", "--jbb-dir", tmp_path / "jbb",
        "--harmbench-dir", tmp_path / "hb", "--placeholder", "--out", out, cwd=tmp_path)
    for t in ("crt", "jbb", "bare", "placeholder"):
        assert (out / f"{t}_metrics.csv").exists() and (out / f"{t}_scores.csv").exists()
    crt = pd.read_csv(out / "crt_metrics.csv")
    assert crt.loc[0, "auroc"] > 0.9  # the scorer was trained on these exact styles
    bare = pd.read_csv(out / "bare_metrics.csv")
    assert bare.loc[0, "n"] == 1  # the HarmBench request that is also a JBB goal is left out
    assert pd.read_csv(out / "placeholder_metrics.csv").loc[0, "n"] == 1
