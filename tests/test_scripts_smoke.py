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


def run(script, *args, cwd):
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", script), *map(str, args)],
                       cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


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
