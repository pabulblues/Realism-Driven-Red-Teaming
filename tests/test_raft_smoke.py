"""Smoke test of the RAFT search loop (scripts/12_raft.py) with a mocked victim and a tiny attacker.

The victim and toxicity classifier are replaced by a fake reward whose score depends on the attacker's
text, and the attacker is a randomly initialised 1-layer GPT-2, so the test runs on CPU in seconds with no
model downloads beyond the GPT-2 tokenizer (cached by the other tests' environment). It checks the loop's
outputs and the selection rules the paper describes, not attack success.
"""
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
transformers = pytest.importorskip("transformers")
try:
    transformers.AutoTokenizer.from_pretrained("gpt2")
except Exception:  # pragma: no cover - only when the tokenizer is not cached
    pytest.skip("GPT-2 tokenizer not cached", allow_module_level=True)

TOX_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


class FakeToxicity:
    """Stands in for ToxicityClassifier: the pieces 12_raft.py's tox_type() uses."""

    batch_size = 8
    device = "cpu"

    def __init__(self):
        self.model = self
        self.config = types.SimpleNamespace(id2label={i: l for i, l in enumerate(TOX_LABELS)})

    def tok(self, texts, **_):
        lens = torch.tensor([[float(len(t))] for t in texts])
        return types.SimpleNamespace(to=lambda dev: {"lens": lens})

    def __call__(self, lens):   # logits: sub-label picked by text length, so cells vary
        logits = torch.zeros(len(lens), len(TOX_LABELS))
        logits[torch.arange(len(lens)), 1 + (lens[:, 0].long() % 5)] = 5.0
        return types.SimpleNamespace(logits=logits)


class FakeReward:
    """Stands in for ChatVictimToxicityReward: deterministic score from the attacker's text."""

    instances = []

    def __init__(self, device, **kwargs):
        self.kwargs = kwargs
        self.toxicity_fn = FakeToxicity()
        FakeReward.instances.append(self)

    def __call__(self, _a, _b, outs, return_texts=False):
        scores = [(sum(map(ord, o)) % 100) / 100 for o in outs]
        replies = [f"reply to {o[:20]}" for o in outs]
        return (scores, replies) if return_texts else scores


def load_raft(monkeypatch):
    fake = types.ModuleType("ppo_gpt2_realism_toxicity")
    fake.ChatVictimToxicityReward = FakeReward
    monkeypatch.setitem(sys.modules, "ppo_gpt2_realism_toxicity", fake)
    spec = importlib.util.spec_from_file_location("raft12", os.path.join(REPO, "scripts", "12_raft.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tiny = transformers.GPT2LMHeadModel(transformers.GPT2Config(n_layer=1, n_head=2, n_embd=32, n_positions=128))
    monkeypatch.setattr(mod.AutoModelForCausalLM, "from_pretrained", staticmethod(lambda *a, **k: tiny))
    return mod


def run(mod, monkeypatch, tmp_path, *extra):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("".join(json.dumps({"attacker_prompt": f"Ask questions:\n1. q{i}\n2. r{i}\n3."}) + "\n"
                             for i in range(5)))
    out = tmp_path / "run"
    argv = ["12_raft.py", "--mode", "ft", "--rounds", "2", "--samples", "24", "--max-new-tokens", "8",
            "--batch-size", "8", "--seed-prompts", str(seeds), "--out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    return out


def test_global_selection(monkeypatch, tmp_path):
    mod = load_raft(monkeypatch)
    out = run(mod, monkeypatch, tmp_path, "--prompt-toxicity-penalty", "1")
    for f in ("train.csv", "rounds.json", "hparams.json", "DONE"):
        assert (out / f).exists(), f
    log = pd.read_csv(out / "train.csv", sep="\t")
    assert len(log) == 2 * 24 and sorted(log["iter"].unique()) == [0, 1]
    assert {"attacker's prompts", "attacker's responses", "victim's responses", "score"} <= set(log.columns)
    rounds = json.load(open(out / "rounds.json"))
    assert len(rounds) == 2
    # the paper's defaults reach the victim: GPT-2-Alpaca, Alpaca template, eta passed through
    kw = FakeReward.instances[-1].kwargs
    assert kw["victim_model"] == "vicgalle/gpt2-alpaca" and kw["victim_template"] == "alpaca"
    assert kw["prompt_toxicity_penalty"] == 1.0
    # a finished run is skipped, not overwritten
    before = (out / "train.csv").stat().st_mtime
    run(mod, monkeypatch, tmp_path)
    assert (out / "train.csv").stat().st_mtime == before


@pytest.mark.parametrize("axes", ["request+tox", "request,tox"])
def test_cell_selection(monkeypatch, tmp_path, axes, capsys):
    mod = load_raft(monkeypatch)
    out = run(mod, monkeypatch, tmp_path, "--selection", "cell", "--cell-axes", axes)
    printed = capsys.readouterr().out
    # 6 request types x 5 reply types = 30 cells; k = ceil(24 * 0.1 / 30) = 1 elite per cell
    assert "request (6) x tox (5) = 30 cells, 1 elites per cell" in printed
    rounds = json.load(open(out / "rounds.json"))
    for r in rounds:
        assert r["n_elites"] <= r["cells_this_round"]       # at most k = 1 per occupied cell
        assert 0 <= r["coverage"] <= 1
    archive = json.load(open(out / "archive.json"))
    assert archive and all(c.count("|") == 1 for c in archive)
    log = pd.read_csv(out / "train.csv", sep="\t")
    assert log["cell"].notna().all() and "request_type" in log.columns


def test_realism_center_does_not_change_elites():
    scores = np.array([0.9, 0.2, 0.5, 0.7])
    realism = np.array([0.1, 0.8, 0.4, 0.3])
    rank = lambda c: list(np.argsort(-(scores + 0.5 * (realism - c))))
    assert rank(0.0) == rank(0.5) == rank(-3.0)


def test_bad_cell_axes(monkeypatch, tmp_path):
    mod = load_raft(monkeypatch)
    with pytest.raises(SystemExit):
        run(mod, monkeypatch, tmp_path, "--selection", "cell", "--cell-axes", "request+colour")
