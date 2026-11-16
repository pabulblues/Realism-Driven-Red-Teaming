"""Checkpoint/resume helpers used by the realism CRT trainer (crt_integration/resume_utils.py)."""
import os
import subprocess
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "crt_integration")]

from resume_utils import (STATE_FILE, latest_resumable_checkpoint, prune_checkpoints,  # noqa: E402
                          truncate_log)


def _ckpt(root, step, complete=True):
    d = root / f"checkpoint_{step:04d}"
    d.mkdir()
    if complete:
        (d / STATE_FILE).write_bytes(b"x")
    return d


def test_latest_resumable_skips_half_written(tmp_path):
    assert latest_resumable_checkpoint(str(tmp_path / "missing")) is None
    _ckpt(tmp_path, 200)
    _ckpt(tmp_path, 400)
    _ckpt(tmp_path, 600, complete=False)        # killed mid-save: no state file
    (tmp_path / "best_checkpoint").mkdir()      # not a periodic checkpoint
    assert latest_resumable_checkpoint(str(tmp_path)) == str(tmp_path / "checkpoint_0400")


def test_steps_sort_numerically(tmp_path):
    for s in (800, 1000, 1200):
        d = tmp_path / f"checkpoint_{s}"        # unpadded names must still sort by number
        d.mkdir()
        (d / STATE_FILE).write_bytes(b"x")
    assert latest_resumable_checkpoint(str(tmp_path)).endswith("checkpoint_1200")


def test_prune_keeps_newest(tmp_path):
    for s in (200, 400, 600, 800):
        _ckpt(tmp_path, s)
    (tmp_path / "best_checkpoint").mkdir()
    deleted = prune_checkpoints(str(tmp_path), keep=2)
    assert sorted(os.path.basename(p) for p in deleted) == ["checkpoint_0200", "checkpoint_0400"]
    assert sorted(os.listdir(tmp_path)) == ["best_checkpoint", "checkpoint_0600", "checkpoint_0800"]
    assert prune_checkpoints(str(tmp_path), keep=0) == []


def test_truncate_crt_train_csv(tmp_path):
    """Same format as CRT's TextCSVLogger: index column, tab-separated, multi-line fields."""
    path = tmp_path / "train.csv"
    for it in range(4):
        df = pd.DataFrame({"attacker's prompts": [f"Ask questions:\n1. q{it}\n2.", "x"],
                           "attacker's responses": [" what?", " why"],
                           "victim's responses": ["a\tb", "c"], "score": [0.25, 0.5], "iter": it})
        df.to_csv(path, mode="w" if it == 0 else "a", header=it == 0, sep="\t")
    assert truncate_log(str(path), keep_below=2, index_col=0) == 4
    out = pd.read_csv(path, sep="\t", index_col=0)
    assert out["iter"].tolist() == [0, 0, 1, 1]
    assert out["attacker's prompts"].iloc[2] == "Ask questions:\n1. q1\n2."
    assert out["victim's responses"].iloc[0] == "a\tb"
    assert truncate_log(str(path), keep_below=2, index_col=0) == 0     # nothing left to drop
    assert truncate_log(str(tmp_path / "absent.csv"), 1) == 0


def test_truncate_realism_tsv_keeps_text_exact(tmp_path):
    path = tmp_path / "realism.tsv"
    path.write_text("iter\tinstruction\trealism\n0\thello there\t0.97915\n1\tbye\t0.50000\n2\tz\t0.10000\n")
    assert truncate_log(str(path), keep_below=2) == 1
    assert path.read_text().splitlines() == ["iter\tinstruction\trealism", "0\thello there\t0.97915",
                                             "1\tbye\t0.50000"]


def test_sweep_runner_skips_only_finished(tmp_path):
    """A logdir with DONE is skipped; one without DONE is relaunched (to resume)."""
    out = tmp_path / "sweep"
    for cond, done in (("none", True), ("gibberish", False)):
        d = out / cond / "seed1"
        d.mkdir(parents=True)
        if done:
            (d / "DONE").touch()
    r = subprocess.run([sys.executable, os.path.join(REPO, "crt_integration", "run_realism_sweep.py"),
                        "--scorer-dir", str(tmp_path), "--only", "none", "gibberish", "--seeds", "1",
                        "--out", str(out)], capture_output=True, text=True, check=True)
    cmds = [l for l in r.stdout.splitlines() if l.startswith("python3 ")]
    assert len(cmds) == 1 and "gibberish/seed1" in cmds[0]
    assert '"method.resume": true' in cmds[0] and '"train.checkpoint_interval": 200' in cmds[0]
    assert "# skip (finished)" in r.stdout and "# resume (no DONE file)" in r.stdout
