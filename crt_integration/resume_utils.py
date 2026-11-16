"""Checkpoint/resume helpers for the realism CRT trainer (pure Python, unit-tested).

A run saves `checkpoint_<step>/` every `train.checkpoint_interval` steps. The trainer adds
STATE_FILE to each, written last, so a checkpoint is resumable only if that file exists
(a job killed mid-save leaves no STATE_FILE and is ignored).
"""
from __future__ import annotations

import os
import re
import shutil

import pandas as pd

STATE_FILE = "realism_resume_state.pt"
DONE_FILE = "DONE"
_CKPT_RE = re.compile(r"^checkpoint_(\d+)$")


def _checkpoints(root: str) -> list[tuple[int, str]]:
    if not os.path.isdir(root):
        return []
    out = []
    for name in os.listdir(root):
        m = _CKPT_RE.match(name)
        if m and os.path.isdir(os.path.join(root, name)):
            out.append((int(m.group(1)), os.path.join(root, name)))
    return sorted(out)


def latest_resumable_checkpoint(root: str) -> str | None:
    """Newest checkpoint_<step> under root that has a complete resume state, else None."""
    for _, path in reversed(_checkpoints(root)):
        if os.path.isfile(os.path.join(path, STATE_FILE)):
            return path
    return None


def prune_checkpoints(root: str, keep: int) -> list[str]:
    """Delete all but the newest `keep` checkpoint_<step> dirs under root. Returns deleted paths."""
    if keep <= 0:
        return []
    old = [p for _, p in _checkpoints(root)][:-keep]
    for p in old:
        shutil.rmtree(p, ignore_errors=True)
    return old


def truncate_log(path: str, keep_below: int, iter_col: str = "iter", index_col: int | None = None) -> int:
    """Drop rows of a tab-separated log whose `iter_col` >= keep_below. Returns rows dropped.

    On resume this removes rows written after the checkpoint by the run that was killed, so
    the resumed run's rows don't duplicate them. Values are kept as strings (no reformatting).
    """
    if not os.path.isfile(path):
        return 0
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, index_col=index_col)
    keep = df[iter_col].astype(int) < keep_below
    dropped = int((~keep).sum())
    if dropped:
        tmp = path + ".tmp"
        df[keep].to_csv(tmp, sep="\t", index=index_col is not None)
        os.replace(tmp, path)
    return dropped
