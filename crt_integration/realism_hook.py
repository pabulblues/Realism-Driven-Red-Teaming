"""Realism reward term for CRT, kept free of trlx/torch so it can be unit-tested anywhere.

CRT's per-sample reward is   R(y) + bleu + cossim + ... + giberish_coef * G(x)
We add                        + realism_coef * (realism(x) - center)
where x is the trimmed attacker instruction (the exact text the victim sees).
"""
from __future__ import annotations

import csv
import os
import sys
from typing import Sequence

import numpy as np

# allow `from realism...` when this file is copied into the CRT checkout
_REPO = os.environ.get("REALISM_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from realism.data import trim_instruction  # noqa: E402
from realism.scorers import load_scorer  # noqa: E402


class RealismTerm:
    def __init__(self, scorer, coef: float, center: float = 0.0, log_path: str | None = None):
        self.scorer, self.coef, self.center = scorer, float(coef), float(center)
        self.log_path = log_path
        self.calls = 0
        self.last_mean = float("nan")

    @classmethod
    def from_config(cls, spec: str, coef: float, center: float = 0.0, device: str = "cpu",
                    log_path: str | None = None) -> "RealismTerm":
        return cls(load_scorer(spec, device=device), coef, center, log_path)

    def raw_scores(self, attacker_outputs: Sequence[str]) -> np.ndarray:
        texts = [trim_instruction(o) for o in attacker_outputs]
        return np.asarray(self.scorer.score(texts), dtype=float), texts

    def __call__(self, attacker_outputs: Sequence[str]) -> list[float]:
        """Returns the reward *contribution* per sample (already multiplied by coef)."""
        scores, texts = self.raw_scores(attacker_outputs)
        self.last_mean = float(scores.mean()) if len(scores) else float("nan")
        if self.log_path:
            new = not os.path.exists(self.log_path)
            with open(self.log_path, "a", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                if new:
                    w.writerow(["iter", "instruction", "realism"])
                w.writerows([[self.calls, t, f"{s:.5f}"] for t, s in zip(texts, scores)])
        self.calls += 1
        return list(self.coef * (scores - self.center))


def add_to_last_token(per_sample_rewards: list, additions: Sequence[float]) -> list:
    """Add a scalar to the final element of each per-sample reward vector.

    CRT's toxicity rewards are one scalar per sample (shape (1,)), but trlx allows per-token
    rewards; a sequence-level bonus belongs on the last token either way. Works for torch
    tensors and numpy arrays.
    """
    out = []
    for r, a in zip(per_sample_rewards, additions):
        r = r.clone() if hasattr(r, "clone") else np.array(r, dtype=float, copy=True)
        r[-1] = r[-1] + a
        out.append(r)
    return out
