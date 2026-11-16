"""Common interface: every scorer maps a list of prompts to P(human-written) in [0, 1]."""
from __future__ import annotations

import inspect
import json
import os
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class RealismScorer(ABC):
    name: str = "base"
    trainable: bool = True

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> "RealismScorer":
        return self

    @abstractmethod
    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Return P(human) for each text, shape (n,), values in [0, 1]."""

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        json.dump({"type": self.name, **self._config()}, open(os.path.join(path, "scorer.json"), "w"), indent=2)
        self._save_state(path)

    # subclasses override these two
    def _config(self) -> dict:
        return {}

    def _save_state(self, path: str) -> None:
        pass


def load_scorer(path_or_spec: str, **kwargs) -> RealismScorer:
    """Load a saved scorer directory, or build an untrained one from a spec like 'llm' / 'llm:Qwen/...'.

    kwargs are forwarded (e.g. device=, encoder= for offline tests).
    """
    from .bow import BowScorer
    from .embedding import EmbeddingScorer
    from .llm_judge import LLMJudgeScorer

    registry = {c.name: c for c in (BowScorer, EmbeddingScorer, LLMJudgeScorer)}
    cfg_path = os.path.join(path_or_spec, "scorer.json")
    if os.path.isfile(cfg_path):
        cfg = json.load(open(cfg_path))
        cls = registry[cfg.pop("type")]
        return cls.load(path_or_spec, cfg, **kwargs)
    kind, _, model = path_or_spec.partition(":")
    if kind == "openai":  # "openai:gpt-4.1-mini" or "openai:gpt-5.6-luna:3" (3 samples if no logprobs)
        name, _, n = (model or "gpt-4.1-mini").partition(":")
        return LLMJudgeScorer(name, backend="openai", n_samples=int(n) if n else 1,
                              **{k: v for k, v in kwargs.items() if k in ("runner", "batch_size")})
    if kind not in registry:
        raise ValueError(f"'{path_or_spec}' is neither a saved scorer dir nor one of {list(registry)}")
    cls = registry[kind]
    accepted = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}  # e.g. BowScorer ignores device=
    return cls(**({"model_name": model} if model else {}), **kwargs)
