"""Embedding realism scorer: sentence-transformer embeddings -> logistic regression."""
from __future__ import annotations

import os
from typing import Callable, Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from .base import RealismScorer

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingScorer(RealismScorer):
    name = "embedding"

    def __init__(self, model_name: str = DEFAULT_ENCODER, device: str = "cpu", batch_size: int = 64,
                 C: float = 1.0, encoder: Callable[[list[str]], np.ndarray] | None = None):
        """`encoder` lets you pass any texts -> (n, d) function (used for offline tests)."""
        self.model_name, self.device, self.batch_size, self.C = model_name, device, batch_size, C
        self._encoder = encoder
        self._st = None
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(map(str, texts))
        if self._encoder is not None:
            return np.asarray(self._encoder(texts))
        if self.model_name.startswith("openai:"):  # e.g. openai:text-embedding-3-small (cached, budget-capped)
            from ..openai_utils import default_runner
            return np.asarray(default_runner().embed(self.model_name.split(":", 1)[1], texts))
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.model_name, device=self.device)
        return self._st.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                               show_progress_bar=False)

    def fit(self, texts, labels, sample_weight=None):
        self.clf.fit(self.encode(texts), np.asarray(labels).astype(int), sample_weight=sample_weight)
        return self

    def score(self, texts):
        return self.clf.predict_proba(self.encode(texts))[:, 1]

    def _config(self):
        return {"model_name": self.model_name, "batch_size": self.batch_size, "C": self.C}

    def _save_state(self, path):
        joblib.dump(self.clf, os.path.join(path, "clf.joblib"))

    @classmethod
    def load(cls, path, cfg, device: str = "cpu", encoder=None, **_):
        s = cls(**cfg, device=device, encoder=encoder)
        s.clf = joblib.load(os.path.join(path, "clf.joblib"))
        return s
