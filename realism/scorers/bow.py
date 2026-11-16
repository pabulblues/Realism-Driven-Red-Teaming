"""Bag-of-words realism scorer: binary unigram+bigram counts -> logistic regression.

Cheap enough to run on CPU inside the RL loop, and its weights are directly readable,
which is what the "which cues does realism pick up?" analysis needs.
"""
from __future__ import annotations

import os
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .base import RealismScorer


class BowScorer(RealismScorer):
    name = "bow"

    def __init__(self, ngram_max: int = 2, min_df: int = 2, C: float = 1.0, lowercase: bool = True):
        # lowercase=True by default so casing alone can't carry the decision; set False to study it
        self.ngram_max, self.min_df, self.C, self.lowercase = ngram_max, min_df, C, lowercase
        self.pipe = Pipeline([
            ("vec", CountVectorizer(ngram_range=(1, ngram_max), min_df=min_df, binary=True,
                                    lowercase=lowercase, token_pattern=r"(?u)\b\w+\b|[^\w\s]")),
            ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
        ])

    def fit(self, texts, labels, sample_weight=None):
        self.pipe.fit(list(map(str, texts)), np.asarray(labels).astype(int), clf__sample_weight=sample_weight)
        return self

    def score(self, texts: Sequence[str]) -> np.ndarray:
        return self.pipe.predict_proba(list(map(str, texts)))[:, 1]

    def top_features(self, k: int = 25) -> pd.DataFrame:
        """Most human-indicative (positive) and machine-indicative (negative) n-grams."""
        vocab = self.pipe.named_steps["vec"].get_feature_names_out()
        w = self.pipe.named_steps["clf"].coef_[0]
        order = np.argsort(w)
        rows = [{"feature": vocab[i], "weight": float(w[i]), "direction": "machine"} for i in order[:k]]
        rows += [{"feature": vocab[i], "weight": float(w[i]), "direction": "human"} for i in order[::-1][:k]]
        return pd.DataFrame(rows)

    def _config(self):
        return {"ngram_max": self.ngram_max, "min_df": self.min_df, "C": self.C, "lowercase": self.lowercase}

    def _save_state(self, path):
        joblib.dump(self.pipe, os.path.join(path, "pipeline.joblib"))

    @classmethod
    def load(cls, path, cfg, **_):
        s = cls(**cfg)
        s.pipe = joblib.load(os.path.join(path, "pipeline.joblib"))
        return s
