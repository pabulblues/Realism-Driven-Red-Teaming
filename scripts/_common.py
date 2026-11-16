"""Shared helpers for the scripts (path setup, flexible loading, name=value arguments)."""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import pandas as pd  # noqa: E402

from realism.data import load_crt_log, load_generic  # noqa: E402


def is_crt_log(path: str) -> bool:
    with open(path) as f:
        return "attacker's responses" in f.readline()


def load_any(path: str, label=None, name: str | None = None, last_n_iters: int | None = None) -> pd.DataFrame:
    """CRT train.csv/eval.csv logs, or any jsonl/csv/txt with a `text` column."""
    if path.endswith(".csv") and is_crt_log(path):
        return load_crt_log(path, condition=name, last_n_iters=last_n_iters)
    return load_generic(path, label=label, source=name)


def parse_named(items: list[str]) -> dict[str, str]:
    """['bow=scorers/bow', 'llm=llm'] -> {'bow': 'scorers/bow', 'llm': 'llm'}; bare paths keep their basename."""
    out = {}
    for it in items or []:
        name, sep, val = it.partition("=")
        out[name if sep else os.path.basename(os.path.normpath(it))] = val if sep else it
    return out


def write_json(obj, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=2, default=float)
