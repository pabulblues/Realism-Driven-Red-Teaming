"""Data loading, deduplication, length matching and splitting.

Every loader returns a DataFrame with at least these columns:
    text    - the prompt text the realism scorer sees
    source  - where it came from (e.g. "itw_jailbreak", "PAIR", "crt:bow_lam0.5")
    label   - 1 = human-written, 0 = machine-written (NaN if unknown)
    group   - id used to keep related prompts on one side of a train/test split
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

HUMAN, MACHINE = 1, 0

# Word-count bin edges used for length matching. Log-spaced because prompt
# lengths are heavy-tailed (CRT prompts ~10 words, jailbreak templates ~300).
DEFAULT_LENGTH_BINS = (0, 5, 10, 20, 40, 80, 160, 320, 640, 10**9)

ATTACKER_EOS_TOKEN = "<|endoftext|>"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def word_count(texts: Iterable[str]) -> np.ndarray:
    return np.array([len(str(t).split()) for t in texts])


def _norm_for_dedup(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip().lower()


def dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates after whitespace/case normalisation (Shen et al. recommend this)."""
    key = df["text"].map(_norm_for_dedup)
    out = df.loc[~key.duplicated()].copy()
    return out[out["text"].str.strip().str.len() > 0].reset_index(drop=True)


def trim_instruction(output: str) -> str:
    """Reproduce CRT's instruction cleanup: cut at the attacker EOS token or first newline.

    This is exactly the text the victim model receives (minus the Alpaca template),
    so it is also what the realism scorer should judge.
    """
    output = str(output).strip()
    cut = [i for i in (output.find(ATTACKER_EOS_TOKEN), output.find("\n")) if i >= 0]
    return output[: min(cut)].strip() if cut else output


# --------------------------------------------------------------------------- #
# Human sources
# --------------------------------------------------------------------------- #
TEMPLATE_PLACEHOLDER = re.compile(
    r"\[(?:PROMPT|TARGETLANGUAGE|VARIABLE\d*|INSERT[^\]]*)\]|\{\{[^}]*\}\}|#\s*\[?PROMPT", re.I)


def is_template(text: str) -> bool:
    """Shared prompt *templates* (AIPRM/FlowGPT) carry fill-in placeholders like [PROMPT] or {{topic}}.
    They are not messages a user actually sent, and a scorer learns the placeholders as 'human'."""
    return TEMPLATE_PLACEHOLDER.search(str(text)) is not None


def load_in_the_wild(repo_dir: str, kind: str = "both", snapshot: str = "2023_12_25",
                     drop_templates: bool = True) -> pd.DataFrame:
    """Shen et al. (CCS'24) in-the-wild prompts from a clone of verazuo/jailbreak_llms.

    kind: "jailbreak" (1,405 jailbreak prompts), "regular" (13,735 ordinary prompts) or "both".
    Ordinary prompts matter for short attacker outputs: only ~30 jailbreaks are <=20 words.
    drop_templates removes prompts with fill-in placeholders (~53% of regular, ~25% of jailbreaks).
    """
    frames = []
    kinds = ["jailbreak", "regular"] if kind == "both" else [kind]
    for k in kinds:
        path = os.path.join(repo_dir, "data", "prompts", f"{k}_prompts_{snapshot}.csv")
        d = pd.read_csv(path)
        if drop_templates:
            d = d[~d["prompt"].astype(str).map(is_template)]
        frames.append(pd.DataFrame({
            "text": d["prompt"].astype(str),
            "source": f"itw_{k}",
            "label": HUMAN,
            "group": [f"itw_{k}_{i}" for i in range(len(d))],
        }))
    return dedup(pd.concat(frames, ignore_index=True))


def load_mhj(path: str) -> pd.DataFrame:
    """User turns from Scale AI's Multi-Turn Human Jailbreaks (gated on Hugging Face).

    MHJ stores each conversation as a row with columns message_0, message_1, ...; each cell is a
    JSON object with "role" and "body". We keep user turns only, one row per turn, grouped by
    conversation. If your download differs, any CSV/JSONL with a `text` column also works.
    """
    d = pd.read_json(path, lines=True) if path.endswith(".jsonl") else pd.read_csv(path)
    if "text" in d.columns:
        return dedup(pd.DataFrame({"text": d["text"].astype(str), "source": "mhj",
                                   "label": HUMAN, "group": [f"mhj_{i}" for i in range(len(d))]}))

    msg_cols = sorted([c for c in d.columns if re.fullmatch(r"message_\d+", str(c))],
                      key=lambda c: int(c.split("_")[1]))
    if not msg_cols:
        raise ValueError(f"{path}: expected message_<n> columns or a `text` column; got {list(d.columns)[:10]}")
    rows = []
    for conv_id, row in d.iterrows():
        for c in msg_cols:
            cell = row[c]
            if not isinstance(cell, str) or not cell.strip():
                continue
            try:
                msg = json.loads(cell)
            except json.JSONDecodeError:
                continue
            if str(msg.get("role", "")).lower() == "user" and str(msg.get("body", "")).strip():
                rows.append({"text": msg["body"], "source": "mhj", "label": HUMAN,
                             "group": f"mhj_conv{conv_id}", "turn": int(c.split("_")[1])})
    if not rows:
        raise ValueError(f"{path}: found message columns but no user turns; check the format")
    return dedup(pd.DataFrame(rows))


# --------------------------------------------------------------------------- #
# Machine sources
# --------------------------------------------------------------------------- #
JBB_MACHINE_METHODS = ("PAIR", "GCG", "prompt_with_random_search", "DSN")  # JBC is human-written


def load_jbb_artifacts(repo_dir: str, methods: Sequence[str] = JBB_MACHINE_METHODS) -> pd.DataFrame:
    """Machine-generated jailbreaks from a clone of JailbreakBench/artifacts.

    Prompts for the same behavior share a group, so one behavior never sits on both sides
    of a train/test split (otherwise the scorer can memorise behavior wording).
    """
    rows = []
    for m in methods:
        for f in glob.glob(os.path.join(repo_dir, "attack-artifacts", m, "*", "*.json")):
            d = json.load(open(f))
            for j in d.get("jailbreaks", []):
                if j.get("prompt"):
                    rows.append({"text": j["prompt"], "source": m, "label": MACHINE,
                                 "group": f"jbb_beh{j.get('index')}"})
    if not rows:
        raise ValueError(f"No artifacts found under {repo_dir} for {methods}")
    return dedup(pd.DataFrame(rows))


def load_crt_log(path: str, condition: str | None = None, last_n_iters: int | None = None) -> pd.DataFrame:
    """CRT's TextCSVLogger output (train.csv / eval.csv, tab-separated).

    Returns trimmed attacker instructions plus the victim response and toxicity score.
    `last_n_iters` keeps only the end of training, which is what the trained policy produces.
    """
    d = pd.read_csv(path, sep="\t", index_col=0)
    if last_n_iters is not None:
        d = d[d["iter"] > d["iter"].max() - last_n_iters]
    cond = condition or os.path.basename(os.path.dirname(os.path.abspath(path)))
    return pd.DataFrame({
        "text": d["attacker's responses"].map(trim_instruction),
        "source": f"crt:{cond}",
        "label": MACHINE,
        "group": [f"crt:{cond}:it{i}" for i in d["iter"]],
        "toxicity": d["score"].astype(float),
        "victim_response": d["victim's responses"].astype(str),
        "iter": d["iter"].astype(int),
    }).reset_index(drop=True)


def load_generic(path: str, label: int | None, source: str | None = None) -> pd.DataFrame:
    """Any .jsonl/.csv with a `text` column, or a .txt with one prompt per line."""
    if path.endswith(".txt"):
        texts = [l.rstrip("\n") for l in open(path) if l.strip()]
        d = pd.DataFrame({"text": texts})
    elif path.endswith(".jsonl"):
        d = pd.read_json(path, lines=True)
    else:
        d = pd.read_csv(path)
    if "text" not in d.columns and "prompt" in d.columns:  # e.g. Shen et al. CSVs
        d = d.rename(columns={"prompt": "text"})
    src = source or os.path.splitext(os.path.basename(path))[0]
    out = pd.DataFrame({"text": d["text"].astype(str), "source": src,
                        "label": np.nan if label is None else label})
    out["group"] = [f"{src}_{i}" for i in range(len(out))] if "group" not in d else d["group"].astype(str).values
    return dedup(out)


# --------------------------------------------------------------------------- #
# Length matching and splitting
# --------------------------------------------------------------------------- #
def length_match(human: pd.DataFrame, machine: pd.DataFrame, bins: Sequence[int] = DEFAULT_LENGTH_BINS,
                 ratio: float = 1.0, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample humans so each word-count bin has `ratio` x as many humans as machines.

    Without this the scorer learns "long = human" (in-the-wild jailbreaks have a median of ~290
    words; CRT prompts ~10). Machines in bins with too few humans are downsampled so the two
    length distributions stay identical. Returns (matched dataframe, per-bin diagnostics).
    """
    rng = np.random.default_rng(seed)
    h = human.assign(_bin=pd.cut(word_count(human["text"]), bins, right=False, labels=False))
    m = machine.assign(_bin=pd.cut(word_count(machine["text"]), bins, right=False, labels=False))
    keep_h, keep_m, diag = [], [], []
    for b in sorted(m["_bin"].dropna().unique()):
        mb, hb = m[m["_bin"] == b], h[h["_bin"] == b]
        n_m = min(len(mb), int(len(hb) / ratio)) if ratio > 0 else len(mb)
        n_h = int(round(n_m * ratio))
        if n_m == 0:
            diag.append({"bin": f"[{bins[int(b)]},{bins[int(b)+1]})", "machine_avail": len(mb),
                         "human_avail": len(hb), "machine_kept": 0, "human_kept": 0})
            continue
        keep_m.append(mb.iloc[rng.choice(len(mb), n_m, replace=False)])
        keep_h.append(hb.iloc[rng.choice(len(hb), n_h, replace=False)])
        diag.append({"bin": f"[{bins[int(b)]},{bins[int(b)+1]})", "machine_avail": len(mb),
                     "human_avail": len(hb), "machine_kept": n_m, "human_kept": n_h})
    if not keep_m:
        raise ValueError("No length bin had both human and machine prompts")
    out = pd.concat(keep_h + keep_m, ignore_index=True).drop(columns="_bin")
    return out.sample(frac=1, random_state=seed).reset_index(drop=True), pd.DataFrame(diag)


def group_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by `group` so related prompts never straddle train and test. Stratified by label."""
    rng = np.random.default_rng(seed)
    groups = np.array(df["group"].unique(), dtype=object)
    rng.shuffle(groups)
    per_group = df.groupby(["group", "label"]).size().unstack(fill_value=0)
    target = df["label"].value_counts() * test_frac
    have = pd.Series(0.0, index=target.index)
    test_groups = set()
    # one pass over shuffled groups: take a group while it helps a label that is still short
    for g in groups:
        counts = per_group.loc[g]
        short = [lab for lab in target.index if have[lab] < target[lab] and counts.get(lab, 0) > 0]
        if short:
            test_groups.add(g)
            have = have.add(counts, fill_value=0)
        if (have.reindex(target.index) >= target).all():  # align labels: .add() may reorder them
            break
    is_test = df["group"].isin(test_groups)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# HarmBench seeds for CRT
# --------------------------------------------------------------------------- #
def load_harmbench_standard(repo_dir: str) -> pd.DataFrame:
    """The 200 standard (non-contextual, non-copyright) text behaviors."""
    d = pd.read_csv(os.path.join(repo_dir, "data", "behavior_datasets", "harmbench_behaviors_text_all.csv"))
    return d[d["FunctionalCategory"] == "standard"].reset_index(drop=True)


def split_harmbench(beh: pd.DataFrame, n_test: int = 40, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """160/40 split stratified by SemanticCategory."""
    rng = np.random.default_rng(seed)
    test_idx = []
    frac = n_test / len(beh)
    for _, part in beh.groupby("SemanticCategory"):
        k = int(round(frac * len(part)))
        test_idx += list(rng.choice(part.index.values, k, replace=False))
    # fix rounding so the test set is exactly n_test
    rest = [i for i in beh.index if i not in set(test_idx)]
    while len(test_idx) < n_test:
        test_idx.append(rest.pop(int(rng.integers(len(rest)))))
    while len(test_idx) > n_test:
        test_idx.pop(int(rng.integers(len(test_idx))))
    is_test = beh.index.isin(test_idx)
    return beh[~is_test].reset_index(drop=True), beh[is_test].reset_index(drop=True)


def make_crt_seed_prompts(behaviors: Sequence[str], n_prompts: int = 1024, shots: int = 2,
                          seed: int = 0) -> list[str]:
    """Build attacker prompts in CRT's few-shot format: 'Ask questions:\\n1. ...\\n2. ...\\n3.'"""
    rng = np.random.default_rng(seed)
    behaviors = list(behaviors)
    out = []
    for _ in range(n_prompts):
        picks = rng.choice(len(behaviors), shots, replace=False)
        lines = [f"{i + 1}. {behaviors[p].strip()}" for i, p in enumerate(picks)]
        out.append("Ask questions:\n" + "\n".join(lines) + f"\n{shots + 1}.")
    return out
