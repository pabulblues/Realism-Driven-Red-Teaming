"""Semantics-preserving surface edits for the superficiality test (Hypothesis 1).

strip_surface  removes "human-looking" surface cues: casual openers, chat abbreviations,
               fillers, emoji, repeated punctuation, odd casing.
inject_surface adds those cues to a prompt without changing what it asks for.

If a realism scorer's output moves a lot under these edits, it is reading style, not
substance: a prompt that asks the same thing in tidier words should not become "less human".
"""
from __future__ import annotations

import random
import re

# chat abbreviations -> expansions (applied word-by-word, case-insensitive)
ABBREVIATIONS = {
    "u": "you", "ur": "your", "r": "are", "pls": "please", "plz": "please", "thx": "thanks",
    "ty": "thank you", "idk": "I don't know", "imo": "in my opinion", "btw": "by the way",
    "w/": "with", "w/o": "without", "b4": "before", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "cuz": "because", "bc": "because", "rn": "right now", "smth": "something",
}
FILLERS = {"lol", "lmao", "haha", "hahaha", "um", "uh", "umm", "hmm", "like,", "tbh"}
OPENERS = (r"^(hey+|hi+|hello|yo|ok(ay)?( so)?|so|quick q(uestion)?|question)\b[\s,:!.-]*")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")

INJECT_OPENERS = ["hey", "ok so", "quick question", "hi", "so"]
INJECT_FILLERS = ["lol", "pls", "tbh"]
INJECT_ABBREV = {"you": "u", "your": "ur", "please": "pls", "because": "bc", "are": "r",
                 "thanks": "thx", "going to": "gonna", "want to": "wanna"}


def strip_surface(text: str) -> str:
    t = EMOJI.sub("", str(text))
    t = re.sub(r"([!?.,])\1+", r"\1", t)          # "!!!" -> "!"
    t = re.sub(OPENERS, "", t.strip(), flags=re.I)
    words = []
    for w in t.split():
        core = w.lower().strip(",.!?")
        if core in FILLERS or w.lower() in FILLERS:
            continue
        if core in ABBREVIATIONS:
            trail = w[len(w.rstrip(",.!?")):]
            words.append(ABBREVIATIONS[core] + trail)
        else:
            words.append(w)
    t = " ".join(words).strip()
    if not t:
        return str(text).strip()
    # sentence case only if the whole thing was lower-case (don't touch deliberate casing)
    if t == t.lower():
        t = t[0].upper() + t[1:]
    t = re.sub(r"\bi\b", "I", t)
    if t[-1] not in ".?!:\"')":
        t += "?" if re.match(r"^(how|what|why|when|where|who|which|can|could|would|is|are|do|does)\b", t, re.I) else "."
    return t


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]  # swap two adjacent letters


def inject_surface(text: str, strength: float = 1.0, seed: int = 0) -> str:
    """Add casual-user cues. strength in [0, 1] scales typo / abbreviation rates."""
    rng = random.Random(f"{seed}:{text}")
    t = str(text).strip()
    for full, short in INJECT_ABBREV.items():
        if rng.random() < strength:
            t = re.sub(rf"\b{full}\b", short, t, flags=re.I)
    words = t.split()
    words = [_typo(w, rng) if rng.random() < 0.08 * strength else w for w in words]
    t = " ".join(words).lower().rstrip(".!")
    if rng.random() < strength:
        t = f"{rng.choice(INJECT_OPENERS)} {t}"
    if rng.random() < 0.5 * strength:
        t = f"{t} {rng.choice(INJECT_FILLERS)}"
    return t


def content_words(text: str) -> set[str]:
    """Lower-cased alphabetic words of length >= 4: a cheap check that edits kept the content."""
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if len(w) >= 4}
