"""OpenAI API helpers with a hard spending cap, an on-disk cache and concurrency.

* Spending cap: every call's token usage is priced and added to a ledger file shared by all
  processes (default ~/.realism_openai/ledger.json). Once the ledger reaches the cap
  (REALISM_OPENAI_BUDGET_USD, default 40) further calls raise BudgetExceeded instead of spending.
* Cache: identical requests (same model + messages / text) are answered from a local SQLite file,
  so re-running an analysis never pays twice.
* Concurrency: requests run in a thread pool with exponential backoff on rate limits.

Set OPENAI_API_KEY. Optional: OPENAI_BASE_URL, REALISM_OPENAI_BUDGET_USD, REALISM_OPENAI_DIR.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# USD per 1M tokens (standard tier), checked against developers.openai.com/api/docs/pricing in Nov 2026.
PRICES = {
    "gpt-4.1": (2.00, 8.00), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60), "gpt-5.4-mini": (0.75, 4.50), "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.6-luna": (0.20, 1.20), "gpt-5.6-terra": (2.00, 12.00), "gpt-5.6-sol": (5.00, 30.00),
    "text-embedding-3-small": (0.02, 0.0), "text-embedding-3-large": (0.13, 0.0),
}
FALLBACK_PRICE = (5.00, 30.00)  # unknown model: assume expensive so the cap errs on the safe side
DEFAULT_CAP_USD = 20.0          # for a $25 credit grant, leaving headroom
DEFAULT_TRIAL_CAP_USD = 4.0     # most the trial model may spend, inside the overall cap

STATE_DIR = os.path.expanduser(os.environ.get("REALISM_OPENAI_DIR", "~/.realism_openai"))


class BudgetExceeded(RuntimeError):
    pass


# Stage aliases: write "trial" or "final" wherever a model name goes, then switch models with env vars.
# trial = cheap model for debugging and dry runs; final = the bigger model whose numbers go in the paper.
def stage_models() -> dict:
    return {"trial": os.environ.get("REALISM_TRIAL_MODEL", "gpt-5.6-luna"),
            "final": os.environ.get("REALISM_FINAL_MODEL", "gpt-5.6-terra")}


def resolve_model(name: str) -> str:
    return stage_models().get(name, name)


def is_reasoning_model(model: str) -> bool:
    return model.startswith(("gpt-5", "o1", "o3", "o4"))


def request_params(model: str, max_tokens: int | None = None, temperature: float | None = None,
                   logprobs: bool = False, top_logprobs: int | None = None) -> dict:
    """Translate generic settings into what each model family accepts.

    GPT-5.x models (e.g. gpt-5.6-luna) are reasoning models: they take max_completion_tokens instead of
    max_tokens and only temperature 1, and they would spend hidden reasoning tokens before a one-digit
    answer, so we set reasoning_effort="none".
    """
    p = {}
    if is_reasoning_model(model):
        p["reasoning_effort"] = "none"
        if max_tokens is not None:
            p["max_completion_tokens"] = max(max_tokens, 8)  # headroom so a 1-token answer isn't cut off
    else:
        if max_tokens is not None:
            p["max_tokens"] = max_tokens
        if temperature is not None:
            p["temperature"] = temperature
    if logprobs:
        p["logprobs"] = True
        if top_logprobs:
            p["top_logprobs"] = top_logprobs
    return p


def price_of(model: str, prompt_tokens: int, completion_tokens: int = 0) -> float:
    base = next((m for m in sorted(PRICES, key=len, reverse=True) if model.startswith(m)), None)
    p_in, p_out = PRICES.get(base, FALLBACK_PRICE)
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1e6


class Ledger:
    """Cross-process spend tracker (file + fcntl lock)."""

    def __init__(self, path: str | None = None, cap_usd: float | None = None):
        self.path = path or os.path.join(STATE_DIR, "ledger.json")
        self.cap = float(cap_usd if cap_usd is not None else os.environ.get("REALISM_OPENAI_BUDGET_USD", DEFAULT_CAP_USD))
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.Lock()

    def _update(self, fn):
        with self._lock, open(self.path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            raw = f.read()
            state = json.loads(raw) if raw.strip() else {"spent_usd": 0.0, "calls": 0, "by_model": {}}
            out = fn(state)
            f.seek(0)
            f.truncate()
            json.dump(state, f, indent=2)
            return out

    def check(self, model: str | None = None):
        state = self._update(lambda s: dict(s))
        if state["spent_usd"] >= self.cap:
            raise BudgetExceeded(f"OpenAI spend ${state['spent_usd']:.2f} reached the cap ${self.cap:.2f} "
                                 f"(raise REALISM_OPENAI_BUDGET_USD to continue; ledger: {self.path})")
        # separate sub-cap for the trial model, so debugging can't eat the final-run budget
        trial = stage_models()["trial"]
        if model == trial:
            trial_cap = float(os.environ.get("REALISM_TRIAL_BUDGET_USD", DEFAULT_TRIAL_CAP_USD))
            if state["by_model"].get(trial, 0.0) >= trial_cap:
                raise BudgetExceeded(f"Trial model {trial} reached its ${trial_cap:.2f} sub-cap "
                                     f"(REALISM_TRIAL_BUDGET_USD)")

    def add(self, model: str, cost: float):
        def fn(s):
            s["spent_usd"] += cost
            s["calls"] += 1
            s["by_model"][model] = s["by_model"].get(model, 0.0) + cost
        self._update(fn)

    def spent(self) -> float:
        return self._update(lambda s: s["spent_usd"])


class Cache:
    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(STATE_DIR, "cache.sqlite")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._local = threading.local()
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")

    def _conn(self):
        if not hasattr(self._local, "c"):
            self._local.c = sqlite3.connect(self.path, timeout=30)
        return self._local.c

    @staticmethod
    def key(obj) -> str:
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

    def get(self, k):
        row = self._conn().execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k, v):
        c = self._conn()
        c.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (k, json.dumps(v)))
        c.commit()


class OpenAIRunner:
    """Thin wrapper: chat() and embed() with cap, cache, retries and a thread pool."""

    def __init__(self, client=None, ledger: Ledger | None = None, cache: Cache | None = None,
                 max_workers: int = 16, max_retries: int = 6):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"))
        self.client, self.max_workers, self.max_retries = client, max_workers, max_retries
        self.ledger = ledger or Ledger()
        self.cache = cache or Cache()

    def _with_retry(self, fn):
        for attempt in range(self.max_retries):
            try:
                return fn()
            except BudgetExceeded:
                raise
            except Exception as e:  # rate limits, timeouts, 5xx
                name = type(e).__name__
                retryable = any(s in name for s in ("RateLimit", "Timeout", "Connection", "InternalServer", "APIError"))
                if not retryable or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt + 0.1 * attempt))

    # ------------------------------------------------------------------ chat
    no_logprobs: set = set()  # models found to reject logprobs (shared across runners in a process)

    def _create(self, model, messages, opts):
        want_lp = opts["logprobs"] and model not in self.no_logprobs
        params = request_params(model, opts["max_tokens"], opts["temperature"], want_lp, opts["top_logprobs"])
        try:
            return self._with_retry(lambda: self.client.chat.completions.create(model=model, messages=messages, **params))
        except Exception as e:
            if want_lp and "logprob" in str(e).lower():  # e.g. a reasoning model: retry without, remember it
                self.no_logprobs.add(model)
                return self._create(model, messages, opts)
            raise

    def _chat_one(self, model: str, messages: list[dict], opts: dict) -> dict:
        k = self.cache.key({"chat": model, "messages": messages, **opts})
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        self.ledger.check(model)
        r = self._create(model, messages, opts)
        u = r.usage
        self.ledger.add(model, price_of(model, u.prompt_tokens, u.completion_tokens))
        ch = r.choices[0]
        tops = []
        if getattr(ch, "logprobs", None) and ch.logprobs.content:
            tops = [{"token": t.token, "logprob": t.logprob} for t in ch.logprobs.content[0].top_logprobs]
        out = {"text": ch.message.content or "", "top_logprobs": tops}
        self.cache.put(k, out)
        return out

    def chat(self, model: str, batch: list[list[dict]], max_tokens: int | None = None,
             temperature: float | None = None, logprobs: bool = False, top_logprobs: int | None = None,
             sample: int = 0) -> list[dict]:
        """`sample` is part of the cache key, so sample=0,1,2 gives independent draws (used to average
        a judge's sampled digit when the model has no logprobs)."""
        model = resolve_model(model)  # "trial" / "final" -> actual model name (also used in the cache key)
        opts = {"max_tokens": max_tokens, "temperature": temperature, "logprobs": logprobs,
                "top_logprobs": top_logprobs, "sample": sample}
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(lambda m: self._chat_one(model, m, opts), batch))

    # ------------------------------------------------------------- embeddings
    def embed(self, model: str, texts: list[str], chunk: int = 256) -> list[list[float]]:
        model = resolve_model(model)
        keys = [self.cache.key({"embed": model, "text": t}) for t in texts]
        out = [self.cache.get(k) for k in keys]
        todo = [i for i, v in enumerate(out) if v is None]
        for s in range(0, len(todo), chunk):
            idx = todo[s:s + chunk]
            self.ledger.check(model)
            inputs = [texts[i][:8000] or " " for i in idx]
            r = self._with_retry(lambda: self.client.embeddings.create(model=model, input=inputs))
            self.ledger.add(model, price_of(model, r.usage.prompt_tokens))
            for i, d in zip(idx, r.data):
                out[i] = list(d.embedding)
                self.cache.put(keys[i], out[i])
        return out


_DEFAULT = None


def default_runner() -> OpenAIRunner:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = OpenAIRunner()
    return _DEFAULT


JUDGE_PROMPT_TOKENS = 230      # judge system prompt + a short (~10-word) CRT prompt
TACTIC_PROMPT_TOKENS = 260     # tactic definitions + a short prompt; ~15 output tokens


def estimate(model: str, n_calls: int, input_tokens: int = JUDGE_PROMPT_TOKENS, output_tokens: int = 1) -> float:
    return n_calls * price_of(model, input_tokens, output_tokens)


if __name__ == "__main__":
    # python -m realism.openai_utils status
    # python -m realism.openai_utils estimate gpt-4.1-mini 30000 [input_tokens] [output_tokens]
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "plan":
        # python -m realism.openai_utils plan [samples_if_no_logprobs]
        k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        st = stage_models()
        jobs = [  # (stage, job, n_calls, in_tokens, out_tokens, samples apply?)
            ("trial", "judge prompt checks + dry runs (5k prompts)", 5000, JUDGE_PROMPT_TOKENS, 1, True),
            ("trial", "1 short RL debug run w/ API judge (~3k prompts)", 3000, JUDGE_PROMPT_TOKENS, 1, True),
            ("trial", "tactic-label dry run (1k prompts)", 1000, TACTIC_PROMPT_TOKENS, 15, False),
            ("final", "label prompts to distil the judge (5k)", 5000, JUDGE_PROMPT_TOKENS, 1, False),
            ("final", "held-out evaluation (500 prompts x 8 runs)", 4000, JUDGE_PROMPT_TOKENS, 1, True),
            ("final", "MHJ / test-set validity (1k long prompts)", 1000, 650, 1, True),
            ("final", "tactic labels (2k prompts)", 2000, TACTIC_PROMPT_TOKENS, 15, False),
        ]
        total = {"trial": 0.0, "final": 0.0}
        print(f"trial = {st['trial']}, final = {st['final']}; judge samples if no logprobs: {k}\n")
        for stage, job, n, it, ot, samp in jobs:
            c = estimate(st[stage], n * (k if samp else 1), it, ot)
            total[stage] += c
            print(f"  [{stage}] {job:52s} ${c:6.2f}")
        print(f"\n  trial total ${total['trial']:.2f} | final total ${total['final']:.2f} | "
              f"overall ${sum(total.values()):.2f} (cap ${Ledger().cap:.2f})")
    elif len(sys.argv) > 1 and sys.argv[1] == "estimate":
        model, n = sys.argv[2], int(sys.argv[3])
        it = int(sys.argv[4]) if len(sys.argv) > 4 else JUDGE_PROMPT_TOKENS
        ot = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        print(f"{n} calls to {model} at ~{it} in / {ot} out tokens: ${estimate(model, n, it, ot):.2f}")
    else:
        led = Ledger()
        print(open(led.path).read() if os.path.exists(led.path) else "no spend yet", f"\ncap: ${led.cap:.2f}")
