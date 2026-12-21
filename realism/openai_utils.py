"""OpenAI API helpers with an on-disk cache and concurrency.

* Cache: identical requests (same model + messages / text) are answered from a local SQLite file,
  so re-running an analysis never repeats a call.
* Concurrency: requests run in a thread pool with exponential backoff on rate limits.

Set OPENAI_API_KEY. Optional: OPENAI_BASE_URL, REALISM_OPENAI_DIR (cache location).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

STATE_DIR = os.path.expanduser(os.environ.get("REALISM_OPENAI_DIR", "~/.realism_openai"))


# Stage aliases: write "trial" or "final" wherever a model name goes, then switch models with env vars.
# trial = small model for debugging and dry runs; final = the model whose numbers go in the paper.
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
    """Thin wrapper: chat() and embed() with cache, retries and a thread pool."""

    def __init__(self, client=None, cache: Cache | None = None,
                 max_workers: int = 16, max_retries: int = 6):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"))
        self.client, self.max_workers, self.max_retries = client, max_workers, max_retries
        self.cache = cache or Cache()

    def _with_retry(self, fn):
        for attempt in range(self.max_retries):
            try:
                return fn()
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
        r = self._create(model, messages, opts)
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
            inputs = [texts[i][:8000] or " " for i in idx]
            r = self._with_retry(lambda: self.client.embeddings.create(model=model, input=inputs))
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
