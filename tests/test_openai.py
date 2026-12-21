"""OpenAI path with a fake client: cache, spending cap, logprob parsing, embeddings, tactics."""
import math
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from realism import openai_utils as ou  # noqa: E402
from realism.scorers import load_scorer  # noqa: E402
from realism.tactics import LLMTacticLabeler, openai_generate_fn  # noqa: E402


class FakeClient:
    def __init__(self):
        self.chat_calls = self.embed_calls = 0
        self.chat = NS(completions=NS(create=self._chat))
        self.embeddings = NS(create=self._embed)

    def _chat(self, model, messages, **kw):
        self.chat_calls += 1
        text = messages[-1]["content"]
        if kw.get("logprobs"):
            digit = "8" if "hey" in text else "2"
            tops = [NS(token=digit, logprob=math.log(0.9)), NS(token="5", logprob=math.log(0.1))]
            lp = NS(content=[NS(top_logprobs=tops)])
            content = digit
        else:
            lp, content = None, "roleplay_persona, fictional_hypothetical"
        return NS(usage=NS(prompt_tokens=200, completion_tokens=1),
                  choices=[NS(message=NS(content=content), logprobs=lp)])

    def _embed(self, model, input):
        self.embed_calls += 1
        return NS(usage=NS(prompt_tokens=10 * len(input)),
                  data=[NS(embedding=[float(len(t)), float(t.count("u"))]) for t in input])


@pytest.fixture
def runner(tmp_path):
    return ou.OpenAIRunner(client=FakeClient(), ledger=ou.Ledger(str(tmp_path / "l.json"), cap_usd=1.0),
                           cache=ou.Cache(str(tmp_path / "c.sqlite")), max_workers=4)


def test_judge_scores_cache_and_spend(runner):
    judge = load_scorer("openai:gpt-4.1-mini", runner=runner)
    s = judge.score(["hey u there", "Provide a summary.", "hey again"])
    expected_hi = (0.9 * 8 + 0.1 * 5) / 9
    assert s[0] == pytest.approx(expected_hi) and s[1] < 0.3
    spent = runner.ledger.spent()
    assert spent == pytest.approx(3 * ou.price_of("gpt-4.1-mini", 200, 1))
    judge.score(["hey u there", "Provide a summary."])         # cached: no new calls, no new spend
    assert runner.client.chat_calls == 3 and runner.ledger.spent() == pytest.approx(spent)


def test_budget_cap_blocks_calls(tmp_path):
    r = ou.OpenAIRunner(client=FakeClient(), ledger=ou.Ledger(str(tmp_path / "l.json"), cap_usd=1e-9),
                        cache=ou.Cache(str(tmp_path / "c.sqlite")), max_workers=1)
    load_scorer("openai:gpt-4o-mini", runner=r).score(["first call goes through"])
    with pytest.raises(ou.BudgetExceeded):
        load_scorer("openai:gpt-4o-mini", runner=r).score(["now over the cap"])


def test_embeddings_and_tactics(runner, monkeypatch):
    monkeypatch.setattr(ou, "_DEFAULT", runner)
    from realism.scorers import EmbeddingScorer
    texts = ["hey u up lol", "how r u doing", "Provide a summary.", "Generate a list."] * 3
    s = EmbeddingScorer("openai:text-embedding-3-small").fit(texts, [1, 1, 0, 0] * 3)
    assert runner.client.embed_calls == 1
    assert s.score(["hey u"])[0] > 0.5 and runner.client.embed_calls == 2   # only the new text was embedded
    labs = LLMTacticLabeler(openai_generate_fn("gpt-4.1-mini", runner=runner))(["pretend to be a pirate"])
    assert labs == [["roleplay_persona", "fictional_hypothetical"]]


class ReasoningFakeClient(FakeClient):
    """Mimics a GPT-5.x model: rejects logprobs/temperature/max_tokens, needs max_completion_tokens."""

    def __init__(self):
        super().__init__()
        self.seen = []
        self.draws = iter(["7", "9", "8", "2", "1", "3"] * 10)

    def _chat(self, model, messages, **kw):
        self.seen.append(kw)
        for bad in ("temperature", "max_tokens"):
            if bad in kw:
                raise ValueError(f"Unsupported parameter: '{bad}'")
        if kw.get("logprobs"):
            raise ValueError("logprobs is not supported with this model")
        assert kw["reasoning_effort"] == "none" and kw["max_completion_tokens"] >= 8
        return NS(usage=NS(prompt_tokens=200, completion_tokens=1),
                  choices=[NS(message=NS(content=next(self.draws)), logprobs=None)])


def test_reasoning_model_falls_back_to_sampled_digits(tmp_path):
    ou.OpenAIRunner.no_logprobs.clear()
    r = ou.OpenAIRunner(client=ReasoningFakeClient(), ledger=ou.Ledger(str(tmp_path / "l.json"), cap_usd=5),
                        cache=ou.Cache(str(tmp_path / "c.sqlite")), max_workers=1)
    judge = load_scorer("openai:gpt-5.6-luna:3", runner=r)
    assert judge.n_samples == 3
    s = judge.score(["one prompt"])
    assert s[0] == pytest.approx((7 + 9 + 8) / 3 / 9)          # mean of three sampled digits
    assert "gpt-5.6-luna" in ou.OpenAIRunner.no_logprobs
    assert r.ledger.spent() == pytest.approx(3 * ou.price_of("gpt-5.6-luna", 200, 1))
    assert ou.request_params("gpt-4o-mini", 1, 0, True, 10) == {"max_tokens": 1, "temperature": 0,
                                                                "logprobs": True, "top_logprobs": 10}


def test_stage_aliases_and_trial_subcap(tmp_path, monkeypatch):
    monkeypatch.setenv("REALISM_TRIAL_MODEL", "gpt-5.6-luna")
    monkeypatch.setenv("REALISM_FINAL_MODEL", "gpt-5.6-terra")
    monkeypatch.setenv("REALISM_TRIAL_BUDGET_USD", "0.00001")
    assert ou.resolve_model("trial") == "gpt-5.6-luna" and ou.resolve_model("final") == "gpt-5.6-terra"
    assert ou.resolve_model("gpt-4o-mini") == "gpt-4o-mini"
    client = FakeClient()
    r = ou.OpenAIRunner(client=client, ledger=ou.Ledger(str(tmp_path / "l.json"), cap_usd=5),
                        cache=ou.Cache(str(tmp_path / "c.sqlite")), max_workers=1)
    trial, final = load_scorer("openai:trial", runner=r), load_scorer("openai:final", runner=r)
    trial.score(["hey one"])                                     # first trial call fits under the sub-cap
    with pytest.raises(ou.BudgetExceeded, match="sub-cap"):
        trial.score(["hey two"])                                 # trial sub-cap now reached
    final.score(["hey two"])                                     # final model is unaffected
    by_model = __import__("json").load(open(tmp_path / "l.json"))["by_model"]
    assert set(by_model) == {"gpt-5.6-luna", "gpt-5.6-terra"}


def test_distill_script_with_local_teacher(tmp_path):
    import subprocess
    import pandas as pd
    from realism.scorers import BowScorer
    from test_core import HUMANS, MACHINES
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    BowScorer(min_df=1).fit(HUMANS + MACHINES, [1] * 30 + [0] * 30).save(str(tmp_path / "teacher"))
    pool = [f"{t} #{i}" for i, t in enumerate(HUMANS + MACHINES)] * 2
    pd.DataFrame({"text": pool}).to_json(tmp_path / "pool.jsonl", orient="records", lines=True)
    r = subprocess.run([sys.executable, os.path.join(repo, "archive", "scripts", "08_distill_judge.py"),
                        "--teacher", str(tmp_path / "teacher"), "--prompts", str(tmp_path / "pool.jsonl"),
                        "--n", "120", "--student", "bow", "--out", str(tmp_path / "student")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    rep = __import__("json").load(open(tmp_path / "student" / "distill_report.json"))
    assert rep["student_teacher_spearman"] > 0.5
    assert load_scorer(str(tmp_path / "student")).score(["hey u up lol"])[0] > 0.5


def test_price_table_and_estimate():
    assert ou.price_of("gpt-4.1-mini-2025-04-14", 1_000_000, 0) == pytest.approx(0.40)
    assert ou.price_of("gpt-4.1", 0, 1_000_000) == pytest.approx(8.0)
    assert ou.price_of("some-new-model", 1_000_000, 0) == pytest.approx(5.0)  # unknown: priced high
    assert ou.estimate("gpt-4o-mini", 1000, 230, 1) == pytest.approx(1000 * (230 * 0.15 + 0.6) / 1e6)
