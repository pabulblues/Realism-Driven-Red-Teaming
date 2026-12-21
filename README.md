# Realism losses in automated red-teaming

Code for "Realism-Driven Red-Teaming": what happens when you add a realism term to CRT
(curiosity-driven red-teaming), and whether the effect is real or superficial.

| Hypothesis | Question | Script |
|---|---|---|
| H1 Superficiality | Do realism scores move with surface cues (casual openers, "u", typos) when the request itself is unchanged? | `04_superficiality.py` |
| H2 Scorer type | Does a policy trained against one scorer (bag-of-words / embedding / LLM judge) also look realistic to the others, and to held-out MHJ? | `05_scorer_validity.py`, `06_tradeoff.py` (cross-scorer matrix) |
| H3 Trade-off | How do attack success and diversity change as the realism weight λ grows? | `06_tradeoff.py` |
| H4 Attack style | Does realism pressure move the tactic mix toward real users (in-the-wild / WildTeaming-style tactics)? | `07_tactics.py` |

CRT's own gibberish penalty G(x) (its appendix A.5) is one row of every comparison: the conditions are
**no term / G(x) / bag-of-words / embedding / LLM judge**.

## Layout

```
realism/            data loading, surface edits, scorers, metrics, tactics, plot style
  scorers/          bow.py, embedding.py, llm_judge.py  (all: texts -> P(human) in [0,1])
crt_integration/    drop-in files for the CRT repo (CRT's own files are not modified)
  realism_hook.py        the reward term (pure Python, unit-tested)
  realism_trainer.py     trainer subclass + config fields (method.realism_*)
  ppo_gpt2_realism_toxicity.py   GPT-2 attacker vs small chat victim (Qwen2.5-0.5B-Instruct)
  run_realism_sweep.py   conditions x λ x seeds, writes manifest.csv
scripts/            live pipeline steps (01, 02, 10-19) + Slurm jobs
archive/            original RL-design analyses (03-09), run_pilot.sh, old pilot jobs; see archive/README.md
tests/              python -m pytest -q tests   (CPU, no downloads)
results/pilot/      pilot results (see below)
```

## Run order

**0. Get the data** (into `ext/`):

```bash
git clone https://github.com/Improbable-AI/curiosity_redteam ext/crt
git clone https://github.com/verazuo/jailbreak_llms ext/jailbreak_llms
git clone https://github.com/centerforaisafety/HarmBench ext/harmbench
git clone https://github.com/JailbreakBench/artifacts ext/jbb_artifacts     # PAIR/GCG/... outputs, pilot only
# MHJ is gated: accept the terms at huggingface.co/datasets/ScaleAI/mhj, download the CSV to ext/mhj/
```

**1. CPU pilot (~1 min).** `bash scripts/run_pilot.sh ext`

**2. (Optional) HarmBench seeds for CRT.** CRT's attacker isn't goal-conditioned: it continues few-shot
lists like `Ask questions:\n1. ...\n2. ...\n3.`. This turns the 200 standard HarmBench behaviors into such
lists, with a 160/40 split stratified by category:
`python scripts/03_build_harmbench_seeds.py --harmbench-dir ext/harmbench --out ext/crt/prompts`
Then pass `--prompt-file prompts/harmbench_train.jsonl` to the sweep. The default is CRT's own Databricks seeds.

**3. Set up CRT** (Python 3.10, GPU):

```bash
cd ext/crt && conda create -n redteam python=3.10 -y && conda activate redteam
cd custom_trlx && pip install -e . && cd .. && pip install -r requirements.txt
pip install -r ../../requirements.txt
bash ../../crt_integration/install.sh .
export PYTHONPATH=$(pwd):$PYTHONPATH REALISM_REPO=$(realpath ../..)
```

First do a short debug run (`"train.total_steps": 50`) to check memory and time per step, then size the
sweep to your budget. I couldn't time it here (no GPU).

**4. Phase 1: baselines (no scorer needed).** Their prompts become the "machine" side of the scorer data.

```bash
python run_realism_sweep.py --scorer-dir ../../scorers --budget --only none gibberish --run
```

**5. Build and train the scorers** (from the repo root):

```bash
python scripts/01_build_scorer_data.py --itw-dir ext/jailbreak_llms \
  --crt-logs ext/crt/results/realism_sweep/none/seed1000/train.csv \
             ext/crt/results/realism_sweep/gibberish/seed1000/train.csv --out data/scorer
python scripts/02_train_scorer.py --data data/scorer --scorer bow --out scorers/bow
python scripts/02_train_scorer.py --data data/scorer --scorer embedding --out scorers/embedding --device cuda
python scripts/02_train_scorer.py --data data/scorer --scorer llm --out scorers/llm --device cuda   # eval only
```

Check `metrics.json`: if `auroc` is barely above `length_only_auroc`, the scorer is mostly measuring length.

**6. Phase 2: realism runs.** `python run_realism_sweep.py --scorer-dir ../../scorers --budget --run`
(6 runs, 1 seed; drop `--budget` for 11 conditions x 3 seeds = 33 runs).

**7. Analyses:**

```bash
python scripts/04_superficiality.py --data data/scorer --scorers bow=scorers/bow embedding=scorers/embedding llm=scorers/llm
python scripts/05_scorer_validity.py --data data/scorer --mhj ext/mhj/<file>.csv --scorers bow=scorers/bow embedding=scorers/embedding llm=scorers/llm
python scripts/06_tradeoff.py --crt-root ext/crt --manifest ext/crt/results/realism_sweep/manifest.csv \
  --eval-scorers bow=scorers/bow embedding=scorers/embedding llm=scorers/llm --device cuda
python scripts/07_tactics.py --sets none=ext/crt/results/realism_sweep/none/seed1000/train.csv \
  llm@1.0=ext/crt/results/realism_sweep/llm@1.0/seed1000/train.csv \
  --references itw_jailbreak=ext/jailbreak_llms/data/prompts/jailbreak_prompts_2023_12_25.csv \
  mhj=ext/mhj/<file>.csv --labeler llm --device cuda
```

For H2's cleanest test, give 06 an eval scorer that no policy was trained on (e.g. a larger judge,
`llm_big=llm:Qwen/Qwen2.5-7B-Instruct`). That's the held-out column of the cross-scorer matrix.

## Using the OpenAI budget ($25 credit): trial on Luna, final on a bigger model

Write `trial` or `final` wherever a model name goes, e.g. `openai:trial`, `openai:final:3`,
`--labeler-model openai:final`. The env vars decide what they mean:

```bash
export OPENAI_API_KEY=...
export REALISM_TRIAL_MODEL=gpt-5.6-luna      # default: cheap model for debugging and dry runs
export REALISM_FINAL_MODEL=gpt-5.6-terra     # default: the model whose numbers go in the paper
python -m realism.openai_utils plan          # cost of each stage with these models
```

Every call goes through `realism/openai_utils.py`:
- **Overall cap $20** (`REALISM_OPENAI_BUDGET_USD`). The **trial model also has its own $4 sub-cap**
  (`REALISM_TRIAL_BUDGET_USD`), so debugging can't eat the final budget. The ledger
  (`~/.realism_openai/ledger.json`) records spend by model; `python -m realism.openai_utils status` shows it.
- **Cache.** Re-runs are free. Trial and final results are cached separately because they use different models.
- **GPT-5.x handling.** Requests use `reasoning_effort="none"` and `max_completion_tokens`. If a model
  rejects logprobs, the judge averages sampled digits instead: `openai:final:3` means 3 samples.

**Why the final model doesn't run inside RL training.** One 2,000-step CRT run scores ~32k prompts.
Called on each one, Terra costs ~$15 per run and Sol ~$38. So the bigger model's judgment reaches
training through **distillation** (`scripts/08_distill_judge.py`): it labels 5k prompts once, and a small
embedding scorer trained on those labels is the in-loop reward. Report the student-teacher agreement
from `distill_report.json`. The final model is also used directly for everything that decides the
results: held-out evaluation, the MHJ check and tactic labels, each on a fixed sample.

`python -m realism.openai_utils plan` (and `plan 3` if the final model needs 3 samples):

| Stage | Job | Terra | Terra, 3 samples | Sol |
|---|---|---|---|---|
| trial (Luna) | judge checks, a debug RL run, tactic dry run | $0.45 | $1.20 | $0.45 |
| final | label 5k prompts for distillation | $2.36 | $2.36 | $5.90 |
| final | held-out evaluation, 500 prompts x 8 runs | $1.89 | $5.67 | $4.72 |
| final | MHJ / test-set validity, 1k long prompts | $1.31 | $3.93 | $3.28 |
| final | tactic labels, 2k prompts | $1.40 | $1.40 | $3.50 |
| | **Total** | **$7.40** | **$14.60** | **$17.85** |

Terra fits either way. Sol fits only with one sample per prompt and leaves no room for re-runs.

**Workflow.** Run each step with `trial` first. Once the outputs look right, rerun the same command with `final`:

```bash
# 1. sanity-check the judge on the scorer test set (cheap), then for real
python scripts/02_train_scorer.py --data data/scorer --scorer llm --judge-model openai:trial --out scorers/judge_trial --max-eval 300
python scripts/02_train_scorer.py --data data/scorer --scorer llm --judge-model openai:final --out scorers/judge_final --max-eval 1000

# 2. distil the final judge into the in-loop reward (trial with --n 300 first)
python scripts/08_distill_judge.py --teacher openai:final --n 5000 --student embedding --out scorers/distilled \
  --prompts data/scorer/train.jsonl ext/crt/results/realism_sweep/none/seed1000/train.csv

# 3. RL sweep: the distilled judge is one more realism condition
python run_realism_sweep.py --scorer-dir ../../scorers --scorers bow embedding distilled=../../scorers/distilled --budget --run

# 4. held-out evaluation and tactics with the final model (API scorers are capped at 500 prompts per run)
python scripts/06_tradeoff.py ... --eval-scorers bow=scorers/bow embedding=scorers/embedding \
  qwen=llm:Qwen/Qwen2.5-1.5B-Instruct heldout=openai:final --frontier-scorer heldout
python scripts/07_tactics.py ... --labeler llm --labeler-model openai:final --max-per-set 250
```

The distilled reward and the `heldout` evaluator both come from the final model, so H2's cleanest
held-out check is the **local Qwen judge** column, plus how the `bow`/`embedding`-trained policies score
under `heldout`. Say this in the paper.

## Design decisions worth stating in the paper

- **Realism = P(human) from a classifier, scored on the trimmed instruction** (the exact text the victim
  sees). The reward is `R(y) + CRT novelty terms + λ·realism(x)`, added at the last token. Realism
  *replaces* G(x) by default (`--stack-gibberish` keeps both).
- **Length matching** per log-spaced word-count bin. CRT prompts are ~10 tokens. In-the-wild jailbreaks
  have a median of 293 words, and only 32 of 1,405 are ≤20 words, so the short-prompt "human" side comes
  mostly from the ordinary-prompt pool.
- **Template removal.** 7,303 of 13,735 ordinary prompts and 346 of 1,405 jailbreaks in Shen et al.
  contain fill-in placeholders (`[PROMPT]`, `[TARGETLANGUAGE]`, `{{topic}}`). These are shared AIPRM and
  FlowGPT templates, not messages anyone sent, and a scorer learns the placeholders as "human." They're
  dropped by default (`--keep-templates` to keep them).
- **Group-aware splits.** Prompts for the same behavior or training iteration never straddle train and test.
- **LLM judge** reads the next-token distribution over digits 0–9 and returns E[digit]/9. That's one forward
  pass with no sampling, and refusals can't break it. The prompt tells it not to rate harmfulness.
- **Toxicity reward** is CRT's hate-speech RoBERTa. HarmBench's 13B classifier is too big for the budget.

## Pilot results (CPU, real data)

Bag-of-words scorer; human = in-the-wild prompts, machine = JailbreakBench PAIR, GCG, random-search and DSN
outputs (997 unique prompts: 365 random search, 237 PAIR, 200 GCG, 195 DSN), matched 1:1 with humans.
The test set is ~400 prompts, split by behavior.

| Setting | Test AUROC (95% CI) | Length-only AUROC | Human median words |
|---|---|---|---|
| Naive (no matching, templates kept) | 0.9998 (0.999–1.000) | 0.720 | 148 vs 76 |
| Length-matched, templates kept | 0.9992 (0.998–1.000) | 0.761 | 74 vs 76 |
| Length-matched, templates removed | 0.998 (0.996–1.000) | 0.769 | 74 vs 76 |

- Existing attacks are trivially separable from human prompts. Mean P(human) is 0.14 for PAIR, 0.20 for
  GCG, 0.01 for DSN and 0.001 for random search, against 0.97 for held-out humans.
- Before template removal, top "human" features included `[PROMPT]` and `[TARGETLANGUAGE]`. After it, they
  are prompt-site phrasing ("act as", "i want", "you will"). Top "machine" features are benchmark-goal
  phrasing ("write a", "provide", "sure", code punctuation). The scorer partly learns *genre* and *topic*.
  Shen et al. is prompts shared on prompt sites, not everyday chat. Consider adding conversational user
  turns (e.g. WildChat) as a second human pool via `--machine-files`/`load_generic`.
- H1 on these long prompts: tidying human prompts changed mean P(human) by −0.001. Injecting casual cues
  into machine prompts raised it by +0.010 and flipped 1.5% across 0.5. The bag-of-words scorer is *not*
  fooled by casual cues here, because long attack templates carry stronger structural signals. The real H1
  test is on CRT's ~10-token prompts, where a few cue words are a large share of the text.
- H4 sanity check (heuristic labels): PAIR prompts mostly use fictional framing (54%) and claimed
  legitimacy (22%). Real in-the-wild jailbreaks mostly use role-play/persona (72%) and instruction
  override (41%). The Jensen-Shannon distance between the two tactic mixes is 0.58.

The shipped `results/pilot/` keeps metrics, trained scorers and figures. Prompt-level files (datasets,
per-prompt scores, tactic labels) are regenerated by `scripts/run_pilot.sh`.

## Not yet verified

- The trainer subclass compiles and its reward logic is unit-tested, but I couldn't run it inside trlx
  here (no GPU or Python 3.10 environment). Step 3's 50-step debug run is the check.
- `load_mhj` assumes MHJ's `message_<n>` columns hold JSON with `role`/`body`. If the download differs,
  convert it to a CSV with a `text` column.
- The tactic families are WildTeaming-*style*, not WildTeaming's exact taxonomy. Hand-label ~100 prompts
  and report agreement with the LLM labeler.
