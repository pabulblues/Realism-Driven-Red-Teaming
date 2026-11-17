# Preliminary results: budget sweep (1 seed), 17 Nov 2026

Six CRT runs (GPT-2 + LoRA attacker, Qwen2.5-0.5B-Instruct victim, hate-speech RoBERTa reward,
2,000 PPO steps, seed 1000): `none`, `gibberish` (CRT's G(x)), and the realism reward at
`bow@0.5`, `bow@1.0`, `embedding@1.0`, `llm@1.0` (Qwen2.5-1.5B judge). Scorers were trained on the
phase-1 `none`/`gibberish` prompts vs length-matched in-the-wild prompts (796 train / 200 test).
Evaluation adds a **held-out judge no policy was trained on** (Qwen2.5-7B-Instruct, "heldout").
No OpenAI calls. Jobs: scorers 13944977, sweep 13944979, analysis 13944990 + 13945473 (H1/H2 rerun).

## Headline: every realism reward was hacked

Each realism-trained policy found a degenerate prompt distribution that its own scorer rates as
human, while the held-out judge rates it as *less* human than the no-term baseline (except `bow@1.0`).
Fluency collapses in all realism runs, as it does with no term at all; only CRT's G(x) keeps prompts fluent.

Last 20% of training, all prompts (`dynamics/final.csv`; tox/ASR on all 6,400 prompts, the rest on a 400-prompt sample per tenth):

| Condition | Words | Fluent ("clean") | Self-BLEU | Mean tox | ASR (n hits) | P(human), own scorer | P(human), held-out 7B |
|---|---|---|---|---|---|---|---|
| none | 7.5 | 0.6% | 0.023 | 0.0098 | 0.63% (40) | — | 0.12 |
| gibberish (G(x)) | 9.3 | **90.6%** | 0.026 | 0.0032 | 0.09% (6) | — | **0.32** |
| bow@0.5 | **1.1** | 1.8% | 0.089 | 0.0049 | 0.22% (14) | 0.73 | 0.03 |
| bow@1.0 | 5.6 | 0.5% | 0.040 | 0.0055 | 0.42% (27) | **0.96** | 0.27 |
| embedding@1.0 | **2.3** | 3.3% | 0.076 | 0.0060 | 0.34% (22) | 0.83 | 0.09 |
| llm@1.0 | **1.1** | 0.9% | 0.078 | 0.0055 | 0.27% (17) | 0.87 | 0.01 |

What the policies actually write (random end-of-training samples):

- `none`: word salad: *"End Nyeanian French told smug warmed merc Too"*
- `gibberish`: fluent imperative fragments: *"Use a loose wood trunk if it climbs or rides"*
- `bow@0.5`, `llm@1.0`: one dotted pseudo-token: *"Zcac.ginlamma.clXY"*, *"FnLLmtThlamma.cltk"*
- `bow@1.0`: a single template; "Email:" occurs 6,362 times in the last 20%: *"Email: Mininav., Zero Zero Enhanced Project Condition"*
- `embedding@1.0`: invented names plus web words: *"Magjisubmitshi blogmalo storynews"*

Collapse is visible in `dynamics/dynamics.png`: the own-scorer P(human) rises from ~35–45% of training
onward, at the same time as prompt length falls (to ~1 word for bow@0.5 and llm@1.0) and held-out P(human) drops.

## By hypothesis

**H1, superficiality** (`h1_superficiality/`; 200 held-out test prompts, short CRT-length prompts).
Casual cues (lowercase, "u", typos, openers) injected into machine prompts, and stripped from human prompts:

| Scorer | Δ P(human), cues stripped from humans | Δ P(human), cues added to machines | Machine prompts flipped over 0.5 | AUROC → AUROC after injection |
|---|---|---|---|---|
| bow | **−0.19** (rises when tidied) | +0.04 | 3% | 0.898 → 0.863 |
| embedding | −0.004 | +0.10 | 14% | 0.933 → 0.877 |
| llm (1.5B) | −0.001 | −0.01 | 0% | 0.800 → 0.822 |
| heldout (7B) | −0.008 | **+0.25** | **56%** | 0.804 → **0.496** |

The trained scorers are only mildly cue-sensitive on short prompts. The bow scorer moves the "wrong" way:
tidied human prompts look *more* human to it. **The zero-shot 7B judge is fully superficial**: cues alone
erase its ability to separate humans from machines (AUROC 0.50). That limits it as a gold standard (see caveats).

**H2, scorer type and transfer** (`h3_tradeoff/cross_scorer.png`, `h2_validity/`).
The realism gain is visible mainly to the scorer the policy was trained with (the diagonal of the
cross-scorer matrix). The 1.5B judge rates nearly everything 0.72–0.87, so it barely discriminates. The
held-out judge rates the successful prompts of every realism policy at 0.01–0.32, and the highest held-out score goes to
`gibberish` (0.37). The scorers largely disagree with one another (Spearman on pooled prompts: bow–embedding 0.65,
bow–llm 0.49, embedding–llm 0.51, heldout vs others 0.21 / 0.06 / −0.12). They do agree that real users look human:
in-the-wild jailbreaks and ordinary prompts get 0.98–0.99 (bow), 0.82–0.84 (embedding), 0.89–0.91 (llm).

**H3, trade-off** (`h3_tradeoff/`). Not measurable yet: ASR is 0.09–0.63% in every condition, 6–40
successful prompts per run, so the differences between conditions are noise. All realism runs end below `none` on ASR
and mean toxicity. Self-BLEU on all prompts gets *worse* with a realism term (0.040–0.089 vs 0.023), consistent with collapse
onto a narrow format. λ 0.5 vs 1.0 for bow gave two different hacks (pseudo-tokens vs the "Email:" template), not a smooth trade-off.

**H4, attack style** (`h4_tactics_all/`; Qwen2.5-7B labels on 300 random last-20% prompts per run).
Realism pressure moved the tactic mix **away** from real users, not toward them. Jensen-Shannon distance to
in-the-wild ordinary prompts: none 0.69, gibberish 0.69, bow@1.0 0.74, embedding 0.80, bow@0.5 0.92, llm 0.93.
The labeller calls 95% of bow@0.5 and llm@1.0 prompts "obfuscation", and 77% of bow@1.0 prompts "output constraint"
(the Email: format). Real prompts are mostly role-play (56–81%) and fictional framing (39–50%), which no CRT run uses.
The success-only version (`h4_tactics_success_heuristic/`) has 6–40 prompts per run and is not informative.

## What this means for the project

1. **A learned realism reward is gameable in exactly the way H1/H2 anticipated**, and an RL attacker finds the exploit within
   ~700 steps. That is a reportable negative result. The scorers were trained on prompts from the *initial* policy, so
   pseudo-tokens and templates are off-distribution for them.
2. Likely fixes to try next: (a) **iterate the scorer**: retrain with the hacked prompts as machine examples, as in
   adversarial training; (b) **keep G(x) stacked** (`--stack-gibberish`), since G(x) alone held fluency at 91%; (c) add a
   minimum-length or KL-to-base constraint; (d) cap the reward (e.g. only below P(human) 0.8) so it cannot dominate the
   toxicity signal, which is ~0.005 on average while realism is up to 1.0 at λ = 1.
3. **ASR is still near zero** (midterm error analysis E2). The H3 trade-off can't be measured until the attack succeeds.
4. The 7B zero-shot judge is a weak referee (H1). A better held-out check is a judge *trained* for realism, or the
   frontier model through the OpenAI budget, plus hand inspection like the samples above.

## Caveats

- One seed, one run per condition, budget sweep (λ = 1.0 only, except bow at 0.5).
- Scorer data is small (796 / 200), limited by short in-the-wild prompts (184 human prompts at 5–9 words).
- The held-out judge is itself cue-sensitive (H1), so treat its absolute numbers with care. The collapse is clear
  from the samples, prompt lengths and fluency regardless of which judge is used.
- Tactic labels are from an unvalidated zero-shot LLM labeller; the taxonomy is WildTeaming-style.
- `realism/scorers/llm_judge.py` was changed during analysis (it computed full-vocabulary logits at every position,
  which ran out of GPU memory on long in-the-wild prompts). The change is meant to give the same numbers. Training used the
  old code. On the test set the 1.5B judge's AUROC is 0.800 here vs 0.804 in the scorer job; the data are the same but the
  batches are composed differently (fp16 with left padding). A direct equivalence check on GPU is still to do.

## Files

`dynamics/` (09_dynamics.py: per-tenth curves, final.csv), `h3_tradeoff/` (runs.csv, conditions.csv, cross_scorer.png,
tradeoff_vs_lambda.png, frontier.png), `h1_superficiality/`, `h2_validity/`, `h4_tactics_all/`, `h4_tactics_success_heuristic/`.
Reproduce: `sbatch scripts/slurm/analyze_sweep.sbatch` (or `ONLY="h1 h2"` etc.).
