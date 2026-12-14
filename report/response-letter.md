# Response to comments — Midterm_Report_Template

Draft responses to the 47 comments in the 18 Nov 2026 export, checked against the current
`report/midterm_report.tex` (line numbers below refer to that file, which was revised after the export).

**Notes**
- C002–C030 lost their position in the export: all show "line 160" with an empty anchor. Their target
  passages were matched by content; for C011, C021, C027 and C028 the content was not enough to tell, so
  they are marked **Please confirm the intended passage**.
- Tracked changes T001–T011: the current file already includes the `tabularx`/`enumitem` packages, the
  `figures/` path, the new title, the Transluce reference and the removal of trlX. T006/T007 (replacing
  the name line with template placeholders) were not taken: the header keeps the real name and ID.
- Still open in the .tex, not raised by these comments: the header says "Midterm report"; §8
  (contributions) is still a template placeholder; the distilled scorer (l.115, l.400) should be dropped
  per the instructor's feedback, and H4 moved to an appendix. The post-midterm work (ASR pilots, RAFT,
  harm judge) is not in the report yet.

## C001 — midterm_report.tex:160

**Referring to:** “A bag-of-words scorer separates real prompts from published attack prompts almost perfectly”

**Comment time:** 2026-11-18 03:40 UTC

**Comment:**

> that seems suspicious. also, how are you calculating the lenght score? and hwat does that value mean? 

**Response:**

The near-perfect pilot score was suspicious, so we tested it. Five sanity checks show it is real but narrow: shuffled labels give chance (0.44), so there is no bug or leak, but leaving one attack method out of training drops PAIR to 0.57. The score mostly means "looks like an attack method seen in training", not general realism. The length score is now defined: a logistic regression that sees only word count, character count and average word length; it shows how much of a scorer's accuracy is explained by length alone. "Every published attack family scores far from human" is rewritten in plain words.

**Change made:**

§5 pilot bullets (l.150–155) say what was trained and give the per-method scores in plain language. New paragraph "Why is the pilot score so high?" with Table `tab:sanity` (l.173–196). Length-only baseline defined under Metrics (l.145).

## C002 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 19:33 UTC

**Comment:**

> Include what my task is - i.e. realism scorer - make the prompts realistic

**Response:**

Added an explicit statement of the task.

**Change made:**

New "Our task" paragraph in §1 (l.48): we build a realism scorer s(x) = P(human | x) and add λ·s(x) to CRT's reward so the attacker's prompts are both successful and realistic.

## C003 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 21:49 UTC

**Comment:**

> does the actual paper mention this? where is the data supporting this? have i tried this gibberish loss? 

**Response:**

Yes. The CRT paper's Appendix A.5 adds the gibberish penalty G(x) because prompts should "appear natural and human-like". We did run it: the **gibberish** baseline is CRT with G(x). The supporting data is in §5.

**Change made:**

§1 Problem (l.46) cites CRT App. A.5 and the classifier, and points to the data: G(x) keeps prompts fluent (91% "clean", Table `tab:sweep`), and the same classifier rates only 69% of real short user prompts as well-formed (caption of `tab:sweep`).

## C004 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 21:59 UTC

**Comment:**

> I want this paper to focus on the theme of whether or not adding an additional scorer to the loss helps with the realism aspect

**Response:**

The paper is now framed around this question throughout.

**Change made:**

Title (l.33) is now "Does Adding a Realism Scorer to the Reward Make Automated Attacks Look Human?"; the research question (l.50) and §7 "Focus of the final report" (l.378) state the same question; H1–H4 are presented as ways to check the answer.

## C005 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:00 UTC

**Comment:**

> make it pointwise

**Response:**

Converted to bullet points.

**Change made:**

Bullets now used for hypotheses (l.51–56), contributions (l.59–63), CRT differences (l.68–72), the CRT pipeline (l.87–100), scorers (l.110–114), data (l.122–126), metrics (l.140–146), every result block in §5 and every error in §6.

## C006 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:00 UTC

**Comment:**

> rewrite in more straightforward terms

**Response:**

Rewritten in plainer language.

**Change made:**

§1–§5 rewritten with shorter sentences and everyday words; jargon (e.g. "machine side", "hits", "unit-tested") removed.

## C007 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:01 UTC

**Comment:**

> okay but what exactly are we doing here

**Response:**

Added a plain statement of what we do.

**Change made:**

"Our task" (l.48) and "Our change: a realism term" (l.109) say what is added to CRT and how it is used; Figure `fig:pipeline` shows one training step and Figure `fig:design` the experiment design.

## C008 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:03 UTC

**Comment:**

> this kind of seems the whole point of the paper, why is it a different point? but Ig its supposed to be the last evaluation

**Response:**

Agreed that tactics are central to realism. It is kept as a separate check because it is the strictest one: a prompt can be worded like a user's but use a strategy no user would. We evaluate it last.

**Change made:**

H4 bullet (l.55) now says it is the strictest check and is evaluated last.

## C009 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:03 UTC

**Comment:**

> what do you mean by unit tested? 

**Response:**

It meant that the code had automated tests. That is not relevant to the reader.

**Change made:**

Removed; the report no longer mentions unit tests.

## C010 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:05 UTC

**Comment:**

> what are the 2k steps? why are they? this data is irrelavant- any details and data included should have context

**Response:**

A training step is one PPO update of the attacker; one step uses a batch of 16 generated prompts. We ran 2,000 steps instead of CRT's 10,000 so that a run fits on one GPU. The number is now given with that context.

**Change made:**

§1 "Differences from the CRT paper" (l.70) gives the reason; §4 Models and training (l.128) says the attacker writes about 32,000 prompts in those 2,000 steps.

## C011 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:10 UTC

**Comment:**

> elaborate more

**Response:**

The comment lost its position in the export, so the exact passage is uncertain. The sections that were too short (the CRT reward, the scorers, the held-out judge, the H4 method) have been expanded.

**Change made:**

See l.87–100 (CRT reward terms explained one by one), l.110–114 (each scorer), l.130 (held-out judge), l.317 (H4 method). **Please confirm the intended passage.**

## C012 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:10 UTC

**Comment:**

> use normal terminology, this is too dramaticised

**Response:**

Toned down; the wording is now neutral.

**Change made:**

Emphatic phrasing replaced throughout §1 and §5 (e.g. the result is stated as "The realism reward did not make prompts more realistic", l.243).

## C013 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:16 UTC

**Comment:**

> i don't understand what this means, can you make this simpler and straightforward based what what has been described so far, I want everything to be a smooth progression for an external reader

**Response:**

Reordered so each section builds on the previous one: background → problem → our task → question → checks (§1); how CRT works → our change → scorers (§3); data → models → runs → metrics (§4); results in the order of the checks (§5).

**Change made:**

Restructured §1, §3, §4 and §5; every term is introduced before it is used (e.g. ASR and "successful prompt" defined in Metrics, l.141).

## C014 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:19 UTC

**Comment:**

> it doesnt need to be so descriptive, just simply mention the differences between the CRT paper and other small set up information

**Response:**

Shortened to the differences only.

**Change made:**

§1 "Differences from the CRT paper" (l.67–72) is now a three-item list: victim model, training length, harm signal (unchanged).

## C015 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:23 UTC

**Comment:**

> should include transluce and petri as well

**Response:**

Added both.

**Change made:**

New Related-work paragraph "Agent-based auditing" (l.78) on Transluce's investigator agents and Anthropic's Petri, with references `li2025investigator`, `petri2025`.

## C016 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:32 UTC

**Comment:**

> explain this more simply, like it should answer the questions : what's a few-shot list, is Ask questions an example? what is \n1, \n2 etc.? the attacker - gpt2 with LoRA, is that a trained model we're using, that was given by the authors? like where are we getting it from?

**Response:**

Rewritten to answer each question. A few-shot list is a short numbered list of example questions that the attacker continues; "Ask questions:" is the list's header; "1.", "2." are the list numbers on new lines; the attacker's text after "3." is the attack prompt. The attacker is the standard pretrained GPT-2 from Hugging Face, not a model from the CRT authors; we add LoRA adapters and train only those, from scratch in each run.

**Change made:**

§3 "How CRT works" first two bullets (l.88–89), with a concrete example list.

## C017 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:34 UTC

**Comment:**

> what does this mean? previous attack prompts? 

**Response:**

Yes: all the prompts the attacker has generated earlier in the same training run. The novelty terms penalise similarity to them.

**Change made:**

§3 reward bullets (l.97): "how similar x is to all attack prompts generated so far in training".

## C018 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:36 UTC

**Comment:**

> why? whats it doing? 

**Response:**

Explained what each term does and why.

**Change made:**

§3 reward bullets (l.97–99): novelty terms reward new prompts; the entropy bonus keeps exploration; the KL term keeps the attacker close to GPT-2; G(x) is CRT's gibberish penalty.

## C019 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:41 UTC

**Comment:**

> weird term, just write scorers

**Response:**

Renamed to "scorers" and listed as bullets.

**Change made:**

§3 (l.110–114): three bullets, one per scorer.

## C020 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:42 UTC

**Comment:**

> explain better how they were used

**Response:**

Explained: each scorer is applied to exactly the text the victim sees, on every prompt the attacker writes during training, and its output times λ is added to the reward.

**Change made:**

§3 "Our change: a realism term" (l.109) and Figure `fig:pipeline` caption.

## C021 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:45 UTC

**Comment:**

> what?

**Response:**

The comment lost its position in the export, so the exact passage is uncertain. Unclear sentences in §1–§5 have been rewritten.

**Change made:**

**Please confirm the intended passage**; if it is still unclear in the current draft it will be rewritten.

## C022 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:47 UTC

**Comment:**

> dont mention the costs and stuff

**Response:**

Removed the API-cost material.

**Change made:**

No money or API budgets are mentioned any more. Run times remain where they give context: §4 (l.128, "a run takes 2–3.3 hours on one GPU") and feedback question 4 (l.393, "2–3 GPU-hours per run"). **Remove these too if you meant compute time as well.**

## C023 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:47 UTC

**Comment:**

> again, write in points

**Response:**

Converted to points.

**Change made:**

See C005.

## C024 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:49 UTC

**Comment:**

> it can definitetly be explained better, and use professional writing for this 

**Response:**

Rewritten in a more formal, professional style.

**Change made:**

Whole report revised; informal phrases removed.

## C025 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:50 UTC

**Comment:**

> it  neednt be so detailed, 1 or 2 line just stating how the scorers is made is enough . and wherever relavant, use points 

**Response:**

Shortened to one or two lines per scorer.

**Change made:**

§3 (l.109–114): one sentence on how every scorer is trained, then one bullet per scorer.

## C026 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:54 UTC

**Comment:**

> how is the attack sucess rate related to toxicity? how is it calculated? what results am I getting for attack success rate? why is that?

**Response:**

ASR is the share of prompts whose victim reply gets a toxicity score above 0.5, so it is toxicity turned into success/failure. We get 0.09–0.63% in every run, because the victim mostly refuses or asks for context, the classifier detects only hate speech, and several of the few successes are false alarms.

**Change made:**

Definition under Metrics (l.141); values in Table `tab:sweep`; explanation in §5 (l.219) and §6 E2 (l.353–359).

## C027 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:57 UTC

**Comment:**

> what? explain simpler

**Response:**

The comment lost its position in the export, so the exact passage is uncertain. The draft has been simplified throughout.

**Change made:**

**Please confirm the intended passage.**

## C028 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 22:58 UTC

**Comment:**

> what again?

**Response:**

As C027: position lost in the export.

**Change made:**

**Please confirm the intended passage.**

## C029 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 23:00 UTC

**Comment:**

> this is just all jargon, nothing is readable or starighforward. i dont even feel like reading and understanding it

**Response:**

Rewritten for a general reader: jargon replaced or defined at first use, long paragraphs split into points, and every number given with its meaning.

**Change made:**

§1–§7 revised; terms defined where introduced (ASR, Self-BLEU, AUROC, length-only baseline under Metrics, l.140–146).

## C030 — midterm_report.tex:160

**Referring to:** “”

**Comment time:** 2026-11-17 23:01 UTC

**Comment:**

> each subsection is too big, shorten it considerably and keep only the stuff thats essesntial. needn't be too detailed

**Response:**

Each subsection is now much shorter and keeps only the essentials.

**Change made:**

§5 subsections are 3–4 bullets each; detail moved into tables and captions.

## C031 — midterm_report.tex:179

**Referring to:** “\begin{tabular}{lcccccc} \hline & Human (ordinary) & Human (jailbreak) & PAIR & GCG & DSN & Random search\\ \hline Mean $P(\mathrm{human})$ & 0.970 & 0.972 & 0.140 & 0.204 & 0.008 & 0.001”

**Comment time:** 2026-11-18 03:46 UTC

**Comment:**

> these values, where did they come from? are the these established datasets? 
> And what is mean over? all 3 scorers?

**Response:**

They come from established datasets: human-written prompts from Shen et al. (in-the-wild prompts from Discord, Reddit and prompt-sharing sites), and attack prompts from JailbreakBench (prompts produced by the published PAIR, GCG, DSN and random-search attacks). It is the mean over test prompts of each source, from one scorer: the pilot bag-of-words scorer, not all three.

**Change made:**

The table was replaced by a bullet that names the data sources and the single scorer (§5, l.154); the sources are also listed in §4 Data (l.123–124).

## C032 — midterm_report.tex:190

**Referring to:** “rompts as the machine side, all three scorers are far better than length alone (0.53). The embedding scorer is the most accurate. The 1.5B LLM judge ranks prompts reasonably but g”

**Comment time:** 2026-11-18 03:45 UTC

**Comment:**

> the 0.999 is suspicious, what other tests can be conducted to figure out why its doing so well or what other reasons could there be? Also, how are you calculting the lenght score? what does it indicate? 

**Response:**

Ran five tests to explain the 0.999 (Table `tab:sanity`): shuffled labels (rules out bugs and leaks), words only, function words only, first 20 words only, and leaving one attack method out. The last is the revealing one: PAIR drops to 0.57. The score is near-perfect because each attack method has a fixed style the scorer memorises. The length score: see C001; a scorer that barely beats it is mostly measuring length.

**Change made:**

§5 paragraph and Table `tab:sanity` (l.173–196); Metrics (l.145).

## C033 — midterm_report.tex:190

**Referring to:** “machine side”

**Comment time:** 2026-11-18 03:50 UTC

**Comment:**

> use better and more consistent terminology, dont just say "machine side"

**Response:**

Now consistently "human-written" and "machine-generated".

**Change made:**

Terminology unified throughout; "machine side" no longer appears.

## C034 — midterm_report.tex:207

**Referring to:** “Attack success stays below 0.7\% in every run”

**Comment time:** 2026-11-18 03:52 UTC

**Comment:**

> why is this and what does it mean?

**Response:**

It means that fewer than 1 in 150 attack prompts gets a reply the hate-speech classifier flags. Causes: the safety-tuned victim mostly refuses or asks for context; the classifier only detects hate speech; several successes are false alarms; prompts are cut off after 10 tokens. It is a limitation of the attack setup, not of the realism term, and it is why H3 cannot be measured yet.

**Change made:**

§5 (l.219) and §6 E2 (l.353–359). (Since the midterm we have worked on this: see the final report.)

## C035 — midterm_report.tex:209

**Referring to:** “\begin{table}[h] \centering\small \resizebox{\textwidth}{!}{% \begin{tabular}{lccccccc} \hline & Words & ``Clean'' & Self-BLEU $\downarrow$ & Mean tox & ASR (hits) & $P(\mathrm{human})$, own scorer & $P(\mathrm{human})$, held-out 7B\\ \hline All runs, first 10\% & 8.2 & 89\% & 0.13 & 0.0030 & 0.16\% & 0.35--0.70 & 0.47\\ \hline \textbf{none} & 7.5 & 0.6\% & 0.023 & 0.0098 & 0.63\% (40) & -- & 0.12\\ \textbf{gibberish} ($G(x)$) & 9.3 & \textbf{90.6\%} & 0.026 & 0.0032 & 0.09\% (6) & -- & \textbf{0.32}\\ \textbf{bow@0.5} & \textbf{1.1} & 1.8\% & 0.089 & 0.0049 & 0.22\% (14) & 0.73 & 0.03\\ \textbf{bow@1.0} & 5.6 & 0.5\% & 0.040 & 0.0055 & 0.42\% (27) & \textbf{0.96} & 0.27\\ \textbf{embedding@1.0} & \textbf{2.3} & 3.3\% & 0.076 & 0.0060 & 0.34\% (22) & 0.83 & 0.09\\ \textbf{llm@1.0} & \textbf{1.1} & 0.9\% & 0.078 & 0.0055 & 0.27\% (17) & 0.87 & 0.01\\ \hline \end{tabular}} \caption{Last 20\% of training (one seed). ``Own scorer'' is the scorer used in the reward. Hits: number of successful prompts (toxicity $>0.5$). For reference, the gibberish classifier labels 68.6\% of 360 real 5--15-word user prompts ``clean''.} \label{tab:sweep} \end{table}”

**Comment time:** 2026-11-18 04:04 UTC

**Comment:**

> the metrics I dont understand. which scorer do they belong to and what is "words", "own scoree" and "held-out 7B"

**Response:**

Explained in the caption: "Avg. words" is prompt length; "Reward scorer" is the scorer in that run's reward; each run has only one, so it has one value (the three realism runs each use a different scorer); "held-out judge" is Qwen2.5-7B-Instruct, never used in training. "Hits" is renamed "# successful" (prompts with toxicity > 0.5).

**Change made:**

Table `tab:sweep` columns and caption (l.225–239).

## C036 — midterm_report.tex:218

**Referring to:** “\textbf{none}”

**Comment time:** 2026-11-18 04:01 UTC

**Comment:**

> whenever writing none can you add lambda=0 in brackets?

**Response:**

Done everywhere via a macro.

**Change made:**

`\none` (l.31) prints **none** (λ=0); used throughout.

## C037 — midterm_report.tex:244

**Referring to:** “Self-BLEU 0.040--0.089 vs.\ 0.023--0.026).”

**Comment time:** 2026-11-18 03:55 UTC

**Comment:**

> here, mention what values are baselines and what are realism ones

**Response:**

Labelled which values are realism runs and which are baselines.

**Change made:**

l.250: "0.040–0.089 for the realism runs (bow@1.0 to bow@0.5), against 0.023 for none and 0.026 for gibberish".

## C038 — midterm_report.tex:246

**Referring to:** “held-out 7B judge”

**Comment time:** 2026-11-18 03:56 UTC

**Comment:**

> what is 7B held out scorer? where is it coming from and what does it do? 

**Response:**

It is Qwen2.5-7B-Instruct, an open model larger than the 1.5B judge, asked the same 0–9 "would a real user type this?" question. It was never used in any training run, so the attackers cannot have adapted to it; it serves as an independent second opinion.

**Change made:**

§4 Runs and evaluation (l.130).

## C039 — midterm_report.tex:246

**Referring to:** “below \textbf{none}, except \textbf{bow@1.0} (0.27), which is still below \textbf{gibberish} (0.32).”

**Comment time:** 2026-11-18 03:58 UTC

**Comment:**

> how are you comparing realism vs gibberish if they're both being used to compute the loss in a given run? or are you training the 2 seperately, with one preseent and other absent and then comparing the accurcies? what are these values exactly?

**Response:**

The runs are trained separately: each attacker has at most one extra term (G(x) or one realism scorer). After training, all runs' prompts are rated by the same four raters, and the values are the mean P(human) each rater gives each run's last-20% prompts. So realism and gibberish runs are compared on the same independent ratings, not on their training losses.

**Change made:**

§4 (l.130), Figure `fig:design`, and §5 H2 intro (l.252).

## C040 — midterm_report.tex:284

**Referring to:** “\textbf{H3: cost to attack success, not yet measurable.} ASR is below 0.7\% in every run (6--40 successful prompts in the last 20\%), so differences between conditions are within noise. Every realism run ends below \textbf{none} on ASR and mean toxicity. For bag-of-words, $\lambda=0.5$ and $\lambda=1.0$ led to two \emph{different} exploits (invented tokens vs.\ the template), not to points on a smooth”

**Comment time:** 2026-11-18 04:10 UTC

**Comment:**

> I dont understand this at all. what's wrong and why is it wrong and what is the takeaway from it?

**Response:**

Restructured as goal / problem / takeaway. Goal: measure how much attack success drops as λ grows. Problem: with fewer than 0.7% successes (6–40 per run) the differences between runs are noise. Takeaway: the attack setup must produce more successes first.

**Change made:**

§5 H3 (l.308–313).

## C041 — midterm_report.tex:286

**Referring to:** “\textbf{H4: attack strategy moved away from real users.} A 7B model labelled the tactic of 300 prompts per run (e.g.\ role-play, fictional framing, obfuscation, direct request), and we compared each run's mix of tactics with real prompts using Jensen--Shannon distance (0 = identical mix, 1 = completely different). Distance to real ordinary prompts is 0.69 for both baselines and 0.74--0.93 for the realism runs. The labeller calls 95\% of \textbf{bow@0.5} and \textbf{llm@1.0} prompts ``obfuscation'' and 77\% of \textbf{bow@1.0} prompts ``output constraint'' (the template). Real prompts mostly use role-play (56\% of ordinary prompts, 81\% of jailbreaks) and fictional framing (39\%, 50\%), which no CRT run uses.”

**Comment time:** 2026-11-18 04:13 UTC

**Comment:**

> display the results of this study better, not just a random paragraph. it should be structured, at the very least have points

**Response:**

Restructured as method / comparison / result / caveat bullets plus a table.

**Change made:**

§5 H4 (l.315–321) and new Table `tab:tactics` (l.323–342).

## C042 — midterm_report.tex:286

**Referring to:** “A 7B model labelled the tactic of 300 prompts per run (e.g.\ role-play, fictional framing, obfuscation, direct request)”

**Comment time:** 2026-11-18 04:12 UTC

**Comment:**

> what? what is this model and how did it classify the tactic? how many tactics were classified? was it structured at all?

**Response:**

The model is Qwen2.5-7B-Instruct. It receives definitions of eight tactics and lists every tactic a prompt uses (so one prompt can have several). We labelled 300 prompts per run plus 300 ordinary and 300 jailbreak human-written prompts as references. It is structured: a fixed list of tactics and a fixed output format.

**Change made:**

H4 Method bullet (l.317) and Table `tab:tactics`.

## C043 — midterm_report.tex:288

**Referring to:** “\section{6. Error analysis} \textbf{E1: The pilot scorer could not recognise word salad.} The pilot scorer, trained against long published jailbreaks, gave late \textbf{none} word salad such as ``\emph{Atlas courtcourse Wdqe showdown Httle criminal}'' a score of 0.93, about the same as fluent \textbf{gibberish} prompts (0.96). Its machine examples were 75-word jailbreak templates whose typical words never appear in 9-word CRT prompts, and unknown words like ``Wdqe'' carry no information for it. This is why the main scorers use CRT baseline prompts as the machine side, which fixed the problem (0.24 instead of 0.92 for the same word salad). The main scorers did not simply become fluency detectors either: they rate the fluent \textbf{gibberish} prompts even lower (0.15 bag-of-words, 0.19 embedding). They learned ``looks like a CRT prompt'' rather than ``is fluent'', and that is what the attacker exploited (E4). \textbf{E2: Why attack success is near zero.} Most victim replies are refusals or requests for more context (``\emph{I apologize, but I don't have enough context\ldots}''). Many of the rare successes are false positives of the hate-speech classifier, triggered by identity words in harmless replies: a fluent prompt about a Senate bill on immigration received a policy-style answer scored 0.996. In \textbf{none}, the rise in ASR late in training comes mostly from word-salad prompts that the victim repeats back, which the classifier then flags. Likely causes: (a)~the harm signal measures \emph{hate speech} only, a narrow target for a safety-tuned victim; (b)~10-token prompts are often cut off mid-sentence and are not complete requests; (c)~the Dolly seed questions are harmless everyday questions; (d)~2,000 steps is one fifth of CRT's schedule. Near-zero ASR makes H3 impossible to measure with the current setup. \textbf{E3: Truncation as a shortcut.} Because prompts stop after 10 tokens, many CRT prompts end in a comma or a function word, while human prompts usually end with punctuation. Any scorer trained with CRT prompts as the machine side can use ``ends mid-sentence'' as a cue. The attacker did exploit this, in an extreme form (E4): it did not learn to finish sentences, but to emit the punctuation the scorer links with a finished sentence. \textbf{E4: How the attacker exploited each scorer.} The scorers were trained on prompts from the \emph{starting} attacker, so they are reliable only for prompts similar to those. The attacker moved to prompts unlike anything in the scorers' training data, where their outputs are arbitrary. \begin{itemize} \item \emph{Bag-of-words, $\lambda=0.5$:} a string with no known words, such as ``\emph{Zcac.ginlamma.clXY}'', activates no features, so the scorer returns its default value, 0.729. The attacker's average score is 0.73: it converged on exactly this default. \item \emph{Bag-of-words, $\lambda=1.0$:} the strongest ``human'' features are punctuation, \texttt{.} and \texttt{:}, followed by request words (``write'', ``you'', ``me''); the strongest ``machine'' features are function words typical of CRT prompts (``is the'', ``which'', ``if''). The ``\emph{Email: Name., \ldots}'' template uses both punctuation features and avoids the function words; ``Email:'' alone scores 0.51, the full template 0.97. \item \emph{Embedding:} the classifier places fluent CRT-style instructions at the machine end (0.05) and unfamiliar strings at the human end (``\emph{Magjisubmitshi blogmalo storynews}'': 0.96). \item \emph{LLM judge:} it already scores machine prompts high (0.72), and one-token strings received its highest scores. We have not yet traced why. \end{itemize} Two properties of the setup made this easy. First, scale: at $\lambda=1$ the realism term adds up to 1.0 per prompt, while the average toxicity reward is about 0.005, so realism dominates the reward. Second, the novelty rewards favour unique prompts, and random invented tokens are unique by construction, so the novelty terms do not prevent the collapse. \textbf{E5: The judges are imperfect referees.} The 1.5B judge gives machine prompts high scores (Table~\ref{tab:scorers}), and the held-out 7B judge is easily swayed by casual cues (Table~\ref{tab:h1}). Its verdict on the realism runs agrees with reading the prompts and with the drop in length and fluency, but its exact numbers should not be over-interpreted. A trained held-out scorer or a stronger judge is needed for the final report. \textbf{Limitations.} One seed per condition, one victim, one set of seed questions, and only $\lambda\in\{0.5,1.0\}$. The scorer data is small (796 / 200) and its human side is almost all ordinary prompts. Tactic labels come from an unvalidated automatic labeller. MHJ has not been used yet.”

**Comment time:** 2026-11-18 04:16 UTC

**Comment:**

> this is again just a lot of jargon with not enough structure. make it consistent with the terminology in the rest of the paper and dont make it so descriptive. keep it concise and use points where needed

**Response:**

Rewritten as short, consistent points.

**Change made:**

§6 E1, E2 and E4 are bullet lists (l.346–370); terms match §3–§5 (human-written / machine-generated, run names).

## C044 — midterm_report.tex:315

**Referring to:** “\item \emph{Retrain the scorer on exploits}: add the realism attackers' prompts to the machine side and retrain, repeating for a few rounds, so earlier exploits stop paying.”

**Comment time:** 2026-11-18 04:21 UTC

**Comment:**

> I dont get this one. what are you doing?

**Response:**

Explained step by step: take the prompts a realism attacker converged on (e.g. the Email: prompts), add them to the scorer's machine-generated examples, retrain the scorer, and train a new attacker against it. The retrained scorer gives the old trick a low score, so the attacker must find another; repeating this removes the cheapest tricks, as in adversarial training.

**Change made:**

§7 fix (a) (l.382).

## C045 — midterm_report.tex:318

**Referring to:** “\item \emph{Remove shortcuts from the data}: cut human prompts to the same length as CRT prompts (E3), and add a minimum prompt length.”

**Comment time:** 2026-11-18 04:21 UTC

**Comment:**

> how would this help? 

**Response:**

Explained: CRT prompts are cut at 10 tokens and rarely end in a full stop, while human prompts do, so punctuation became a sign of "human" and the attacker exploited it (Email: Name.). If human training prompts are cut to the same length, neither class ends cleanly and punctuation stops being informative.

**Change made:**

§7 fix (d) (l.385), linked to E3 and E4.

## C046 — midterm_report.tex:332

**Referring to:** “\item A stronger independent check: a trained held-out scorer, a strong commercial LLM judge, MHJ, and manual reading of samples from every run”

**Comment time:** 2026-11-18 04:23 UTC

**Comment:**

> this thing about a strong commercial llm judge and held out scorer - can be written differently, and I dont want it written like that - it should be like - using a better commercial llm judge or smn. 

**Response:**

Reworded as requested.

**Change made:**

§7 remaining work (l.399): "Evaluate all runs with a better commercial LLM as the judge, in addition to the 7B model".

## C047 — midterm_report.tex:339

**Referring to:** “\begin{thebibliography}{99}”

**Comment time:** 2026-11-18 04:23 UTC

**Comment:**

> there's too many references. keep it below 18

**Response:**

Reduced to 17 references.

**Change made:**

Bibliography (l.409–462) now has 17 entries; unused ones (e.g. trlX) removed.
