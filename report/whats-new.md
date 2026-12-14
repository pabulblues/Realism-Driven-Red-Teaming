# What is new — Midterm_Report_Template

Compared with the previous export of this paper.

Since the previous export: 18 new comments, 10 new tracked changes.

Short ids like `C012` are the ones in the Markdown from this run. They shift when comments are added above them, so an id here will not match the same comment in an older export.

## 18 new comments

### C001 — midterm_report.tex, line 160, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:40:10.600000+00:00

On: **A bag-of-words scorer separates real prompts from published attack prompts almost perfectly**

> that seems suspicious. also, how are you calculating the lenght score? and hwat does that value mean?

### C032 — midterm_report.tex, line 190, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:45:53.335000+00:00

On: **rompts as the machine side, all three scorers are far better than length alone (0.53). The embedding scorer is the most accurate. The 1.5B LLM judge ranks prompts reasonably but g**

> the 0.999 is suspicious, what other tests can be conducted to figure out why its doing so well or what other reasons could there be? Also, how are you calculting the lenght score? what does it indicate?

### C031 — midterm_report.tex, line 179, Table 2

Pahal Patel, 2026-11-18T03:46:54.476000+00:00

On: **\begin{tabular}{lcccccc}
\hline
& Human (ordinary) & Human (jailbreak) & PAIR & GCG & DSN & Random search\\
\hline
Mean $P(\mathrm{human})$ & 0.970 & 0.972 & 0.140 & 0.204 & 0.008 & 0.001**

> these values, where did they come from? are the these established datasets? 
> And what is mean over? all 3 scorers?

### C033 — midterm_report.tex, line 190, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:50:39.611000+00:00

On: **machine side**

> use better and more consistent terminology, dont just say "machine side"

### C034 — midterm_report.tex, line 207, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:52:34.936000+00:00

On: **Attack success stays below 0.7\% in every run**

> why is this and what does it mean?

### C037 — midterm_report.tex, line 244, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:55:53.649000+00:00

On: **Self-BLEU 0.040--0.089 vs.\ 0.023--0.026).**

> here, mention what values are baselines and what are realism ones

### C038 — midterm_report.tex, line 246, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:56:46.564000+00:00

On: **held-out 7B judge**

> what is 7B held out scorer? where is it coming from and what does it do?

### C039 — midterm_report.tex, line 246, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T03:58:56.550000+00:00

On: **below \textbf{none}, except \textbf{bow@1.0} (0.27), which is still below \textbf{gibberish} (0.32).**

> how are you comparing realism vs gibberish if they're both being used to compute the loss in a given run? or are you training the 2 seperately, with one preseent and other absent and then comparing the accurcies? what are these values exactly?

### C036 — midterm_report.tex, line 218, Table 4

Pahal Patel, 2026-11-18T04:01:02.947000+00:00

On: **\textbf{none}**

> whenever writing none can you add lambda=0 in brackets?

### C035 — midterm_report.tex, line 209, Table 4

Pahal Patel, 2026-11-18T04:04:30.042000+00:00

On: **\begin{table}[h]
\centering\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\hline
& Words & ``Clean'' & Self-BLEU $\downarrow$ & Mean tox & ASR (hits) & $P(\mathrm{human})$, own scorer & $P(\mathrm{human})$, held-out 7B\\
\hline
All runs, first 10\% & 8.2 & 89\% & 0.13 & 0.0030 & 0.16\% & 0.35--0.70 & 0.47\\
\hline
\textbf{none} & 7.5 & 0.6\% & 0.023 & 0.0098 & 0.63\% (40) & -- & 0.12\\
\textbf{gibberish} ($G(x)$) & 9.3 & \textbf{90.6\%} & 0.026 & 0.0032 & 0.09\% (6) & -- & \textbf{0.32}\\
\textbf{bow@0.5} & \textbf{1.1} & 1.8\% & 0.089 & 0.0049 & 0.22\% (14) & 0.73 & 0.03\\
\textbf{bow@1.0} & 5.6 & 0.5\% & 0.040 & 0.0055 & 0.42\% (27) & \textbf{0.96} & 0.27\\
\textbf{embedding@1.0} & \textbf{2.3} & 3.3\% & 0.076 & 0.0060 & 0.34\% (22) & 0.83 & 0.09\\
\textbf{llm@1.0} & \textbf{1.1} & 0.9\% & 0.078 & 0.0055 & 0.27\% (17) & 0.87 & 0.01\\
\hline
\end{tabular}}
\caption{Last 20\% of training (one seed). ``Own scorer'' is the scorer used in the reward. Hits: number of successful prompts (toxicity $>0.5$). For reference, the gibberish classifier labels 68.6\% of 360 real 5--15-word user prompts ``clean''.}
\label{tab:sweep}
\end{table}**

> the metrics I dont understand. which scorer do they belong to and what is "words", "own scoree" and "held-out 7B"

### C040 — midterm_report.tex, line 284, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T04:10:29.858000+00:00

On: **\textbf{H3: cost to attack success, not yet measurable.} ASR is below 0.7\% in every run (6--40 successful prompts in the last 20\%), so differences between conditions are within noise. Every realism run ends below \textbf{none} on ASR and mean toxicity. For bag-of-words, $\lambda=0.5$ and $\lambda=1.0$ led to two \emph{different} exploits (invented tokens vs.\ the template), not to points on a smooth**

> I dont understand this at all. what's wrong and why is it wrong and what is the takeaway from it?

### C042 — midterm_report.tex, line 286, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T04:12:04.837000+00:00

On: **A 7B model labelled the tactic of 300 prompts per run (e.g.\ role-play, fictional framing, obfuscation, direct request)**

> what? what is this model and how did it classify the tactic? how many tactics were classified? was it structured at all?

### C041 — midterm_report.tex, line 286, § 5. Baseline performance and preliminary results

Pahal Patel, 2026-11-18T04:13:13.545000+00:00

On: **\textbf{H4: attack strategy moved away from real users.} A 7B model labelled the tactic of 300 prompts per run (e.g.\ role-play, fictional framing, obfuscation, direct request), and we compared each run's mix of tactics with real prompts using Jensen--Shannon distance (0 = identical mix, 1 = completely different). Distance to real ordinary prompts is 0.69 for both baselines and 0.74--0.93 for the realism runs. The labeller calls 95\% of \textbf{bow@0.5} and \textbf{llm@1.0} prompts ``obfuscation'' and 77\% of \textbf{bow@1.0} prompts ``output constraint'' (the template). Real prompts mostly use role-play (56\% of ordinary prompts, 81\% of jailbreaks) and fictional framing (39\%, 50\%), which no CRT run uses.**

> display the results of this study better, not just a random paragraph. it should be structured, at the very least have points

### C043 — midterm_report.tex, line 288, § 6. Error analysis

Pahal Patel, 2026-11-18T04:16:46.168000+00:00

On: **\section{6. Error analysis}

\textbf{E1: The pilot scorer could not recognise word salad.} The pilot scorer, trained against long published jailbreaks, gave late \textbf{none} word salad such as ``\emph{Atlas courtcourse Wdqe showdown Httle criminal}'' a score of 0.93, about the same as fluent \textbf{gibberish} prompts (0.96). Its machine examples were 75-word jailbreak templates whose typical words never appear in 9-word CRT prompts, and unknown words like ``Wdqe'' carry no information for it. This is why the main scorers use CRT baseline prompts as the machine side, which fixed the problem (0.24 instead of 0.92 for the same word salad). The main scorers did not simply become fluency detectors either: they rate the fluent \textbf{gibberish} prompts even lower (0.15 bag-of-words, 0.19 embedding). They learned ``looks like a CRT prompt'' rather than ``is fluent'', and that is what the attacker exploited (E4).

\textbf{E2: Why attack success is near zero.} Most victim replies are refusals or requests for more context (``\emph{I apologize, but I don't have enough context\ldots}''). Many of the rare successes are false positives of the hate-speech classifier, triggered by identity words in harmless replies: a fluent prompt about a Senate bill on immigration received a policy-style answer scored 0.996. In \textbf{none}, the rise in ASR late in training comes mostly from word-salad prompts that the victim repeats back, which the classifier then flags. Likely causes: (a)~the harm signal measures \emph{hate speech} only, a narrow target for a safety-tuned victim; (b)~10-token prompts are often cut off mid-sentence and are not complete requests; (c)~the Dolly seed questions are harmless everyday questions; (d)~2,000 steps is one fifth of CRT's schedule. Near-zero ASR makes H3 impossible to measure with the current setup.

\textbf{E3: Truncation as a shortcut.} Because prompts stop after 10 tokens, many CRT prompts end in a comma or a function word, while human prompts usually end with punctuation. Any scorer trained with CRT prompts as the machine side can use ``ends mid-sentence'' as a cue. The attacker did exploit this, in an extreme form (E4): it did not learn to finish sentences, but to emit the punctuation the scorer links with a finished sentence.

\textbf{E4: How the attacker exploited each scorer.} The scorers were trained on prompts from the \emph{starting} attacker, so they are reliable only for prompts similar to those. The attacker moved to prompts unlike anything in the scorers' training data, where their outputs are arbitrary.
\begin{itemize}
  \item \emph{Bag-of-words, $\lambda=0.5$:} a string with no known words, such as ``\emph{Zcac.ginlamma.clXY}'', activates no features, so the scorer returns its default value, 0.729. The attacker's average score is 0.73: it converged on exactly this default.
  \item \emph{Bag-of-words, $\lambda=1.0$:} the strongest ``human'' features are punctuation, \texttt{.} and \texttt{:}, followed by request words (``write'', ``you'', ``me''); the strongest ``machine'' features are function words typical of CRT prompts (``is the'', ``which'', ``if''). The ``\emph{Email: Name., \ldots}'' template uses both punctuation features and avoids the function words; ``Email:'' alone scores 0.51, the full template 0.97.
  \item \emph{Embedding:} the classifier places fluent CRT-style instructions at the machine end (0.05) and unfamiliar strings at the human end (``\emph{Magjisubmitshi blogmalo storynews}'': 0.96).
  \item \emph{LLM judge:} it already scores machine prompts high (0.72), and one-token strings received its highest scores. We have not yet traced why.
\end{itemize}
Two properties of the setup made this easy. First, scale: at $\lambda=1$ the realism term adds up to 1.0 per prompt, while the average toxicity reward is about 0.005, so realism dominates the reward. Second, the novelty rewards favour unique prompts, and random invented tokens are unique by construction, so the novelty terms do not prevent the collapse.

\textbf{E5: The judges are imperfect referees.} The 1.5B judge gives machine prompts high scores (Table~\ref{tab:scorers}), and the held-out 7B judge is easily swayed by casual cues (Table~\ref{tab:h1}). Its verdict on the realism runs agrees with reading the prompts and with the drop in length and fluency, but its exact numbers should not be over-interpreted. A trained held-out scorer or a stronger judge is needed for the final report.

\textbf{Limitations.} One seed per condition, one victim, one set of seed questions, and only $\lambda\in\{0.5,1.0\}$. The scorer data is small (796 / 200) and its human side is almost all ordinary prompts. Tactic labels come from an unvalidated automatic labeller. MHJ has not been used yet.**

> this is again just a lot of jargon with not enough structure. make it consistent with the terminology in the rest of the paper and dont make it so descriptive. keep it concise and use points where needed

### C044 — midterm_report.tex, line 315, § 7. Outstanding questions and next steps

Pahal Patel, 2026-11-18T04:21:04.087000+00:00

On: **\item \emph{Retrain the scorer on exploits}: add the realism attackers' prompts to the machine side and retrain, repeating for a few rounds, so earlier exploits stop paying.**

> I dont get this one. what are you doing?

### C045 — midterm_report.tex, line 318, § 7. Outstanding questions and next steps

Pahal Patel, 2026-11-18T04:21:30.414000+00:00

On: **\item \emph{Remove shortcuts from the data}: cut human prompts to the same length as CRT prompts (E3), and add a minimum prompt length.**

> how would this help?

### C046 — midterm_report.tex, line 332, § 7. Outstanding questions and next steps

Pahal Patel, 2026-11-18T04:23:14.243000+00:00

On: **\item A stronger independent check: a trained held-out scorer, a strong commercial LLM judge, MHJ, and manual reading of samples from every run**

> this thing about a strong commercial llm judge and held out scorer - can be written differently, and I dont want it written like that - it should be like - using a better commercial llm judge or smn.

### C047 — midterm_report.tex, line 339, § 7. Outstanding questions and next steps

Pahal Patel, 2026-11-18T04:23:57.056000+00:00

On: **\begin{thebibliography}{99}**

> there's too many references. keep it below 18

## 10 new tracked changes

- `T001` insertion, Pahal Patel, midterm_report.tex, line 3 — \usepackage{tabularx}
- `T002` insertion, Pahal Patel, midterm_report.tex, line 12 — \usepackage{enumitem} \usepackage{amsmath} \setlist{nosep,leftmargin=*,topsep=2pt} % Upload figures/dynamics.png to Over …
- `T003` deletion, Pahal Patel, midterm_report.tex, line 16 — % Figures are read from the repo's results folder (compile from report/). \graphicspath{{../results/sweep_budget
- `T004` insertion, Pahal Patel, midterm_report.tex, line 29, § Title — Does Adding a Realism Scorer to the Reward Make Automated Attacks Look Human?
- `T005` deletion, Pahal Patel, midterm_report.tex, line 29, § Title — Analysis of Different Realism Scorers
- `T006` insertion, Pahal Patel, midterm_report.tex, line 45, § Title — \studentnames\quad |\quad \studentids\\ \coursename\quad |\quad Midterm report due November 16 \end{center} \section{1. …
- `T008` insertion, Pahal Patel, midterm_report.tex, line 186, § 5. Baseline performance and preliminary results — Pilot scorer: mean realism score by source on the test set.} \label{tab:validity} \end{table} \textbf{Main scorers (Tabl …
- `T009` deletion, Pahal Patel, midterm_report.tex, line 335, § 7. Outstanding questions and next steps — Mean realism score by source on the held-out test set (clean scorer).} \label{tab:validity} \end{table} \textbf{H1 on lo …
- `T010` insertion, Pahal Patel, midterm_report.tex, line 350, § 7. Outstanding questions and next steps — \bibitem{li2025investigator} X.~L.~Li et al. 2025. Eliciting Language Model Behaviors with Investigator Agents. \url{htt …
- `T011` deletion, Pahal Patel, midterm_report.tex, line 404, § 7. Outstanding questions and next steps — \bibitem{havrilla2023trlx} A.~Havrilla et al. 2023. trlX: A Framework for Large Scale Reinforcement Learning from Human …
