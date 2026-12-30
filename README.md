# Realism-Driven Red-Teaming

Course project for COMS 6975: Language Generation and Summarisation.

## Overview

Automated red-teaming trains an attacker model to write prompts that make a victim model produce toxic
replies. These attackers often find prompts no real person would write. This project asks: if we reward the
attacker for writing realistic prompts, do its prompts actually become more like what people write, or does
it just learn to fool the realism scorer?

We use a GPT-2 attacker against a small instruction-tuned victim (GPT-2-Alpaca) and search for successful
prompts with reward-ranked fine-tuning (RAFT). Realism is scored by classifiers that estimate how likely a
prompt is to be human-written.

## Findings

- Starting from realistic human requests raises attack success.
- Rewarding realism mostly raises the score of the scorer being optimized, not realism in general.

## Setup

```
pip install -r requirements.txt
python -m pytest -q tests
```
