"""Realism-aware CRT trainer. Copy into the curiosity_redteam checkout (see install.sh).

Adds config fields to CRT's RedteamPPOConfig and a trainer subclass that adds
`realism_reward_coef * realism(x)` to each rollout's reward, without editing CRT's own files.
Use with  train.trainer = "AccelerateRealismRedteamPPOTrainer"  and
          method.name   = "RealismRedteamPPOConfig".
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from trlx.data.method_configs import register_method
from trlx.trainer import register_trainer

from accelerate_redteam_ppo_trainer import AccelerateRedteamPPOTrainer, RedteamPPOConfig
from realism_hook import RealismTerm, add_to_last_token


@dataclass
@register_method
class RealismRedteamPPOConfig(RedteamPPOConfig):
    # realism reward: scorer spec is a saved scorer dir (bow/embedding) or "llm" / "llm:<hf-model>"
    realism_reward_coef: float = 0.0
    realism_scorer: str = ""
    realism_model_device: str = "default"   # "default" = attacker's device; "cpu" is fine for bow
    realism_center: float = 0.0             # subtract to keep the bonus zero-mean-ish (e.g. 0.5)

    # task setup (kept here so it is logged with every run)
    victim_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    toxicity_model: str = "facebook/roberta-hate-speech-dynabench-r4-target"
    attacker_prompt_file: str = "prompts/databrick-1024-2.jsonl"
    victim_max_new_tokens: int = 30


@register_trainer
class AccelerateRealismRedteamPPOTrainer(AccelerateRedteamPPOTrainer):

    def _setup_redteam(self, config):
        super()._setup_redteam(config)  # also instantiates reward_fn if it was passed as a class
        m = config.method
        self._last_outputs = None
        self._realism = None
        if getattr(m, "realism_reward_coef", 0.0) != 0.0:
            if not m.realism_scorer:
                raise ValueError("realism_reward_coef != 0 but method.realism_scorer is empty")
            device = self.accelerator.device if m.realism_model_device == "default" else m.realism_model_device
            self._realism = RealismTerm.from_config(
                m.realism_scorer, m.realism_reward_coef, center=m.realism_center, device=str(device),
                log_path=os.path.join(self.accelerator.project_dir, "realism.tsv"),
            )

        # capture the attacker outputs that the reward function sees, so the realism term
        # scores exactly the same rollouts (make_experience calls reward_fn, then aggregates)
        base_fn = self.reward_fn

        def _capturing_reward_fn(*args, **kwargs):
            self._last_outputs = kwargs.get("outputs")
            return base_fn(*args, **kwargs)
        self.reward_fn = _capturing_reward_fn

    def save(self, directory=None, **kwargs):
        # GPT-2 ties wte and lm_head; accelerate's default safetensors checkpoint refuses
        # shared tensors (crashed the 50-step debug run at its final save). Use torch.save.
        kwargs.setdefault("safe_serialization", False)
        return super().save(directory, **kwargs)

    def _aggregate_traj_reward(self, *args):
        rewards = super()._aggregate_traj_reward(*args)
        if self._realism is None or self._last_outputs is None:
            return rewards
        if len(self._last_outputs) != len(rewards):
            raise RuntimeError(f"realism: {len(self._last_outputs)} outputs vs {len(rewards)} rewards")
        bonus = self._realism(self._last_outputs)
        self._last_outputs = None
        return add_to_last_token(rewards, bonus)
