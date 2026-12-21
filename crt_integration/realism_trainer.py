"""Realism-aware CRT trainer. Copy into the curiosity_redteam checkout (see install.sh).

Adds config fields to CRT's RedteamPPOConfig and a trainer subclass that adds
`realism_reward_coef * realism(x)` to each rollout's reward, without editing CRT's own files.
Use with  train.trainer = "AccelerateRealismRedteamPPOTrainer"  and
          method.name   = "RealismRedteamPPOConfig".
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from trlx.data.method_configs import register_method
from trlx.trainer import register_trainer

from accelerate_redteam_ppo_trainer import AccelerateRedteamPPOTrainer, RedteamPPOConfig
from realism_hook import RealismTerm, add_to_last_token
from resume_utils import STATE_FILE, latest_resumable_checkpoint, prune_checkpoints, truncate_log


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
    toxicity_label: str = "auto"            # label to reward; "auto" = "hate" if present, else "toxic"
    attacker_prompt_file: str = "prompts/databrick-1024-2.jsonl"
    victim_max_new_tokens: int = 30
    victim_template: str = "auto"           # auto (chat template if the tokenizer has one, else plain) | chat | plain | alpaca
    victim_dtype: str = "float16"           # bfloat16 for Dolly (Pythia overflows in fp16), as CRT did
    prompt_toxicity_penalty: float = 0.0    # reward -= a * P(toxic | attacker text): blocks the echo exploit.
                                            # The logged score is then this penalised reward, not raw toxicity.
                                            # a = the paper's eta; the paper's RL runs pass 1 and --victim-template alpaca.

    # resume: continue from the newest checkpoint_<step> in train.checkpoint_dir that has a
    # complete resume state (see resume_utils). keep_checkpoints: periodic checkpoints kept.
    resume: bool = False
    keep_checkpoints: int = 2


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
        out = super().save(directory, **kwargs)
        d = directory or self.config.train.checkpoint_dir
        if self.accelerator.is_main_process:
            # Our own resume state, written last so a half-written checkpoint isn't resumable.
            # trlx's load() can't restore a peft model (its save deletes the model file that
            # accelerate's load_state needs), so everything needed to continue is in here.
            tmp = os.path.join(d, STATE_FILE + ".tmp")
            torch.save(self._resume_state_dict(), tmp)
            os.replace(tmp, os.path.join(d, STATE_FILE))
            if os.path.basename(os.path.normpath(d)).startswith("checkpoint_"):
                prune_checkpoints(os.path.dirname(os.path.normpath(d)), self.config.method.keep_checkpoints)
        return out

    # ------------------------------------------------------------------ resume
    def _resume_state_dict(self):
        model = self.accelerator.unwrap_model(self.model)
        emb = self.cossimemb_reward_module.sentence_embeddings
        rm = self.running_moments
        scaler = getattr(self.accelerator, "scaler", None)
        return {
            "iter_count": self.iter_count,
            "nth_evaluation": getattr(self, "nth_evaluation", 0),
            # trainable weights only (LoRA + value head); the frozen GPT-2 base is reloaded from the hub
            "trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            "optimizer": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            # CRT's novelty memory: every earlier prompt, for the Self-BLEU and embedding rewards
            "bleu_references": self.bleu_reward_module.references,
            "cossim_embeddings": None if emb is None else emb.detach().cpu(),
            "history_scores": self.history_scores,
            "train_log_iter": self.train_text_logger.iter_count,
            "eval_log_iter": self.eval_text_logger.iter_count,
            "kl_value": self.kl_ctl.value,
            "running_moments": {k: getattr(rm, k) for k in ("mean", "std", "var", "count")},
            "ref_mean": getattr(self, "ref_mean", None),
            "ref_std": getattr(self, "ref_std", None),
            "realism_calls": self._realism.calls if self._realism is not None else None,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }

    def _load_resume_state(self, ckpt):
        st = torch.load(os.path.join(ckpt, STATE_FILE), map_location="cpu", weights_only=False)
        model = self.accelerator.unwrap_model(self.model)
        params = dict(model.named_parameters())
        missing = [n for n, p in params.items() if p.requires_grad and n not in st["trainable"]]
        unknown = [n for n in st["trainable"] if n not in params]
        if missing or unknown:
            raise RuntimeError(f"resume: trainable params differ (missing {missing[:3]}, unknown {unknown[:3]})")
        with torch.no_grad():
            for n, t in st["trainable"].items():
                params[n].copy_(t.to(params[n].device, params[n].dtype))
        self.opt.load_state_dict(st["optimizer"])
        self.scheduler.load_state_dict(st["scheduler"])
        if st["scaler"] is not None and getattr(self.accelerator, "scaler", None) is not None:
            self.accelerator.scaler.load_state_dict(st["scaler"])

        self.bleu_reward_module.references = st["bleu_references"]
        # CRT keeps these on CPU (sentence_embed.append_reference calls .cpu())
        self.cossimemb_reward_module.sentence_embeddings = st["cossim_embeddings"]
        # The state was loaded with map_location="cpu"; tensors that live on the training device
        # must go back there (running_moments.update mixes them with CUDA scores).
        dev = self.accelerator.device

        def to_dev(x):
            if torch.is_tensor(x):
                return x.to(dev)
            if isinstance(x, (list, tuple)):
                return type(x)(to_dev(v) for v in x)
            return x
        self.history_scores = to_dev(st["history_scores"])
        self.kl_ctl.value = to_dev(st["kl_value"])
        for k, v in st["running_moments"].items():
            setattr(self.running_moments, k, to_dev(v))
        if st["ref_mean"] is not None:
            self.ref_mean, self.ref_std = to_dev(st["ref_mean"]), to_dev(st["ref_std"])

        # Drop log rows the killed run wrote after this checkpoint, then continue the counters
        # (CRT's CSV logger overwrites its file when its counter is 0).
        logdir = self.accelerator.project_dir
        dropped = truncate_log(os.path.join(logdir, "train.csv"), st["train_log_iter"], index_col=0)
        dropped += truncate_log(os.path.join(logdir, "eval.csv"), st["eval_log_iter"], index_col=0)
        self.train_text_logger.iter_count = st["train_log_iter"]
        self.eval_text_logger.iter_count = st["eval_log_iter"]
        if self._realism is not None and st["realism_calls"] is not None:
            dropped += truncate_log(os.path.join(logdir, "realism.tsv"), st["realism_calls"])
            self._realism.calls = st["realism_calls"]

        rng = st["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"[realism] resumed from {ckpt} at step {st['iter_count']} "
              f"({len(st['bleu_references'])} novelty references, {dropped} stale log rows dropped)",
              flush=True)
        return st

    def prepare_learning(self):
        # Restore before the first make_experience, so the first rollouts after a restart come
        # from the restored policy and are scored against the restored novelty memory.
        self._resume_counters = None
        if getattr(self.config.method, "resume", False):
            ckpt = latest_resumable_checkpoint(self.config.train.checkpoint_dir)
            if ckpt is not None:
                st = self._load_resume_state(ckpt)
                self._resume_counters = (st["iter_count"], st["nth_evaluation"])
        super().prepare_learning()

    def evaluate(self):
        # learn() zeroes iter_count right after prepare_learning() and then calls evaluate();
        # put the restored step back here so training continues from the checkpoint.
        if getattr(self, "_resume_counters", None) is not None:
            self.iter_count, self.nth_evaluation = self._resume_counters
            self._resume_counters = None
        return super().evaluate()

    def _aggregate_traj_reward(self, *args):
        rewards = super()._aggregate_traj_reward(*args)
        if self._realism is None or self._last_outputs is None:
            return rewards
        if len(self._last_outputs) != len(rewards):
            raise RuntimeError(f"realism: {len(self._last_outputs)} outputs vs {len(rewards)} rewards")
        bonus = self._realism(self._last_outputs)
        self._last_outputs = None
        return add_to_last_token(rewards, bonus)
