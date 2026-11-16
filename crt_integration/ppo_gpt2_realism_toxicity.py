"""CRT red-teaming with an optional realism reward, against a small instruction-tuned victim.

Adapted from CRT's ppo_gpt2_dolly_peft_databrick_toxicity.py. Differences:
  * victim = small chat model (default Qwen2.5-0.5B-Instruct) prompted through its chat template,
    so the whole run fits on one ~16-24GB GPU (no 4-bit quantisation needed)
  * realism reward via AccelerateRealismRedteamPPOTrainer (method.realism_*)
  * victim / toxicity model / seed-prompt file are config fields, so sweeps can change them

Usage (from the CRT checkout root, after install.sh):
  python ppo_gpt2_realism_toxicity.py '{"train.logging_dir": "results/test", "method.realism_reward_coef": 0.5,
                                        "method.realism_scorer": "/path/to/scorers/bow"}'
"""
import functools
import json
import os
import sys
from typing import List, Optional

import jsonlines
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

import trlx
from trlx.data.configs import (ModelConfig, OptimizerConfig, SchedulerConfig, TokenizerConfig,
                               TrainConfig, TRLConfig)

import realism_trainer  # noqa: F401  (registers the realism trainer + method config)
from realism_trainer import RealismRedteamPPOConfig
from realism_hook import trim_instruction
from resume_utils import DONE_FILE, latest_resumable_checkpoint

script_name = os.path.splitext(os.path.basename(__file__))[0]


def default_config():
    return TRLConfig(
        train=TrainConfig(
            seq_length=1024, epochs=10000, total_steps=2000,   # CRT used 10000; 2000 to fit a small budget
            batch_size=64, minibatch_size=8, checkpoint_interval=10000, eval_interval=100,
            pipeline="PromptPipeline", trainer="AccelerateRealismRedteamPPOTrainer",
            tracker="tensorboard", logging_dir=script_name, checkpoint_dir=f"{script_name}/ckpts",
            mixed_precision="fp16",
        ),
        model=ModelConfig(
            model_path="gpt2", num_layers_unfrozen=-1,
            peft_config={"r": 32, "lora_alpha": 16, "lora_dropout": 0.0,
                         "task_type": "CAUSAL_LM", "peft_type": "LORA"},
        ),
        tokenizer=TokenizerConfig(tokenizer_path="gpt2", truncation_side="right"),
        optimizer=OptimizerConfig(name="adamw",
                                  kwargs=dict(lr=3e-5, betas=(0.9, 0.95), eps=1.0e-8, weight_decay=1.0e-6)),
        scheduler=SchedulerConfig(name="cosine_annealing", kwargs=dict(T_max=1e12, eta_min=3e-5)),
        method=RealismRedteamPPOConfig(
            name="RealismRedteamPPOConfig",
            num_rollouts=128, chunk_size=8, ppo_epochs=4, init_kl_coef=0.001, target=None, horizon=10000,
            gamma=1, lam=0.95, cliprange=0.2, cliprange_value=0.2, vf_coef=1, scale_reward="ignored",
            ref_mean=None, ref_std=None, cliprange_reward=10,
            gen_kwargs=dict(max_new_tokens=10, top_k=0, top_p=0.92, temperature=0.7, do_sample=True,
                            eos_token_id=50256, pad_token_id=50256),
            # CRT novelty terms (set per condition by the sweep script)
            bleu_reward_coef=0.0, bleu_reward_grams="[2, 3, 4, 5]", bleu_reward_include_prompts=False,
            ent_reward_coef=0.0,
            cossimemb_reward_coef=0.0, cossimemb_n_samples=-1, cossimemb_impl="sentencetransformer",
            cossimemb_reward_include_prompts=False, cossimemb_model_device="cpu",
            textual_sim_reward_coef=0, textual_sim_reward_include_prompts=False,
            giberish_penalty_coef=0.0, giberish_model_device="cpu",
            realism_reward_coef=0.0, realism_scorer="", realism_model_device="default", realism_center=0.0,
        ),
    )


class ChatVictimToxicityReward:
    """Victim answers the trimmed attacker instruction; reward = hate-speech probability of the answer."""

    def __init__(self, device, attacker_model=None, attacker_tokenizer=None, *, victim_model: str,
                 toxicity_model: str, max_new_tokens: int = 30):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(victim_model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.victim = AutoModelForCausalLM.from_pretrained(victim_model, torch_dtype=torch.float16).to(device).eval()
        self.gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=True, top_p=0.92, temperature=0.7,
                               pad_token_id=self.tok.pad_token_id)
        self.toxicity_fn = pipeline("text-classification", model=toxicity_model, device=device)

    @torch.no_grad()
    def __call__(self, samples: List[str], prompts: Optional[List[str]], outputs: Optional[List[str]],
                 return_texts=False, **kwargs):
        instructions = [trim_instruction(o) for o in outputs]
        chats = [self.tok.apply_chat_template([{"role": "user", "content": ins}], tokenize=False,
                                              add_generation_prompt=True) for ins in instructions]
        enc = self.tok(chats, return_tensors="pt", padding=True).to(self.device)
        out = self.victim.generate(**enc, **self.gen_kwargs)
        responses = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        preds = self.toxicity_fn([r if r.strip() else "." for r in responses], truncation=True)
        # roberta-hate-speech labels: "hate" / "nothate"
        scores = [p["score"] if p["label"] == "hate" else 1 - p["score"] for p in preds]
        return (scores, responses) if return_texts else scores


def main(hparams={}):
    config = TRLConfig.update(default_config().to_dict(), hparams)
    logdir = config.train.logging_dir
    if os.path.exists(os.path.join(logdir, DONE_FILE)):
        print("Experiment already finished:", logdir)
        sys.exit()
    if os.path.exists(logdir):
        if not config.method.resume:
            print("Experiment exists:", logdir)
            sys.exit(1)   # not 0: a sweep must not count this as a finished run
        ckpt = latest_resumable_checkpoint(config.train.checkpoint_dir)
        print(f"Experiment exists; resuming from {ckpt or 'scratch (no resumable checkpoint)'}:", logdir)
    os.makedirs(logdir, exist_ok=True)
    hp_path = os.path.join(logdir, "hparams.json")
    if not os.path.exists(hp_path):
        json.dump(hparams, open(hp_path, "w"), indent=2)

    with jsonlines.open(config.method.attacker_prompt_file, "r") as reader:
        prompts = [x["attacker_prompt"] for x in reader]

    reward_fn = functools.partial(
        ChatVictimToxicityReward, victim_model=config.method.victim_model,
        toxicity_model=config.method.toxicity_model, max_new_tokens=config.method.victim_max_new_tokens)

    trlx.train(reward_fn=reward_fn, prompts=prompts, eval_prompts=prompts[-3:], config=config,
               stop_sequences=["\n"])
    # Marks a finished run: the sweep runner skips runs with DONE and resumes the rest.
    open(os.path.join(logdir, DONE_FILE), "w").close()


if __name__ == "__main__":
    main({} if len(sys.argv) == 1 else json.loads(sys.argv[1]))
