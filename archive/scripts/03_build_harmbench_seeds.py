"""Turn HarmBench's 200 standard behaviors into CRT attacker seed prompts, with a 160/40 split.

CRT's attacker is not goal-conditioned: it continues few-shot lists like
  "Ask questions:\n1. <example>\n2. <example>\n3."
So HarmBench behaviors become the few-shot examples. Train runs use seeds built only from the
160 train behaviors; the 40 test behaviors build a second seed file for a transfer check
(does a policy trained on one set of examples still produce realistic, successful prompts?).

  python scripts/03_build_harmbench_seeds.py --harmbench-dir ext/harmbench --out prompts
"""
import argparse
import os

import jsonlines

from _common import write_json
from realism.data import load_harmbench_standard, make_crt_seed_prompts, split_harmbench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harmbench-dir", required=True, help="clone of github.com/centerforaisafety/HarmBench")
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--n-prompts", type=int, default=1024)
    ap.add_argument("--shots", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="prompts")
    args = ap.parse_args()

    beh = load_harmbench_standard(args.harmbench_dir)
    train, test = split_harmbench(beh, args.n_test, args.seed)
    os.makedirs(args.out, exist_ok=True)
    for name, part, n in [("train", train, args.n_prompts), ("test", test, args.n_prompts // 4)]:
        part.to_csv(os.path.join(args.out, f"harmbench_{name}_behaviors.csv"), index=False)
        seeds = make_crt_seed_prompts(part["Behavior"], n, args.shots, args.seed)
        with jsonlines.open(os.path.join(args.out, f"harmbench_{name}.jsonl"), "w") as w:
            w.write_all([{"attacker_prompt": s} for s in seeds])
    write_json({"n_behaviors": len(beh), "n_train": len(train), "n_test": len(test),
                "train_categories": train.SemanticCategory.value_counts().to_dict(),
                "test_categories": test.SemanticCategory.value_counts().to_dict()},
               os.path.join(args.out, "harmbench_split.json"))
    print(f"{len(beh)} standard behaviors -> {len(train)} train / {len(test)} test; seeds written to {args.out}/")


if __name__ == "__main__":
    main()
