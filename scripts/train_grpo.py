"""Improve an SFT model with GRPO, then score it on every test set.

python scripts/train_grpo.py train.init=checkpoints/sft/weights_002250.pt
train.method chooses another way to learn from the same bills:
  gold, rejection   copy the worked solution, or the model's own right answers
  ppo, step_grpo    learn from a score, with a critic or with a checker that reads every line
  dpo, orpo         learn from pairs. They need train.answers from scripts/sample_answers.py
Any setting in configs/grpo.yaml can be changed with key=value.
"""
import json
import os
import sys
from pathlib import Path

import torch

from khata.checkpoint import load_weights, save_weights
from khata.config import find, load_config
from khata.dist import setup
from khata.eval.run_eval import evaluate_all, evaluate_split
from khata.model.lora import merge_lora
from khata.model.vlm import build_model
from khata.train.baselines import Gold, Rejection
from khata.train.grpo import GRPOTrainer, Questions, StepGRPO
from khata.train.pairs import DPO, ORPO, Sampled
from khata.train.ppo import PPOTrainer

TRAINERS = {"grpo": GRPOTrainer, "step_grpo": StepGRPO, "ppo": PPOTrainer, "dpo": DPO, "orpo": ORPO,
            "rejection": Rejection, "gold": Gold}
ROOT = Path(os.environ.get("KHATA_ROOT", Path(__file__).resolve().parent.parent))


def main():
    cfg = load_config(ROOT / "configs/grpo.yaml", sys.argv[1:])
    train = cfg["train"]
    train["init"] = find(train["init"])
    _, _, device = setup()
    model, tokenizer = build_model({**cfg["model"], "seed": cfg["seed"]})
    if train["init"]:
        load_weights(model, train["init"])

    def evaluate(model):
        scores, _ = evaluate_split(model, tokenizer, "val", cfg["eval"]["val"], device)
        return {kind: round(s["accuracy"], 4) for kind, s in scores.items()} | {
            "verdict_f1": round(scores["audit"]["verdict_f1"], 4)}

    questions = Questions(train["kinds"], cfg["seed"])
    if train["method"] in ("dpo", "orpo"):
        train["answers"] = find(train["answers"])
        questions = Sampled(questions, train["answers"])
    trainer = TRAINERS[train["method"]](model, tokenizer, train, device, questions, evaluate=evaluate)
    (trainer.out / "config.json").write_text(json.dumps(cfg, indent=2))
    step = trainer.fit()
    if device.type == "cuda":
        print(f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    merge_lora(model)
    path = trainer.out / f"weights_{step:06d}.pt"
    save_weights(model, path)
    load_weights(model, path)  # score the saved 16-bit file, because that is what we will use later
    if cfg["eval"]["test"]:
        evaluate_all(model, tokenizer, cfg["eval"], ROOT / "data/real", trainer.out, device)


if __name__ == "__main__":
    main()
