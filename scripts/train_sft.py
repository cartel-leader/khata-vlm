"""Train on bills, then score the final weights on every test set.

One device:  python scripts/train_sft.py
Two GPUs:    torchrun --nproc_per_node 2 scripts/train_sft.py train.out_dir=sft
Second round: python scripts/train_sft.py configs/sft_wide.yaml train.init=<weights of the first>
Any setting in the config can be changed with key=value.
train.max_steps=0 only scores the starting weights.
"""
import json
import os
import sys
from pathlib import Path

import torch

from khata.checkpoint import load_weights
from khata.config import find, load_config
from khata.dist import setup
from khata.eval.run_eval import evaluate_all, evaluate_photos, evaluate_split
from khata.model.vlm import build_model
from khata.train.sft import Trainer

ROOT = Path(os.environ.get("KHATA_ROOT", Path(__file__).resolve().parent.parent))


def main():
    args = sys.argv[1:]
    path = args.pop(0) if args and args[0].endswith(".yaml") else "configs/sft.yaml"
    cfg = load_config(ROOT / path, args)
    train = cfg["train"]
    for name in ("init", "resume_from", "photos"):
        train[name] = find(train.get(name))
    rank, world, device = setup()
    model, tokenizer = build_model({**cfg["model"], "seed": cfg["seed"]})
    if train["init"]:
        load_weights(model, train["init"])

    def evaluate(model):
        ev = cfg["eval"]
        scores, _ = evaluate_split(model, tokenizer, ev.get("split", "val"), ev["val"], device, rank=rank,
                                   world=world, max_new_tokens=ev.get("max_new_tokens", 480))
        result = {kind: round(s["accuracy"], 4) for kind, s in scores.items()} | {
            "verdict_f1": round(scores["audit"]["verdict_f1"], 4)}
        if train["photos"]:
            result |= evaluate_photos(model, tokenizer, train["photos"], device, rank=rank, world=world,
                                      max_new_tokens=40)
        return result

    trainer = Trainer(model, tokenizer, train, device, rank, world, evaluate)
    if rank == 0:
        (trainer.out / "config.json").write_text(json.dumps(cfg, indent=2))
    step = trainer.fit()
    if device.type == "cuda":
        print(f"rank {rank} peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    if step == train["max_steps"]:
        if step:  # score the saved 16-bit file, because that is the model we will use later
            load_weights(model, trainer.out / f"weights_{step:06d}.pt")
        evaluate_all(model, tokenizer, cfg["eval"], ROOT / "data/real", trainer.out, device,
                     rank=rank, world=world)


if __name__ == "__main__":
    main()
