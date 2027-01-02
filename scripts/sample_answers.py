"""Let the starting model answer every training bill several times, and pair right with wrong answers.

python scripts/sample_answers.py train.init=checkpoints/sft/weights_002250.pt train.out_dir=answers/s0
The settings come from configs/grpo.yaml, so these are the same bills that GRPO and PPO see.
DPO and ORPO train on the answers.jsonl that this writes.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

from torch.utils.data import DataLoader

from khata.checkpoint import load_weights
from khata.config import find, load_config
from khata.dist import setup
from khata.model.vlm import build_model
from khata.train.grpo import GRPOTrainer, Questions
from khata.train.pairs import checked_pairs

ROOT = Path(os.environ.get("KHATA_ROOT", Path(__file__).resolve().parent.parent))


def main():
    # The only setting that is not in the file. More bills at once are faster, but need more memory.
    args = [a for a in sys.argv[1:] if not a.startswith("bills_at_once=")]
    at_once = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("bills_at_once=")), 16)
    cfg = load_config(ROOT / "configs/grpo.yaml", args)
    train = cfg["train"]
    _, _, device = setup()
    model, tokenizer = build_model({**cfg["model"], "seed": cfg["seed"]})
    if train["init"]:
        load_weights(model, find(train["init"]))
    questions = Questions(train["kinds"], cfg["seed"])
    # The trainer is only used to sample and to score. It never takes a training step here.
    trainer = GRPOTrainer(model, tokenizer, train, device, questions)
    file = trainer.out / "answers.jsonl"
    done = len(file.read_text().splitlines()) if file.exists() else 0
    total = train["bills"] * train["max_steps"]
    loader = DataLoader(questions, at_once, sampler=range(done, total), collate_fn=list,
                        num_workers=train["workers"])
    start, index = time.perf_counter(), done
    for examples in loader:
        r = trainer.rollout(examples)
        lengths, group = r["mask"].sum(1).tolist(), train["group"]
        with open(file, "a") as f:
            for n, e in enumerate(examples):
                rows = range(n * group, (n + 1) * group)
                rewards = r["rewards"][n].tolist()
                f.write(json.dumps({
                    "index": index, "id": e["id"], "kind": e["kind"], "texts": [r["texts"][i] for i in rows],
                    "tokens": [r["tokens"][i, :lengths[i]].tolist() for i in rows], "rewards": rewards,
                    "pairs": checked_pairs(rewards, random.Random(f"pairs-{e['id']}"))}) + "\n")
                index += 1
        minutes = (time.perf_counter() - start) / 60
        print(json.dumps({"bills": index, "right": round((r["rewards"] == 1).float().mean().item(), 3),
                          "minutes": round(minutes, 2)}), flush=True)
        if minutes > train["max_minutes"]:
            break


if __name__ == "__main__":
    main()
