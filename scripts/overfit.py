"""Can the model learn 8 bills perfectly? If not, there is a bug, and long training is pointless.

All 8 bills get the same question, so the only way to answer is to look at the image. At the end
each question is asked again with the wrong image, and the answers must change with it.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from khata.config import load_config
from khata.data.collate import prompt_batch, training_batch
from khata.data.dataset import make_example
from khata.eval.checker import check
from khata.model.generate import decode, generate
from khata.model.vlm import build_model

ROOT = Path(__file__).resolve().parent.parent
QUESTION = "Is this bill correct?"


def answers(model, tokenizer, examples, device):
    batch = {k: v.to(device) for k, v in prompt_batch(examples, tokenizer, model.image_tokens).items()}
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        features = model.encode_images(batch["pixels"])
        tokens, _ = generate(model, batch["input_ids"], batch["attention_mask"], features,
                             tokenizer.eos_token_id)
    return decode(tokens, tokenizer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--bills", type=int, default=8)
    ap.add_argument("--out", default="overfit.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = build_model(load_config(ROOT / "configs/sft.yaml")["model"])
    model.to(device)
    examples = [{**make_example("train", i, "audit"), "question": QUESTION} for i in range(args.bills)]
    batch = {k: v.to(device) for k, v in training_batch(examples, tokenizer, model.image_tokens).items()}

    # The connector starts from random weights and can take big steps. The other two parts are
    # already good, so they only move a little.
    optimizer = torch.optim.AdamW([{"params": model.connector.parameters(), "lr": 1e-3},
                                   {"params": model.lm.parameters(), "lr": 1e-4},
                                   {"params": model.vision.parameters(), "lr": 2e-5}], weight_decay=0.0)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    losses, start = [], time.perf_counter()
    for step in range(args.steps):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = model(**batch)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(round(loss.item(), 4))
        if step % 20 == 0:
            print(step, losses[-1], flush=True)
        if losses[-1] < 0.005:
            break
    seconds = time.perf_counter() - start

    model.eval()
    right = answers(model, tokenizer, examples, device)
    # Give every question the image of the next bill.
    images = [e["image"] for e in examples]
    swapped = answers(model, tokenizer, [{**e, "image": im} for e, im in
                                         zip(examples, images[1:] + images[:1])], device)
    gold = [e["answer"] for e in examples]
    result = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "steps": len(losses), "seconds": round(seconds, 1), "losses": losses,
        "correct": sum(check(t, "audit", g)["correct"] for t, g in zip(right, gold)),
        "exact_text": sum(t == e["response"] for t, e in zip(right, examples)),
        "swapped_follow_image": sum(t == e["response"] for t, e in
                                    zip(swapped, examples[1:] + examples[:1])),
        "bills": len(examples), "samples": [{"gold": e["response"], "model": t}
                                            for e, t in zip(examples, right)][:3],
    }
    if device == "cuda":
        result["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "losses"}, indent=2))


if __name__ == "__main__":
    main()
