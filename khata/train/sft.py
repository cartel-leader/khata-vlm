"""Supervised training: show the model a bill and the right answer, many times.

Step A trains only the connector, because it starts from random weights and would send noise into
the pretrained parts. Step B trains everything, with small steps for the pretrained parts.
"""
import json
import math
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from khata.checkpoint import load_latest, save_checkpoint, save_weights
from khata.data.collate import training_batch
from khata.data.dataset import Bills
from khata.data.mix import Mixed
from khata.dist import total, wait
from khata.model.vlm import IGNORE

PARTS = ("connector", "lm", "vision")


def lr_scale(step, start, warmup, end, floor=0.05):
    """0 before start, then a straight climb to 1, then a cosine curve down to the floor."""
    if step < start:
        return 0.0
    climb = min(1.0, (step - start + 1) / warmup)
    progress = min(1.0, (step - start) / max(1, end - start))
    return climb * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


class Trainer:
    def __init__(self, model, tokenizer, cfg, device, rank=0, world=1, evaluate=None, size=512):
        self.model, self.tokenizer, self.cfg = model.to(device), tokenizer, cfg
        self.rank, self.world, self.device = rank, world, device
        self.evaluate, self.size = evaluate, size
        self.out = Path(cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.AdamW(
            [{"params": getattr(model, p).parameters(), "lr": 0.0, "name": p} for p in PARTS],
            weight_decay=0.0)
        self.scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        self.state = {"model": self.model, "optimizer": self.optimizer, "scaler": self.scaler}

    def log(self, name, row):
        if self.rank == 0:
            with open(self.out / name, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(name.split(".")[0], json.dumps(row), flush=True)

    def batches(self, first_step):
        """Every step sees new bills. Bill numbers depend only on the step, so a resumed run
        continues exactly where it stopped, and no two GPUs get the same bill."""
        c = self.cfg
        per_step = c["batch_size"] * c["accumulate"] * self.world
        first = c.get("first_example", 0)  # a later round goes on where the round before stopped
        numbers = range(first + first_step * per_step, first + c["max_steps"] * per_step)[self.rank::self.world]
        collate = partial(training_batch, tokenizer=self.tokenizer,
                          image_tokens=self.model.image_tokens, size=self.size)
        split = c.get("split", "train")
        data = Mixed(c["photos"], split, c["real"], c["summary"]) if c.get("photos") else Bills(split)
        return iter(DataLoader(data, c["batch_size"], sampler=numbers, collate_fn=collate,
                               num_workers=c["workers"], pin_memory=self.device.type == "cuda"))

    def wrap(self, step):
        """Freeze or unfreeze the pretrained parts, then set up gradient sharing between GPUs."""
        for part in (self.model.lm, self.model.vision):
            part.requires_grad_(step >= self.cfg["connector_steps"])
        return DistributedDataParallel(self.model) if self.world > 1 else self.model

    def set_lr(self, step):
        c = self.cfg
        for group in self.optimizer.param_groups:
            start = 0 if group["name"] == "connector" else c["connector_steps"]
            scale = lr_scale(step, start, c["warmup_steps"], c["max_steps"])
            group["lr"] = c["lr"][group["name"]] * scale

    def train_step(self, net, micro):
        """One update from several small batches on all GPUs. Returns loss per token, gradient size."""
        micro = [{k: v.to(self.device, non_blocking=True) for k, v in b.items()} for b in micro]
        counts = [(b["labels"] != IGNORE).sum().item() for b in micro]
        # Answers have about 10 to 630 tokens. Averaging per small batch would give a token in a short
        # batch more weight, so divide by the number of tokens in the whole step.
        tokens = total(sum(counts), self.device)
        loss_sum = 0.0
        for i, (batch, n) in enumerate(zip(micro, counts)):
            last = i == len(micro) - 1
            with nullcontext() if last or self.world == 1 else net.no_sync():
                # T4 GPUs have no fast bf16, so use fp16 with loss scaling.
                with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
                    loss = net(**batch)
                # GPUs average their gradients, so multiply by their number to get a sum.
                self.scaler.scale(loss * (n / tokens * self.world)).backward()
            loss_sum += loss.item() * n
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["clip"])
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return total(loss_sum, self.device) / tokens, norm.item()

    def save(self, step):
        if self.rank == 0:
            save_checkpoint(self.out, step, keep=1, **self.state)
        wait()  # the other GPUs may read these files next, so let the writing finish

    def fit(self):
        """Train until max_steps or max_minutes. Returns the step reached."""
        c = self.cfg
        per_step = c["batch_size"] * c["accumulate"] * self.world
        step = 0
        for folder in filter(None, (self.out, c["resume_from"])):
            step = step or load_latest(folder, map_location=self.device, **self.state)
        net, loader = self.wrap(step), self.batches(step)
        start = mark = time.perf_counter()
        losses = []
        while step < c["max_steps"]:
            if step == c["connector_steps"]:
                net = self.wrap(step)
            self.set_lr(step)
            loss, norm = self.train_step(net, [next(loader) for _ in range(c["accumulate"])])
            losses.append(loss)
            step += 1

            if step % c["log_every"] == 0:
                now = time.perf_counter()
                self.log("train.jsonl", {
                    "step": step, "bills": step * per_step, "loss": round(sum(losses) / len(losses), 4),
                    "grad_norm": round(norm, 3), "minutes": round((now - start) / 60, 2),
                    "bills_per_s": round(len(losses) * per_step / (now - mark), 2)})
                losses, mark = [], now
                # Every GPU must agree to stop, or the others would wait forever.
                if total(now - start > c["max_minutes"] * 60, self.device) and step < c["max_steps"]:
                    self.save(step)
                    break
            if step % c["eval_every"] == 0 or step == c["max_steps"]:
                if self.evaluate:
                    self.log("val.jsonl", {"step": step, "bills": step * per_step,
                                           **self.evaluate(self.model)})
                if self.rank == 0:
                    save_weights(self.model, self.out / f"weights_{step:06d}.pt")
                self.save(step)
                mark = time.perf_counter()
        return step
