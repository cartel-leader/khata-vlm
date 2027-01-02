"""GRPO: let the model answer each question several times, then make the better answers more likely.

One step:
1. Sample a group of answers for every bill.
2. Score each answer and compare it with the average of its own group. That is the advantage.
3. Raise the probability of answers above the average and lower the others.
"""
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from khata.checkpoint import load_latest, save_checkpoint
from khata.data.collate import prompt_batch
from khata.data.dataset import make_example
from khata.model.generate import decode, generate
from khata.model.lora import add_lora, lora_off
from khata.model.vlm import positions
from khata.train.rewards import reward, step_reward
from khata.train.sft import lr_scale


class Questions:
    """New bills that SFT never used, with the question types in turn."""

    def __init__(self, kinds, seed=0):
        self.kinds, self.first = kinds, 10_000_000 * (seed + 1)

    def __getitem__(self, i):
        return make_example("train", self.first + i, self.kinds[i % len(self.kinds)])


def advantages(rewards, normalize=True):
    """rewards: (bills, answers per bill). How much better is each answer than its group?"""
    gap = rewards - rewards.mean(1, keepdim=True)
    if normalize:
        gap = gap / (rewards.std(1, keepdim=True, unbiased=False) + 1e-4)
    return gap


def grpo_loss(logp, old_logp, ref_logp, advantage, mask, clip=0.2, beta=0.04):
    """Loss of each answer. The log-probabilities are (answers, tokens). The advantage is one number
    per answer in GRPO, and one per token in PPO."""
    if advantage.dim() == 1:
        advantage = advantage[:, None]
    # How much more likely is this token now than when it was sampled?
    ratio = (logp - old_logp).exp()
    # Beyond 1 +- clip there is nothing more to gain, so one batch cannot move the model too far.
    gain = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    # Distance from the reference model, estimated from the sampled tokens. It is never negative.
    diff = ref_logp - logp
    kl = diff.exp() - diff - 1
    return ((beta * kl - gain) * mask).sum(1) / mask.sum(1)


def answer_mask(tokens, eos_id):
    """1 for every token the model chose, including the end token. 0 for the filler after it."""
    ended = tokens == eos_id
    return (ended.cumsum(1) - ended.int() == 0).long()


def answer_logprobs(model, prompt, features, tokens, mask, temperature=1.0, states=False):
    """Log-probability of every answer token, in one pass over prompt and answer.

    states=True also returns what the model knew before it chose each token: (answers, tokens, width).
    """
    embeds = torch.cat([model.embed(prompt["input_ids"], features),
                        model.lm.get_input_embeddings()(tokens)], dim=1)
    attention = torch.cat([prompt["attention_mask"], mask], dim=1)
    hidden = model.lm.model(inputs_embeds=embeds, attention_mask=attention,
                            position_ids=positions(attention)).last_hidden_state
    # Position t predicts token t + 1, so the last prompt position predicts the first answer token.
    hidden, keep = hidden[:, -tokens.shape[1] - 1:-1], mask.bool()
    logp = (model.lm.lm_head(hidden[keep]).float() / temperature).log_softmax(-1)
    out = logp.new_zeros(tokens.shape)
    out[keep] = logp.gather(1, tokens[keep][:, None]).squeeze(1)
    return (out, hidden.detach().float()) if states else out


class GRPOTrainer:
    def __init__(self, model, tokenizer, cfg, device, dataset, reward_fn=reward, evaluate=None,
                 size=512):
        self.model, self.tokenizer, self.cfg = model.to(device).eval(), tokenizer, cfg
        self.device, self.dataset, self.reward_fn = device, dataset, reward_fn
        self.evaluate, self.size = evaluate, size
        self.out = Path(cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.params = add_lora(self.model, cfg["lora_rank"], cfg["lora_alpha"])
        self.optimizer = torch.optim.AdamW(self.params, lr=0.0, weight_decay=0.0)
        self.scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        self.state = {"lora": self.params, "optimizer": self.optimizer, "scaler": self.scaler}

    def log(self, name, row, show=True):
        with open(self.out / name, "a") as f:
            f.write(json.dumps(row) + "\n")
        if show:
            print(name.split(".")[0], json.dumps(row), flush=True)

    def autocast(self):
        return torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda")

    def grade(self, text, example):
        return self.reward_fn(text, example["kind"], example["answer"])

    @torch.no_grad()
    def rollout(self, examples):
        """Sample a group of answers for every example and score them."""
        c, group = self.cfg, self.cfg["group"]
        batch = prompt_batch(examples, self.tokenizer, self.model.image_tokens, self.size)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with self.autocast():
            # The vision encoder is frozen, so each bill is looked at once for all its answers.
            features = self.model.encode_images(batch.pop("pixels")).repeat_interleave(group, 0)
            prompt = {k: v.repeat_interleave(group, 0) for k, v in batch.items()}
            tokens, logp = generate(self.model, **prompt, image_features=features,
                                    eos_id=self.tokenizer.eos_token_id,
                                    max_new_tokens=c["max_new_tokens"], temperature=c["temperature"])
        texts = decode(tokens, self.tokenizer)
        rewards = [self.grade(t, e) for t, e in zip(texts, [e for e in examples for _ in range(group)])]
        return {"prompt": prompt, "features": features, "tokens": tokens, "old_logp": logp,
                "mask": answer_mask(tokens, self.tokenizer.eos_token_id), "texts": texts,
                "rewards": torch.tensor(rewards, device=self.device).view(len(examples), group)}

    def pick(self, r, rows):
        """The chosen answers, cut to the longest one among them."""
        mask = r["mask"][rows]
        n = int(mask.sum(1).max())
        return ({k: v[rows] for k, v in r["prompt"].items()}, r["features"][rows],
                r["tokens"][rows, :n], mask[:, :n], r["old_logp"][rows, :n])

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["max_grad"]).item()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    def update(self, r):
        """Several small updates from one set of answers."""
        c = self.cfg
        advantage = advantages(r["rewards"], c["normalize"]).flatten()
        # If every answer of a group got the same score, there is no better one to learn from.
        useful = r["rewards"].amax(1) > r["rewards"].amin(1)
        rows = useful.repeat_interleave(c["group"]).nonzero().squeeze(1)
        stats = {"wasted_groups": 1 - useful.float().mean().item(), "kl": 0.0, "clipped": 0.0,
                 "grad_norm": 0.0}
        if len(rows) == 0:
            return stats
        chunks = rows.split(c["micro_batch"])
        reference = []
        with torch.no_grad(), lora_off(self.model), self.autocast():
            for chunk in chunks:
                prompt, features, tokens, mask, _ = self.pick(r, chunk)
                reference.append(answer_logprobs(self.model, prompt, features, tokens, mask,
                                                 c["temperature"]))
        kl = clipped = count = 0.0
        for _ in range(c["epochs"]):
            for chunk, ref_logp in zip(chunks, reference):
                prompt, features, tokens, mask, old_logp = self.pick(r, chunk)
                with self.autocast():
                    logp = answer_logprobs(self.model, prompt, features, tokens, mask, c["temperature"])
                loss = grpo_loss(logp, old_logp, ref_logp, advantage[chunk], mask, c["clip"], c["beta"])
                self.scaler.scale(loss.sum() / len(r["tokens"])).backward()
                with torch.no_grad():
                    kl += ((logp - ref_logp) * mask).sum().item()
                    clipped += ((((logp - old_logp).exp() - 1).abs() > c["clip"]) * mask).sum().item()
                    count += mask.sum().item()
            stats["grad_norm"] = self.optimizer_step()
        return {**stats, "kl": kl / count, "clipped": clipped / count}

    def fit(self):
        """Train until max_steps or max_minutes. Returns the step reached."""
        c = self.cfg
        step = load_latest(self.out, map_location=self.device, **self.state)
        numbers = range(step * c["bills"], c["max_steps"] * c["bills"])
        loader = iter(DataLoader(self.dataset, c["bills"], sampler=numbers, collate_fn=list,
                                 num_workers=c["workers"]))
        start = time.perf_counter()
        while step < c["max_steps"]:
            for group in self.optimizer.param_groups:
                group["lr"] = c["lr"] * lr_scale(step, 0, c["warmup_steps"], c["max_steps"])
            began = time.perf_counter()
            examples = next(loader)
            r = self.rollout(examples)
            sampled = time.perf_counter()
            stats = self.update(r)
            step += 1

            now = time.perf_counter()
            exact = (r["rewards"] == 1).float().mean(1)
            kinds = sorted({e["kind"] for e in examples})
            self.log("train.jsonl", {
                "step": step, "reward": round(r["rewards"].mean().item(), 4),
                **{k: round(torch.stack([x for x, e in zip(exact, examples) if e["kind"] == k])
                            .mean().item(), 4) for k in kinds},
                **{k: round(v, 5) for k, v in stats.items()},
                "tokens": round(r["mask"].sum(1).float().mean().item(), 1),
                "rollout_s": round(sampled - began, 1), "update_s": round(now - sampled, 1),
                "minutes": round((now - start) / 60, 2)})
            if step % c["sample_every"] == 0:
                # Reading real answers is the best way to notice a model that cheats the reward.
                for i, e in enumerate(examples[:5]):
                    for j in range(min(2, c["group"])):
                        self.log("samples.jsonl", {
                            "step": step, "kind": e["kind"], "gold": e["response"],
                            "text": r["texts"][i * c["group"] + j],
                            "reward": round(r["rewards"][i, j].item(), 2)}, show=False)
            stop = now - start > c["max_minutes"] * 60
            if step % c["eval_every"] == 0 or step == c["max_steps"] or stop:
                if self.evaluate:
                    self.log("val.jsonl", {"step": step, **self.evaluate(self.model)})
                save_checkpoint(self.out, step, keep=1, **self.state)
                if stop:
                    break
        return step


class StepGRPO(GRPOTrainer):
    """The same training, but the checker reads every line of the working, not only the answer."""

    def grade(self, text, example):
        needed = example["response"].count("; ") + 1 if "<think>" in example["response"] else 0
        return step_reward(text, example["kind"], example["answer"], example["bill"], needed)
