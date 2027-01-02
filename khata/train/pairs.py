"""DPO and ORPO: learn from pairs. For the same bill, one answer is better and one is worse.

The answers are sampled once from the starting model, before any training. So the GPU does not spend
its time on writing new answers, as it does in GRPO and PPO. The price: the pairs show the mistakes
of the starting model, not those of the model in training.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from khata.data.collate import pad, prompt_batch
from khata.eval.checker import parse_answer
from khata.model.lora import lora_off
from khata.train.grpo import GRPOTrainer, answer_logprobs


def checked_pairs(rewards, rng):
    """[(better, worse)]: every right answer gets one wrong partner, as long as there are both."""
    right = [i for i, r in enumerate(rewards) if r == 1]
    wrong = [i for i, r in enumerate(rewards) if r < 1]
    rng.shuffle(right)
    rng.shuffle(wrong)
    return list(zip(right, wrong))


def open_pairs(texts, rng):
    """Pairs with different final answers, for a judge who does not know which one is right."""
    order = list(range(len(texts)))
    rng.shuffle(order)
    pairs = []
    while order:
        a = order.pop()
        b = next((j for j in order if parse_answer(texts[j]) != parse_answer(texts[a])), None)
        if b is not None:
            order.remove(b)
            pairs.append((a, b))
    return pairs


class Sampled:
    """The questions together with the answers that were sampled for them (scripts/sample_answers.py)."""

    def __init__(self, questions, path):
        self.questions = questions
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        self.rows = {r["index"]: r for r in rows}

    def __getitem__(self, i):
        example, row = self.questions[i], self.rows[i]
        if example["id"] != row["id"]:
            raise ValueError(f"the stored answers belong to {row['id']}, not to {example['id']}")
        return {**example, **{k: row[k] for k in ("texts", "tokens", "rewards", "pairs")}}


def dpo_loss(better, worse, ref_better, ref_worse, beta):
    """All inputs: log-probability of the whole answer. Small once the better answer has gained
    more, compared with the reference model, than the worse one."""
    return -F.logsigmoid(beta * ((better - ref_better) - (worse - ref_worse)))


def orpo_loss(better, worse, lam):
    """Inputs: average log-probability per token. Copy the better answer and at the same time
    push its odds above those of the worse one. No reference model is needed."""
    def log_odds(logp):
        logp = logp.clamp(max=-1e-6)  # at probability 1 the odds would be infinite
        return logp - torch.log(-torch.expm1(logp))

    return -better - lam * F.logsigmoid(log_odds(better) - log_odds(worse))


class DPO(GRPOTrainer):
    uses_reference = True

    def __init__(self, model, tokenizer, cfg, device, dataset, *args, **kw):
        group = len(dataset[0]["texts"])
        super().__init__(model, tokenizer, {**cfg, "group": group}, device, dataset, *args, **kw)

    @torch.no_grad()
    def rollout(self, examples):
        """Nothing is written here. Rows 0 and 1 are the first pair, better answer first."""
        r = {"texts": [t for e in examples for t in e["texts"]],
             "rewards": torch.tensor([e["rewards"] for e in examples], device=self.device),
             "unpaired": sum(not e["pairs"] for e in examples) / len(examples)}
        rows = [(n, i) for n, e in enumerate(examples) for pair in e["pairs"] for i in pair]
        end = self.tokenizer.eos_token_id
        answers = [examples[n]["tokens"][i] for n, i in rows]
        if not rows:
            return {**r, "tokens": torch.zeros(0, 1), "mask": torch.zeros(1, 1)}
        used = sorted({n for n, _ in rows})
        batch = prompt_batch([examples[n] for n in used], self.tokenizer, self.model.image_tokens, self.size)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with self.autocast():
            features = self.model.encode_images(batch.pop("pixels"))
        place = torch.tensor([used.index(n) for n, _ in rows], device=self.device)
        tokens = pad(answers, end, left=False).to(self.device)
        return {**r, "prompt": {k: v[place] for k, v in batch.items()}, "features": features[place],
                "tokens": tokens, "old_logp": torch.zeros(tokens.shape, device=self.device),
                "mask": pad([[1] * len(a) for a in answers], 0, left=False).to(self.device)}

    def score(self, r, rows):
        """(better, worse) for these rows: log-probability of each answer, and its length."""
        prompt, features, tokens, mask, _ = self.pick(r, rows)
        with self.autocast():
            logp = answer_logprobs(self.model, prompt, features, tokens, mask)
        return (logp * mask).sum(1), mask.sum(1)

    def loss(self, logp, length, ref_logp):
        return dpo_loss(logp[::2], logp[1::2], ref_logp[::2], ref_logp[1::2], self.cfg["dpo_beta"])

    def update(self, r):
        c, n = self.cfg, len(r["tokens"]) // 2
        stats = {"wasted_groups": r["unpaired"], "pairs": n, "loss": 0.0, "gap": 0.0, "grad_norm": 0.0}
        if n == 0:
            return stats
        # A pair is never split: micro_batch is an even number of rows.
        chunks = torch.arange(2 * n, device=self.device).split(c["micro_batch"])
        reference = [None] * len(chunks)
        if self.uses_reference:
            with torch.no_grad(), lora_off(self.model):
                reference = [self.score(r, rows)[0] for rows in chunks]
        for _ in range(c["epochs"]):
            total = gap = 0.0
            moved = torch.zeros(2)
            for rows, ref_logp in zip(chunks, reference):
                logp, length = self.score(r, rows)
                loss = self.loss(logp, length, ref_logp).sum() / n
                self.scaler.scale(loss).backward()
                total += loss.item()
                gap += (logp[::2] - logp[1::2]).sum().item() / n
                if ref_logp is not None:
                    moved += (logp - ref_logp).detach().view(-1, 2).sum(0).cpu() / n
            stats.update(loss=total, gap=gap, grad_norm=self.optimizer_step())
            if self.uses_reference:
                # The gap can also grow while both answers become less likely. Then the model forgets.
                stats.update(better_moved=moved[0].item(), worse_moved=moved[1].item())
        return stats


class ORPO(DPO):
    uses_reference = False

    def loss(self, logp, length, ref_logp):
        mean = logp / length
        return orpo_loss(mean[::2], mean[1::2], self.cfg["orpo_lambda"])
