"""Two simpler ways to learn, to compare with GRPO.

Both use the GRPO trainer, so the bills, the LoRA layers and the number of updates are the same.
Only the lesson is different:
  Rejection  the model samples answers like in GRPO, and copies its own right ones
  Gold       the model copies the full worked solution
"""
import torch

from khata.data.collate import pad, prompt_batch
from khata.train.grpo import GRPOTrainer, answer_logprobs


class Rejection(GRPOTrainer):
    def update(self, r):
        c = self.cfg
        # Every right sample counts, also when the same text comes twice. Keeping one copy of each
        # text favours rare answers, and the model drifts away from its usual good one.
        rows = (r["rewards"].flatten() == 1).nonzero().squeeze(1)
        solved = (r["rewards"] == 1).any(1).float().mean().item()
        stats = {"wasted_groups": 1 - solved, "copied": len(rows), "nll": 0.0, "grad_norm": 0.0}
        if len(rows) == 0:
            return stats
        for _ in range(c["epochs"]):
            nll = 0.0
            for chunk in rows.split(c["micro_batch"]):
                prompt, features, tokens, mask, _ = self.pick(r, chunk)
                with self.autocast():
                    logp = answer_logprobs(self.model, prompt, features, tokens, mask)
                # Average over the tokens of an answer first, the same as in GRPO.
                loss = -((logp * mask).sum(1) / mask.sum(1)).sum() / len(rows)
                self.scaler.scale(loss).backward()
                nll += loss.item()
            stats.update(nll=nll, grad_norm=self.optimizer_step())
        return stats


class Gold(Rejection):
    """Supervised training. The worked solution takes the place of the sampled answers."""

    def __init__(self, model, tokenizer, cfg, *args, **kw):
        super().__init__(model, tokenizer, {**cfg, "group": 1}, *args, **kw)

    @torch.no_grad()
    def rollout(self, examples):
        batch = prompt_batch(examples, self.tokenizer, self.model.image_tokens, self.size)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with self.autocast():
            features = self.model.encode_images(batch.pop("pixels"))
        end = self.tokenizer.eos_token_id
        answers = [self.tokenizer(e["response"], add_special_tokens=False).input_ids + [end]
                   for e in examples]
        tokens = pad(answers, end, left=False).to(self.device)
        return {"prompt": batch, "features": features, "tokens": tokens,
                "old_logp": torch.zeros(tokens.shape, device=self.device),
                "mask": pad([[1] * len(a) for a in answers], 0, left=False).to(self.device),
                "texts": [e["response"] for e in examples],
                "rewards": torch.ones(len(examples), 1, device=self.device)}
