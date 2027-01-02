"""PPO: like GRPO, but a small network, the critic, guesses how good an answer will turn out.

GRPO needs a group of answers to the same bill to know what is normal. PPO asks the critic instead,
at every token. If the guess goes up after a token, that token was a good choice.
"""
import torch
from torch import nn

from khata.model.lora import lora_off
from khata.train.grpo import GRPOTrainer, answer_logprobs, grpo_loss
from khata.train.rewards import reward


class Critic(nn.Module):
    """Reads the model's own state before each token and guesses the final reward."""

    def __init__(self, width, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)  # an untrained critic should not have an opinion
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, states):
        return self.net(states).squeeze(-1)


def token_advantages(rewards, values, mask, lam=1.0):
    """Generalized advantage estimation. The reward comes once, after the last token.

    rewards: (answers,), values and mask: (answers, tokens). Returns the advantage of every token.
    lam=1 compares each guess with the final reward, lam=0 only with the next guess. In between, the
    reward fades on its way back: with 0.95 only 0.6% of it is left 100 tokens before the end, and
    that is where the first mistake of a wrong answer usually is.
    """
    out, running = torch.zeros_like(values), torch.zeros_like(rewards)
    for t in reversed(range(values.shape[1])):
        has_next = mask[:, t + 1] if t + 1 < values.shape[1] else torch.zeros_like(rewards)
        next_value = values[:, t + 1] * has_next if t + 1 < values.shape[1] else 0.0
        # The step after the last token has no guess any more, it has the real reward.
        surprise = next_value + rewards * (1 - has_next) - values[:, t]
        running = (surprise + lam * running * has_next) * mask[:, t]
        out[:, t] = running
    return out


def scaled(advantage, mask):
    """Mean 0 and spread 1 over all answer tokens of the batch."""
    n = mask.sum()
    mean = (advantage * mask).sum() / n
    spread = (((advantage - mean) ** 2 * mask).sum() / n).sqrt()
    return (advantage - mean) / (spread + 1e-4) * mask


def critic_score(rewards, values, mask):
    """1: the critic guesses perfectly. 0: no better than always saying the average of this batch.

    Long answers count more in both parts, because the critic makes one guess per token.
    """
    rewards, n = rewards[:, None], mask.sum()
    average = (rewards * mask).sum() / n
    error, spread = (((rewards - guess) ** 2 * mask).sum() / n for guess in (values, average))
    return 1 - (error / (spread + 1e-6)).item()


class PPOTrainer(GRPOTrainer):
    def __init__(self, model, tokenizer, cfg, device, dataset, reward_fn=reward, **kw):
        super().__init__(model, tokenizer, cfg, device, dataset, reward_fn, **kw)
        self.critic = Critic(model.lm.config.hidden_size).to(device)
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), cfg["critic_lr"])
        self.state |= {"critic": self.critic, "critic_optimizer": self.critic_optimizer}

    def train_critic(self, states, target, mask):
        # The critic learns from a copy of the states, so its mistakes cannot disturb the model.
        loss = ((self.critic(states) - target) ** 2 * mask).sum() / mask.sum()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()

    def update(self, r):
        """Unlike GRPO, every answer teaches something, also when the whole group got the same score."""
        c, rewards = self.cfg, r["rewards"].flatten()
        chunks = torch.arange(len(rewards), device=self.device).split(c["micro_batch"])
        reference, values = [], torch.zeros(r["tokens"].shape, device=self.device)
        with torch.no_grad():
            for chunk in chunks:
                prompt, features, tokens, mask, _ = self.pick(r, chunk)
                with self.autocast():
                    _, states = answer_logprobs(self.model, prompt, features, tokens, mask,
                                                c["temperature"], states=True)
                    with lora_off(self.model):
                        reference.append(answer_logprobs(self.model, prompt, features, tokens, mask,
                                                         c["temperature"]))
                values[chunk, :tokens.shape[1]] = self.critic(states) * mask
        plain = token_advantages(rewards, values, r["mask"].float(), c["gae_lambda"])
        target, advantage = plain + values, scaled(plain, r["mask"])
        stats = {"wasted_groups": 0.0, "critic": critic_score(rewards, values, r["mask"])}
        kl = clipped = count = 0.0
        for _ in range(c["epochs"]):
            for chunk, ref_logp in zip(chunks, reference):
                prompt, features, tokens, mask, old_logp = self.pick(r, chunk)
                n = tokens.shape[1]
                with self.autocast():
                    logp, states = answer_logprobs(self.model, prompt, features, tokens, mask,
                                                   c["temperature"], states=True)
                loss = grpo_loss(logp, old_logp, ref_logp, advantage[chunk, :n], mask, c["clip"], c["beta"])
                self.scaler.scale(loss.sum() / len(rewards)).backward()
                self.train_critic(states, target[chunk, :n], mask)
                with torch.no_grad():
                    kl += ((logp - ref_logp) * mask).sum().item()
                    clipped += ((((logp - old_logp).exp() - 1).abs() > c["clip"]) * mask).sum().item()
                    count += mask.sum().item()
            stats["grad_norm"] = self.optimizer_step()
        return {**stats, "kl": kl / count, "clipped": clipped / count}
