"""PPO: the critic, the token advantages, and learning from a score alone."""
import pytest
import torch

from khata.model.backbones import tiny_lm, tiny_vision
from khata.model.vlm import KhataVLM
from khata.train.grpo import grpo_loss
from khata.train.ppo import Critic, PPOTrainer, critic_score, scaled, token_advantages
from tests.test_grpo import CFG, CPU, Colours, Tokenizer, first_letter
from tests.test_vlm import SIZE

PPO = {**CFG, "critic_lr": 0.01, "gae_lambda": 1.0}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return KhataVLM(tiny_vision(), tiny_lm()).eval()


def test_token_advantages_worked_out_by_hand():
    rewards = torch.tensor([1.0, 0.0])
    values = torch.tensor([[0.5, 0.8, 0.0], [0.5, 0.2, 0.1]])  # the first answer has only two tokens
    mask = torch.tensor([[1.0, 1, 0], [1, 1, 1]])
    # lam 0: how much did the guess change after this token? The last step compares with the reward.
    out = token_advantages(rewards, values, mask, lam=0.0)
    assert torch.allclose(out, torch.tensor([[0.3, 0.2, 0.0], [-0.3, -0.1, -0.1]]))
    # lam 1: every token is compared with the final reward.
    out = token_advantages(rewards, values, mask, lam=1.0)
    assert torch.allclose(out, (rewards[:, None] - values) * mask)


def test_reward_fades_on_its_way_back_unless_lam_is_1():
    flat, mask, reward = torch.zeros(1, 101), torch.ones(1, 101), torch.ones(1)
    assert token_advantages(reward, flat, mask, lam=0.95)[0, 0] < 0.01
    assert token_advantages(reward, flat, mask, lam=1.0)[0, 0] == 1


def test_critic_score():
    rewards = torch.tensor([1.0, 0.0])
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 0]])  # the wrong answer is three times as long
    right = rewards[:, None].expand(2, 4)
    assert critic_score(rewards, right, mask) == pytest.approx(1)
    assert critic_score(rewards, torch.full((2, 4), 0.25), mask) == pytest.approx(0, abs=1e-4)
    assert critic_score(rewards, 1 - right, mask) < 0


def test_scaled_ignores_the_filler():
    x, mask = torch.tensor([[1.0, 3.0, 99.0]]), torch.tensor([[1, 1, 0]])
    assert torch.allclose(scaled(x, mask), torch.tensor([[-1.0, 1.0, 0.0]]), atol=1e-3)


def test_same_advantage_for_every_token_is_the_grpo_loss():
    logp, old, ref = (torch.randn(3, 5) - 2 for _ in range(3))
    mask, advantage = torch.ones(3, 5), torch.tensor([1.0, -1.0, 0.5])
    assert torch.allclose(grpo_loss(logp, old, ref, advantage, mask),
                          grpo_loss(logp, old, ref, advantage[:, None].expand(3, 5), mask))


def test_untrained_critic_has_no_opinion():
    assert Critic(8)(torch.randn(2, 3, 8)).eq(0).all()


def test_ppo_solves_a_toy_problem_and_the_critic_learns(model, tmp_path):
    with torch.no_grad():
        model.lm.lm_head.weight *= 20
    trainer = PPOTrainer(model, Tokenizer(), {**PPO, "out_dir": tmp_path}, CPU, Colours(), first_letter,
                         size=SIZE)
    before = trainer.rollout([Colours()[i] for i in range(16)])["rewards"].mean()
    trainer.fit()
    after = trainer.rollout([Colours()[i] for i in range(16)])["rewards"].mean()
    assert before < 0.4 and after > 0.8
    assert not trainer.critic(torch.randn(1, 1, model.lm.config.hidden_size)).eq(0).any()
