"""The two ways of copying good answers that GRPO is compared with."""
import pytest
import torch

from khata.model.backbones import tiny_lm, tiny_vision
from khata.model.generate import generate
from khata.model.vlm import KhataVLM
from khata.train.baselines import Gold, Rejection
from tests.test_grpo import CFG, CPU, Colours, Tokenizer, first_letter
from tests.test_vlm import EOS, SIZE, prompts


@pytest.fixture
def model():
    torch.manual_seed(0)
    return KhataVLM(tiny_vision(), tiny_lm()).eval()


def test_rejection_copies_every_right_sample(model, tmp_path):
    trainer = Rejection(model, Tokenizer(), {**CFG, "epochs": 1, "out_dir": tmp_path}, CPU, Colours(),
                        size=SIZE)
    r = trainer.rollout([Colours()[0], Colours()[1]])
    r["rewards"][:] = 0.1
    r["rewards"][0, :3] = 1.0
    r["tokens"][:3], r["mask"][:3] = r["tokens"][:1].clone(), r["mask"][:1].clone()
    stats = trainer.update(r)
    assert stats["copied"] == 3 and stats["wasted_groups"] == 0.5  # the same text, copied 3 times
    r["rewards"][:] = 0.1
    assert trainer.update(r)["copied"] == 0


def test_rejection_solves_the_toy_problem(model, tmp_path):
    with torch.no_grad():
        model.lm.lm_head.weight *= 20
    trainer = Rejection(model, Tokenizer(), {**CFG, "out_dir": tmp_path}, CPU, Colours(),
                        first_letter, size=SIZE)
    trainer.fit()
    assert trainer.rollout([Colours()[i] for i in range(16)])["rewards"].mean() > 0.8


def test_gold_learns_to_write_the_solution(model, tmp_path):
    trainer = Gold(model, Tokenizer(), {**CFG, "out_dir": tmp_path}, CPU, Colours(), size=SIZE)
    r = trainer.rollout([Colours()[0], Colours()[1]])
    assert r["mask"].sum(1).tolist() == [len("digit") + 1, len("capital") + 1]  # with the end token
    trainer.fit()
    ids, mask, features = prompts(model, [Colours()[0], Colours()[1]])
    tokens, _ = generate(model, ids, mask, features, EOS, max_new_tokens=10)
    assert Tokenizer().batch_decode(tokens) == ["digit", "capital"]
