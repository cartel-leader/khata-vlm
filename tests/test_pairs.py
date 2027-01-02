"""DPO and ORPO: which answers become a pair, the two losses, and learning from pairs alone."""
import copy
import json
import random

import pytest
import torch
import torch.nn.functional as F

from khata.model.backbones import tiny_lm, tiny_vision
from khata.model.vlm import KhataVLM
from khata.train.grpo import GRPOTrainer
from khata.train.pairs import DPO, ORPO, Sampled, checked_pairs, dpo_loss, open_pairs, orpo_loss
from tests.test_grpo import CFG, CPU, Colours, Tokenizer, first_letter
from tests.test_vlm import EOS, SIZE

PAIRS = {**CFG, "dpo_beta": 0.1, "orpo_lambda": 0.1, "max_steps": 60}


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = KhataVLM(tiny_vision(), tiny_lm()).eval()
    with torch.no_grad():
        model.lm.lm_head.weight *= 20
    return model


def test_a_pair_is_always_right_against_wrong():
    rewards = [1.0, 0.1, 1.0, 0.0, 1.0, 0.2, 1.0, 1.0]
    pairs = checked_pairs(rewards, random.Random(0))
    assert len(pairs) == 3 and all(rewards[a] == 1 > rewards[b] for a, b in pairs)
    assert len({i for pair in pairs for i in pair}) == 6  # no answer is used twice
    assert checked_pairs([1.0] * 8, random.Random(0)) == checked_pairs([0.1] * 8, random.Random(0)) == []


def test_the_judge_only_gets_answers_that_differ():
    texts = [f"<answer>{x}</answer>" for x in (5, 5, 5, 7, 7, 9)]
    for seed in range(20):
        pairs = open_pairs(texts, random.Random(seed))
        assert pairs and all(texts[a] != texts[b] for a, b in pairs)
        assert len({i for pair in pairs for i in pair}) == 2 * len(pairs)
    assert open_pairs(["<answer>5</answer>"] * 8, random.Random(0)) == []


def test_dpo_loss_starts_at_log_2_and_falls_when_the_better_answer_gains():
    better, worse = torch.tensor([-10.0]), torch.tensor([-12.0])
    start = dpo_loss(better, worse, better, worse, beta=0.1)
    assert torch.allclose(start, torch.tensor(0.6931), atol=1e-4)
    assert dpo_loss(better + 1, worse - 1, better, worse, 0.1) < start < dpo_loss(better - 1, worse, better, worse, 0.1)


def test_orpo_loss_worked_out_by_hand():
    # Probability per token 0.8 against 0.5: odds 4 against 1, so the odds ratio is 4.
    loss = orpo_loss(torch.log(torch.tensor([0.8])), torch.log(torch.tensor([0.5])), lam=0.1)
    expected = -torch.log(torch.tensor(0.8)) - 0.1 * F.logsigmoid(torch.log(torch.tensor(4.0)))
    assert torch.allclose(loss, expected)
    assert orpo_loss(torch.zeros(1), torch.zeros(1), 0.1).isfinite().all()


class Named(Colours):
    def __getitem__(self, i):
        return {**super().__getitem__(i), "id": f"toy-{i}"}


def store(model, path, n=64):
    """What scripts/sample_answers.py does, for the toy problem."""
    sampler = GRPOTrainer(copy.deepcopy(model), Tokenizer(), {**CFG, "out_dir": path}, CPU, Named(), first_letter, size=SIZE)
    r, group = sampler.rollout([Named()[i] for i in range(n)]), CFG["group"]
    with open(path / "answers.jsonl", "w") as f:
        for i in range(n):
            rows, rewards = range(i * group, (i + 1) * group), r["rewards"][i].tolist()
            f.write(json.dumps({"index": i, "id": f"toy-{i}", "texts": [r["texts"][j] for j in rows],
                                "tokens": [r["tokens"][j, :r["mask"][j].sum()].tolist() for j in rows],
                                "rewards": rewards, "pairs": checked_pairs(rewards, random.Random(i))}) + "\n")
    return sampler


class Again(Sampled):
    def __getitem__(self, i):
        return super().__getitem__(i % len(self.rows))


@pytest.mark.parametrize("method", [DPO, ORPO])
def test_learning_from_pairs_alone(model, tmp_path, method):
    sampler = store(model, tmp_path)
    before = sampler.rollout([Named()[i] for i in range(16)])["rewards"].mean()
    trainer = method(model, Tokenizer(), {**PAIRS, "out_dir": tmp_path / "run"}, CPU,
                     Again(Named(), tmp_path / "answers.jsonl"), first_letter, size=SIZE)
    r = trainer.rollout([trainer.dataset[i] for i in range(8)])
    assert r["tokens"].shape[0] == 2 * sum(len(trainer.dataset[i]["pairs"]) for i in range(8))
    assert (r["tokens"][r["mask"] == 0] == EOS).all()
    trainer.fit()
    after = GRPOTrainer.rollout(trainer, [Named()[i] for i in range(16)])["rewards"].mean()
    assert after > before + 0.2


def test_answers_of_other_bills_are_refused(model, tmp_path):
    store(model, tmp_path, n=2)
    rows = (tmp_path / "answers.jsonl").read_text().replace("toy-1", "toy-9")
    (tmp_path / "answers.jsonl").write_text(rows)
    with pytest.raises(ValueError, match="toy-9"):
        Sampled(Named(), tmp_path / "answers.jsonl")[1]
