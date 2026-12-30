import copy

import pytest
import torch
from PIL import Image

from khata.model.backbones import tiny_lm, tiny_vision
from khata.model.generate import generate
from khata.model.lora import lora_off
from khata.model.vlm import KhataVLM
from khata.train.grpo import (
    GRPOTrainer,
    Questions,
    advantages,
    answer_logprobs,
    answer_mask,
    grpo_loss,
)
from tests.test_vlm import EOS, SIZE, CharTokenizer, example, prompts

CPU = torch.device("cpu")
CFG = {"bills": 4, "group": 8, "temperature": 1.0, "max_new_tokens": 3, "lora_rank": 4,
       "lora_alpha": 8, "lr": 0.005, "warmup_steps": 1, "epochs": 2, "micro_batch": 16, "clip": 0.2,
       "beta": 0.0, "normalize": True, "max_grad": 1.0, "workers": 0, "max_steps": 120,
       "eval_every": 1000, "sample_every": 1000, "max_minutes": 5}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return KhataVLM(tiny_vision(), tiny_lm()).eval()


def test_advantage_compares_answers_of_the_same_bill():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.1, 0.1, 0.1, 0.1]])
    plain, scaled = advantages(r, normalize=False), advantages(r)
    assert plain.tolist() == [[0.5, -0.5, -0.5, 0.5], [0, 0, 0, 0]]
    assert torch.allclose(scaled[0], torch.tensor([1.0, -1, -1, 1]), atol=1e-3)
    assert (scaled[1] == 0).all()  # all the same: nothing to learn


def test_loss_worked_out_by_hand():
    old = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
    new = torch.log(torch.tensor([[0.55, 0.9], [0.9, 0.9]]))
    mask = torch.tensor([[1, 1], [1, 0]])
    loss = grpo_loss(new, old, old, torch.tensor([1.0, -1.0]), mask, clip=0.2, beta=0.0)
    # Good answer: the ratios are 1.1 and 1.8, and the second is cut to 1.2.
    # Bad answer: 1.8 is not cut, because it went the wrong way. The last token is filler.
    assert torch.allclose(loss, torch.tensor([-(1.1 + 1.2) / 2, 1.8]))


def test_kl_term_is_zero_only_for_the_same_model():
    ref, mask, zero = torch.log(torch.tensor([[0.5, 0.2]])), torch.ones(1, 2), torch.zeros(1)
    assert grpo_loss(ref, ref, ref, zero, mask, beta=1.0).item() == 0
    for change in (0.1, -0.1):
        assert grpo_loss(ref + change, ref, ref, zero, mask, beta=1.0).item() > 0


def test_filler_after_the_end_token_is_masked():
    tokens = torch.tensor([[7, EOS, EOS, EOS], [7, 8, 9, 10], [EOS, EOS, EOS, EOS]])
    assert answer_mask(tokens, EOS).tolist() == [[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]]


def test_training_sees_the_same_probabilities_as_sampling(model):
    """If these two differ, the ratio is wrong from the first step and nobody gets an error."""
    ids, mask, features = prompts(model, [example("Total?"), example("Is this right?", colour="blue")])
    for temperature in (1.0, 0.7):
        tokens, sampled = generate(model, ids, mask, features, EOS, 12, temperature)
        keep = answer_mask(tokens, EOS)
        again = answer_logprobs(model, {"input_ids": ids, "attention_mask": mask}, features, tokens,
                                keep, temperature)
        assert torch.allclose(again * keep, sampled * keep, atol=1e-5)


def test_questions_take_turns_and_seeds_get_different_bills():
    first, second = (Questions(["compute", "audit", "find"], seed) for seed in (0, 1))
    assert [first[i]["kind"] for i in range(4)] == ["compute", "audit", "find", "compute"]
    assert first[0]["response"] == first[0]["response"] != second[0]["response"]


class Tokenizer(CharTokenizer):
    def batch_decode(self, tokens, skip_special_tokens=True):
        return ["".join(chr(t) for t in row if t != EOS) for row in tokens.tolist()]


class Colours:
    """Same question, different images. The right first letter depends on the image."""

    def __getitem__(self, i):
        colour, answer = (("red", "digit"), ("blue", "capital"))[i % 2]
        return {"question": "?", "kind": "toy", "answer": answer, "response": answer,
                "image": Image.new("RGB", (SIZE, SIZE), colour)}


def first_letter(text, kind, gold):
    return float(text[:1].isascii() and (text[:1].isdigit() if gold == "digit" else text[:1].isupper()))


def test_grpo_solves_a_toy_problem_from_rewards_alone(model, tmp_path):
    """Nobody shows the model a right answer. It has to find out which letters score."""
    with torch.no_grad():  # random output weights are so small that no letter could ever stand out
        model.lm.lm_head.weight *= 20
    frozen = copy.deepcopy(model.state_dict())
    trainer = GRPOTrainer(model, Tokenizer(), {**CFG, "out_dir": tmp_path}, CPU, Colours(),
                          first_letter, size=SIZE)
    start = trainer.rollout([Colours()[i] for i in range(16)])["rewards"].mean().item()
    trainer.fit()
    end = trainer.rollout([Colours()[i] for i in range(16)])["rewards"].mean().item()
    assert start < 0.4 and end > 0.8
    with lora_off(model):  # the reference model must not have moved
        assert all(torch.equal(v, frozen[k.replace(".base.", ".")])
                   for k, v in model.state_dict().items() if not k.endswith((".up", ".down")))
