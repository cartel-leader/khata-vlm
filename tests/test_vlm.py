from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from khata.data.collate import prompt_batch, to_pixels, training_batch
from khata.data.dataset import make_example
from khata.model.backbones import count_params, tiny_lm, tiny_vision
from khata.model.connector import pixel_shuffle
from khata.model.generate import generate
from khata.model.vlm import IGNORE, IMAGE_ID, KhataVLM, build_model

EOS, SIZE = 2, 64


class CharTokenizer:
    """One character = one token, so the tests need no download."""
    eos_token_id = EOS

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])


@pytest.fixture
def model():
    torch.manual_seed(0)
    return KhataVLM(tiny_vision(), tiny_lm()).eval()


def example(question="Total?", response="50", colour="red"):
    return {"question": question, "response": response, "image": Image.new("RGB", (SIZE, SIZE), colour)}


def prompts(model, examples):
    batch = prompt_batch(examples, CharTokenizer(), model.image_tokens, SIZE)
    return batch["input_ids"], batch["attention_mask"], model.encode_images(batch["pixels"])


def test_pixel_shuffle_keeps_neighbours_together():
    # A 4 x 4 grid of patches numbered 0..15. The first output token must hold the top-left square.
    x = torch.arange(16.0).view(1, 16, 1)
    out = pixel_shuffle(x, 2)
    assert out.shape == (1, 4, 4)
    assert out[0].tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]


def test_pixels_are_scaled_to_minus_one_and_one():
    x = to_pixels([Image.new("RGB", (8, 8), "black"), Image.new("RGB", (8, 8), "white")], 8)
    assert x.shape == (2, 3, 8, 8) and x[0].unique().item() == -1 and x[1].unique().item() == 1


def test_only_the_answer_is_scored():
    batch = training_batch([example(response="50"), example(response="1050")], CharTokenizer(), 4, SIZE)
    for row, mask, answer in zip(batch["labels"], batch["attention_mask"], ("50", "1050")):
        assert row[row != IGNORE].tolist() == [*map(ord, answer), EOS]
        assert (row[mask == 0] == IGNORE).all()
    assert (batch["input_ids"] == IMAGE_ID).sum(1).tolist() == [4, 4]


def test_image_features_land_on_the_placeholders(model):
    ids, _, features = prompts(model, [example(colour="red"), example(colour="blue")])
    embeds = model.embed(ids, features)
    spots = ids == IMAGE_ID
    assert torch.equal(embeds[spots], features.flatten(0, 1))
    assert torch.equal(embeds[~spots], model.lm.get_input_embeddings()(ids)[~spots])
    with pytest.raises(ValueError, match="placeholders"):
        model.embed(ids, features[:1])


def test_loss_matches_the_textbook_version(model):
    """Ours scores only the labelled positions. It must equal the loss computed over everything."""
    b = training_batch([example(), example("How many?", "1050")], CharTokenizer(), 4, SIZE)
    ours = model(b["input_ids"], b["attention_mask"], b["pixels"], b["labels"])
    embeds = model.embed(b["input_ids"], model.encode_images(b["pixels"]))
    logits = model.lm(inputs_embeds=embeds, attention_mask=b["attention_mask"]).logits
    full = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), b["labels"][:, 1:].flatten(),
                                             ignore_index=IGNORE)
    assert torch.isclose(ours, full, atol=1e-5)


def test_every_part_gets_a_gradient(model):
    b = training_batch([example(), example(colour="blue")], CharTokenizer(), 4, SIZE)
    model(**b).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert not missing


def test_cache_gives_the_same_answer_as_no_cache(model):
    # Compare log-probabilities, not only words: a small bug often leaves the top word unchanged.
    ids, mask, features = prompts(model, [example()])
    tokens, logps = generate(model, ids, mask, features, eos_id=-1, max_new_tokens=12)
    embeds = model.embed(ids, features)
    for token, logp in zip(tokens[0], logps[0]):
        expected = model.lm(inputs_embeds=embeds).logits[0, -1].log_softmax(-1)
        assert expected.argmax() == token
        assert torch.isclose(expected[token], logp, atol=1e-5)
        embeds = torch.cat([embeds, model.lm.get_input_embeddings()(token.view(1, 1))], dim=1)


def test_padding_does_not_change_the_answer(model):
    rows = [example("Total?"), example("Is this bill correct?", colour="blue")]
    tokens, logps = generate(model, *prompts(model, rows), eos_id=-1, max_new_tokens=10)
    for i, row in enumerate(rows):
        alone, alone_logp = generate(model, *prompts(model, [row]), eos_id=-1, max_new_tokens=10)
        assert torch.equal(tokens[i], alone[0])
        assert torch.allclose(logps[i], alone_logp[0], atol=1e-5)


def test_nothing_is_written_after_the_end_token(model):
    ids, mask, features = prompts(model, [example(), example("How many?", colour="blue")])
    free, _ = generate(model, ids, mask, features, eos_id=-1, max_new_tokens=8)
    stop = free[0, 2].item()  # pretend the third token of row 0 is the end token
    out, logp = generate(model, ids, mask, features, eos_id=stop, max_new_tokens=8)
    first = (out[0] == stop).nonzero()[0].item()
    assert (out[0, first:] == stop).all()
    assert (logp[0, first + 1:] == 0).all()


def test_dropping_finished_rows_keeps_every_row_on_its_own_prompt(model):
    """Random answers end at very different times. Recompute each one alone, without a cache."""
    rows = [example(q, colour=c) for q in ("Total?", "Is this bill correct?")
            for c in ("red", "blue", "white")] * 2
    ids, mask, features = prompts(model, rows)
    tokens, logps = generate(model, ids, mask, features, EOS, max_new_tokens=150, temperature=1.0)
    lengths = [(row == EOS).nonzero()[0].item() + 1 if (row == EOS).any() else 150 for row in tokens]
    assert len(set(lengths)) > 4  # otherwise nothing was dropped and this test proves nothing
    for i, n in enumerate(lengths):
        embeds = torch.cat([model.embed(ids[i:i + 1], features[i:i + 1])[:, mask[i] == 1],
                            model.lm.get_input_embeddings()(tokens[i:i + 1, :n])], dim=1)
        logp = model.lm(inputs_embeds=embeds).logits[0, -n - 1:-1].log_softmax(-1)
        assert torch.allclose(logp.gather(1, tokens[i, :n, None])[:, 0], logps[i, :n], atol=1e-5)
        assert (tokens[i, n:] == EOS).all() and (logps[i, n:] == 0).all()


def test_can_learn_to_tell_images_apart(model):
    """Same question, different images: only a model that uses the image can get these right."""
    rows = [example(response=r, colour=c) for r, c in
            [("50", "red"), ("7", "blue"), ("123", "white"), ("ok", "black")]]
    b = training_batch(rows, CharTokenizer(), 4, SIZE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = model(**b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    out, _ = generate(model, *prompts(model, rows), eos_id=EOS, max_new_tokens=5)
    text = ["".join(chr(t) for t in row if t != EOS) for row in out.tolist()]
    assert text == [r["response"] for r in rows]


@pytest.mark.weights
def test_real_model_size_and_precision():
    model, tokenizer = build_model({"vision": "google/siglip2-base-patch16-512",
                                    "lm": "HuggingFaceTB/SmolLM2-135M-Instruct", "shuffle": 2})
    assert count_params(model) == 222_717_504
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert tokenizer.convert_ids_to_tokens(IMAGE_ID) == "<empty_output>"
    rows = [make_example("train", i) for i in range(2)]
    b = training_batch(rows, tokenizer, model.image_tokens)
    assert (b["input_ids"] == IMAGE_ID).sum(1).tolist() == [256, 256]
    with torch.no_grad():
        assert 0 < model(**b).item() < 20
