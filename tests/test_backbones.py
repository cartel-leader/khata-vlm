import pytest
import torch
from transformers import SiglipVisionModel

from khata.model.backbones import count_params, load_lm, load_vision, tiny_lm, tiny_vision


def test_tiny_models_have_the_expected_interface():
    patches = tiny_vision()(pixel_values=torch.randn(2, 3, 64, 64)).last_hidden_state
    assert patches.shape == (2, 16, 32)  # (64 / 16) ** 2 patches
    logits = tiny_lm()(inputs_embeds=torch.randn(2, 5, 24)).logits
    assert logits.shape == (2, 5, 128)


@pytest.mark.weights
def test_real_vision_encoder():
    name = "google/siglip2-base-patch16-512"
    # Shapes alone would also pass with random weights, so check nothing was left uninitialised.
    _, info = SiglipVisionModel.from_pretrained(name, output_loading_info=True)
    assert not info["missing_keys"]

    model = load_vision(name).eval()
    with torch.no_grad():
        out = model(pixel_values=torch.zeros(1, 3, 512, 512)).last_hidden_state
    assert out.shape == (1, 1024, 768)
    assert count_params(model) == 86_433_024


@pytest.mark.weights
def test_real_language_model_knows_something():
    lm, tok = load_lm("HuggingFaceTB/SmolLM2-135M-Instruct")
    ids = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        next_id = lm(ids).logits[0, -1].argmax().item()
    assert "Paris" in tok.decode(next_id)
    assert lm.config.hidden_size == 576
