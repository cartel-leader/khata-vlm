import torch

from khata.model.backbones import tiny_lm, tiny_vision
from khata.model.lora import add_lora, lora_off, merge_lora
from khata.model.vlm import KhataVLM


def test_lora_starts_as_the_same_model_and_merges_exactly():
    torch.manual_seed(0)
    model = KhataVLM(tiny_vision(), tiny_lm()).eval()
    x = torch.randn(1, 5, 24)
    before, keys = model.lm(inputs_embeds=x).logits, list(model.state_dict())
    params = add_lora(model, rank=4, alpha=8)
    assert torch.equal(model.lm(inputs_embeds=x).logits, before)
    assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in params}

    with torch.no_grad():
        for p in params:
            p += 0.1 * torch.randn_like(p)
    trained = model.lm(inputs_embeds=x).logits
    assert not torch.allclose(trained, before, atol=1e-3)
    with lora_off(model):
        assert torch.equal(model.lm(inputs_embeds=x).logits, before)
    merge_lora(model)
    assert torch.allclose(model.lm(inputs_embeds=x).logits, trained, atol=1e-5)
    assert list(model.state_dict()) == keys
