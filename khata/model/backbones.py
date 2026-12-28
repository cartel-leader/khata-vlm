"""The two pretrained parts: SigLIP2 (sees) and SmolLM2 (writes)."""
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    SiglipVisionConfig,
    SiglipVisionModel,
)


def load_vision(name):
    """Vision half of SigLIP2. The checkpoint also holds a text encoder, which we do not need."""
    config = SiglipVisionConfig.from_pretrained(name)
    # The pooling head squeezes the image into one vector. We use all the patch vectors instead,
    # and parameters that never get a gradient break multi-GPU training.
    config.vision_use_head = False
    return SiglipVisionModel.from_pretrained(name, config=config).float()


def load_lm(name):
    # The file stores 16-bit weights. Training needs 32-bit ones: a tiny update added to a 16-bit
    # weight is often rounded away. Autocast still runs the heavy maths in 16-bit.
    return AutoModelForCausalLM.from_pretrained(name).float(), AutoTokenizer.from_pretrained(name)


def tiny_vision():
    """Random, very small version with the same interface, so tests run in milliseconds."""
    return SiglipVisionModel(SiglipVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, image_size=64, patch_size=16, vision_use_head=False))


def tiny_lm():
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256))


def count_params(module):
    return sum(p.numel() for p in module.parameters())
