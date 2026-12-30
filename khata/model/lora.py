"""LoRA: freeze a big weight matrix and learn a small correction next to it."""
from contextlib import contextmanager

import torch
from torch import nn


class LoRALinear(nn.Module):
    """output = frozen(x) + scale * up(down(x))

    A 576 x 576 matrix has 331,776 numbers. With rank 16, down (16 x 576) and up (576 x 16) have
    18,432 together.
    """

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        # Starting at zero means the model begins exactly as it was.
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.normal_(self.down, std=base.in_features ** -0.5)
        self.scale, self.on = alpha / rank, True

    def forward(self, x):
        out = self.base(x)
        return out + (x @ self.down.T @ self.up.T) * self.scale if self.on else out


def layers(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def add_lora(model, rank, alpha):
    """Freeze the whole model and add LoRA to every linear layer inside the language model.

    Returns only the new parameters, which are the only ones that will be trained.
    """
    model.requires_grad_(False)
    for block in model.lm.model.layers:
        for parent in (block.self_attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, LoRALinear(child, rank, alpha))
    return nn.ParameterList(p for layer in layers(model) for p in (layer.down, layer.up))


@contextmanager
def lora_off(model):
    """Inside this block the model behaves as it did before RL. That is our reference model."""
    for layer in layers(model):
        layer.on = False
    try:
        yield
    finally:
        for layer in layers(model):
            layer.on = True


@torch.no_grad()
def merge_lora(model):
    """Add the corrections into the weights, so the result is a normal model with no extra cost."""
    for block in model.lm.model.layers:
        for parent in (block.self_attn, block.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    child.base.weight += child.up @ child.down * child.scale
                    setattr(parent, name, child.base)
