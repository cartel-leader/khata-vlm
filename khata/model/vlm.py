"""The whole model: vision encoder -> connector -> language model."""
import torch
import torch.nn.functional as F
from torch import nn

from khata.model.backbones import load_lm, load_vision
from khata.model.connector import Connector

# SmolLM2 has reserved tokens it never needs for our text. We borrow one (<empty_output>) to mark
# where image tokens go, so the vocabulary does not have to grow.
IMAGE_ID = 16
IGNORE = -100


class KhataVLM(nn.Module):
    def __init__(self, vision, lm, shuffle=2):
        super().__init__()
        self.vision = vision
        self.lm = lm
        self.connector = Connector(vision.config.hidden_size, lm.config.hidden_size, shuffle)
        side = vision.config.image_size // vision.config.patch_size
        self.image_tokens = (side // shuffle) ** 2

    def encode_images(self, pixels):
        """(batch, 3, 512, 512) -> (batch, 256, 576)"""
        return self.connector(self.vision(pixel_values=pixels).last_hidden_state)

    def embed(self, input_ids, image_features):
        """Look up the text embeddings, then replace the placeholders with image features."""
        embeds = self.lm.get_input_embeddings()(input_ids)
        spots = input_ids == IMAGE_ID
        if spots.sum() != image_features.shape[0] * image_features.shape[1]:
            raise ValueError("number of placeholders does not match the number of image tokens")
        embeds = embeds.clone()
        embeds[spots] = image_features.flatten(0, 1).to(embeds.dtype)
        return embeds

    def forward(self, input_ids, attention_mask, pixels, labels):
        """Average loss over the answer tokens."""
        embeds = self.embed(input_ids, self.encode_images(pixels))
        hidden = self.lm.model(inputs_embeds=embeds, attention_mask=attention_mask,
                               position_ids=positions(attention_mask)).last_hidden_state
        # Position t predicts token t + 1, so inputs drop the last step and labels drop the first.
        hidden, targets = hidden[:, :-1], labels[:, 1:]
        keep = targets != IGNORE
        # Scoring 49,152 words is only needed where there is a label. This saves a lot of memory.
        logits = self.lm.lm_head(hidden[keep])
        return F.cross_entropy(logits.float(), targets[keep])


def positions(attention_mask):
    """0, 1, 2, ... counted from the first real token, so padding does not shift anything."""
    return (attention_mask.cumsum(-1) - 1).clamp(min=0)


def build_model(cfg):
    """Returns the model with pretrained parts and a new connector, plus the tokenizer."""
    lm, tokenizer = load_lm(cfg["lm"])
    torch.manual_seed(cfg.get("seed", 0))
    return KhataVLM(load_vision(cfg["vision"]), lm, cfg["shuffle"]), tokenizer
