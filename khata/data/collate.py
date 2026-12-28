"""Turn examples into tensors: pixels, token ids, attention mask and labels."""
import numpy as np
import torch

from khata.model.vlm import IGNORE, IMAGE_ID


def to_pixels(images, size=512):
    """PIL images -> float tensor in [-1, 1], the range SigLIP2 was trained with."""
    arrays = [np.asarray(im if im.size == (size, size) else im.resize((size, size)), np.float32)
              for im in images]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2) / 127.5 - 1


def prompt_ids(question, tokenizer, image_tokens):
    def ids(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    return (ids("<|im_start|>user\n") + [IMAGE_ID] * image_tokens
            + ids(f"{question}<|im_end|>\n<|im_start|>assistant\n"))


def pad(rows, value, left):
    width = max(map(len, rows))
    fill = [[value] * (width - len(r)) for r in rows]
    return torch.tensor([f + r if left else r + f for r, f in zip(rows, fill)])


def training_batch(examples, tokenizer, image_tokens, size=512):
    """Prompt + answer, padded on the right. Only the answer gets labels."""
    ids, labels = [], []
    for e in examples:
        prompt = prompt_ids(e["question"], tokenizer, image_tokens)
        # The end token is part of the answer: the model must learn to stop.
        answer = tokenizer(e["response"], add_special_tokens=False).input_ids
        answer = [*answer, tokenizer.eos_token_id]
        ids.append(prompt + answer)
        labels.append([IGNORE] * len(prompt) + answer)
    return {"input_ids": pad(ids, tokenizer.eos_token_id, left=False),
            "attention_mask": pad([[1] * len(r) for r in ids], 0, left=False),
            "labels": pad(labels, IGNORE, left=False),
            "pixels": to_pixels([e["image"] for e in examples], size)}


def prompt_batch(examples, tokenizer, image_tokens, size=512):
    """Prompt only, padded on the left, so every row continues from its last real token."""
    ids = [prompt_ids(e["question"], tokenizer, image_tokens) for e in examples]
    return {"input_ids": pad(ids, tokenizer.eos_token_id, left=True),
            "attention_mask": pad([[1] * len(r) for r in ids], 0, left=True),
            "pixels": to_pixels([e["image"] for e in examples], size)}
