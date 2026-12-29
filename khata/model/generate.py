"""Write an answer one token at a time, with a KV cache."""
import torch

from khata.model.vlm import positions


@torch.no_grad()
def generate(model, input_ids, attention_mask, image_features, eos_id, max_new_tokens=480,
             temperature=0.0):
    """Prompts must be padded on the left. temperature 0 always takes the most likely token.

    Returns the new tokens and the log-probability of each one, both (batch, new_tokens).
    After a row ends, the rest of it is filled with eos_id and log-probability 0.
    """
    step = {"inputs_embeds": model.embed(input_ids, image_features)}
    position = positions(attention_mask)
    cache, new, new_logp = None, [], []
    n, device = len(input_ids), input_ids.device
    done = torch.zeros(n, dtype=torch.bool, device=device)
    rows = torch.arange(n, device=device)  # which prompt each row of the shrinking batch belongs to

    for _ in range(max_new_tokens):
        # First pass: the whole prompt. After that only the newest token goes in, because the
        # cache already holds the keys and values of everything before it.
        out = model.lm(**step, attention_mask=attention_mask, position_ids=position,
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logp = (out.logits[:, -1].float() / (temperature or 1.0)).log_softmax(-1)
        token = logp.argmax(-1) if temperature == 0 else torch.multinomial(logp.exp(), 1).squeeze(1)
        token = token.masked_fill(done, eos_id)
        chosen = logp.gather(1, token[:, None]).squeeze(1).masked_fill(done, 0.0)
        new.append(token.new_full((n,), eos_id).index_copy(0, rows, token))
        new_logp.append(chosen.new_zeros(n).index_copy(0, rows, chosen))
        done |= token == eos_id
        if done.all():
            break
        position = position[:, -1:] + 1
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones(len(token), 1)], dim=1)
        if done.sum() * 4 >= len(done):
            # Short answers end early. Drop their rows, or the GPU keeps working on nothing.
            keep = (~done).nonzero().squeeze(1)
            cache.batch_select_indices(keep)
            token, position, attention_mask = token[keep], position[keep], attention_mask[keep]
            rows, done = rows[keep], done[keep]
        step = {"input_ids": token[:, None]}
    return torch.stack(new, dim=1), torch.stack(new_logp, dim=1)


def decode(tokens, tokenizer):
    return tokenizer.batch_decode(tokens, skip_special_tokens=True)
