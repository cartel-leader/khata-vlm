"""Measure how fast one GPU runs each part of our training, in about two minutes.

Speed and memory do not depend on the weight values, so models are created with random
weights. Nothing is downloaded, and GPU time is spent only on measuring.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM, SiglipVisionConfig, SiglipVisionModel

IMAGE_TOKENS, PROMPT, ANSWER, GROUP = 256, 40, 120, 8


def build(device, layers):
    vision = SiglipVisionModel(SiglipVisionConfig(
        hidden_size=768, intermediate_size=3072, num_hidden_layers=min(12, layers),
        num_attention_heads=12, image_size=512, patch_size=16, vision_use_head=False))
    lm = LlamaForCausalLM(LlamaConfig(
        vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=min(30, layers),
        num_attention_heads=9, num_key_value_heads=3, max_position_embeddings=8192,
        tie_word_embeddings=True))
    connector = torch.nn.Linear(768 * 4, 576)
    return vision.to(device), connector.to(device), lm.to(device)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(fn, device, seconds):
    """Run fn repeatedly for about `seconds`, after one warm-up call. Returns seconds per call."""
    fn()
    sync(device)
    start, calls = time.perf_counter(), 0
    while calls < 3 or time.perf_counter() - start < seconds:
        fn()
        sync(device)
        calls += 1
        if time.perf_counter() - start > 3 * seconds:
            break
    return (time.perf_counter() - start) / calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 layers, tiny batch: only checks the code")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--out", default="speed_test.json")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    batch, groups = (2, 1) if args.smoke else (8, 8)
    seconds = 1 if args.smoke else args.seconds
    vision, connector, lm = build(device, layers=2 if args.smoke else 99)
    params = [*vision.parameters(), *connector.parameters(), *lm.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-6)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    def amp():
        return torch.autocast(device, dtype=torch.float16, enabled=device != "cpu")

    images = torch.randn(batch, 3, 512, 512, device=device)
    text = torch.randint(0, 49152, (batch, PROMPT + ANSWER), device=device)

    def encode(images):
        patches = vision(pixel_values=images).last_hidden_state
        return connector(patches.reshape(len(images), IMAGE_TOKENS, 768 * 4))

    def sft_step(train_vision):
        vision.requires_grad_(train_vision)
        with amp():
            embeds = torch.cat([encode(images), lm.get_input_embeddings()(text)], dim=1)
            logits = lm(inputs_embeds=embeds).logits[:, IMAGE_TOKENS:-1]
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), text[:, 1:].flatten())
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    rollouts = groups * GROUP
    prompt_embeds = torch.randn(rollouts, IMAGE_TOKENS + PROMPT, 576, device=device)
    new_tokens = 10 if args.smoke else ANSWER

    @torch.no_grad()
    def generate():
        with amp():
            out = lm(inputs_embeds=prompt_embeds, use_cache=True, logits_to_keep=1)
            for _ in range(new_tokens - 1):
                next_id = out.logits[:, -1:].argmax(-1)
                out = lm(input_ids=next_id, past_key_values=out.past_key_values, use_cache=True)

    def grpo_update():
        # Same 64 answers, 8 at a time: 16 at a time ran out of memory on a 16 GB T4.
        for chunk in torch.randn(rollouts, IMAGE_TOKENS + PROMPT + ANSWER, 576, device=device).split(8):
            with amp():
                logits = lm(inputs_embeds=chunk, logits_to_keep=ANSWER).logits
                loss = logits.float().log_softmax(-1)[..., 0].mean()
            scaler.scale(loss).backward()
        opt.zero_grad(set_to_none=True)

    result = {"device": torch.cuda.get_device_name() if device == "cuda" else device,
              "gpu_count": torch.cuda.device_count(), "torch": torch.__version__, "smoke": args.smoke}
    t0 = time.perf_counter()

    def record(**values):
        # Saved after every measurement, so a crash does not lose the earlier ones.
        result.update({k: round(v, 3) for k, v in values.items()})
        if device == "cuda":
            result["peak_gb_after_" + next(iter(values))] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            torch.cuda.reset_peak_memory_stats()
        result["test_took_s"] = round(time.perf_counter() - t0, 1)
        Path(args.out).write_text(json.dumps(result, indent=2))

    record(sft_full_samples_per_s=batch / timed(lambda: sft_step(True), device, seconds))
    record(sft_connector_samples_per_s=batch / timed(lambda: sft_step(False), device, seconds))
    rollout_s = timed(generate, device, seconds)
    record(rollout_s=rollout_s, rollout_tokens_per_s=rollouts * new_tokens / rollout_s)
    update_s = timed(grpo_update, device, seconds)
    # Two updates' worth: the policy and the frozen reference, rounded up.
    record(grpo_update_s=update_s, grpo_step_s=rollout_s + 2 * update_s)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
