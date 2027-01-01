"""Score an existing small VLM on our test sets without any training (zero-shot).

It never learned our answer format, so its free text is read generously. If the reply opens
with a number we take that one, otherwise the last number, or the verdict words for an audit.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from khata.data.dataset import KINDS, make_example
from khata.data.real import load_real, rupiah
from khata.eval.metrics import score

HINTS = {
    "read": "Reply with only the value.",
    "find": "Reply with only the value.",
    "compute": "Multiply quantity by rate for each item, add them, add GST, then give the total.",
    "audit": "Recompute the total from quantity, rate and GST and compare it with the printed total. "
             "Finish with exactly one of: correct, overcharged by <amount>, undercharged by <amount>.",
}


NUMBER = r"\d[\d,]*(?:\.\d{1,2})?"


def as_our_format(text, kind):
    text = text.lower()
    numbers = re.findall(NUMBER, text)
    last = numbers[-1].rstrip(",") if numbers else ""
    if kind != "audit":
        opening = re.match(rf"\W*(?:rs\.?\s*)?({NUMBER})", text)
        # A working such as "2 x 180 = 360" also opens with a number, so compute uses the last one.
        value = opening[1].rstrip(",") if opening and kind in ("read", "find") else last
        return f"<answer>{value}</answer>"
    verdicts = re.findall(r"overcharged|undercharged|incorrect|not correct|correct", text)
    verdict = verdicts[-1] if verdicts else ""
    if verdict in ("overcharged", "undercharged"):
        return f"<answer>{verdict} by {last}</answer>"
    return f"<answer>{verdict}</answer>"


@torch.no_grad()
def answer(model, processor, examples, device, batch):
    outputs = []
    for i in range(0, len(examples), batch):
        part = examples[i:i + batch]
        prompts = [processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"},
                                          {"type": "text", "text": f"{e['question']} {HINTS[e['kind']]}"}]}],
            add_generation_prompt=True) for e in part]
        inputs = processor(text=prompts, images=[[e["image"]] for e in part], return_tensors="pt",
                           padding=True).to(device, dtype=model.dtype)
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        outputs += processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-256M-Instruct")
    ap.add_argument("--n", type=int, default=150, help="examples per question type")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--splits", default="test", help="comma separated")
    ap.add_argument("--real", default="india,cord", help="sets of real photos, comma separated")
    ap.add_argument("--out", default="baseline.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float16).to(device).eval()

    root = os.path.join(os.environ.get("KHATA_ROOT", "."), "data/real")
    sets = {s: [make_example(s, i, kind) for kind in KINDS for i in range(args.n)]
            for s in filter(None, args.splits.split(","))}
    for name in filter(None, args.real.split(",")):
        sets[name] = load_real(name, root)[:args.n]

    result = {"model": args.model, "device": device}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for name, examples in sets.items():
        start = time.perf_counter()
        texts = answer(model, processor, examples, device, args.batch)
        if name == "cord":
            texts = [rupiah(t) for t in texts]
        records = [{"id": e["id"], "kind": e["kind"], "question": e["question"], "gold": e["answer"],
                    "raw": t, "output": as_our_format(t, e["kind"])} for e, t in zip(examples, texts)]
        result[name] = {**score(records), "seconds": round(time.perf_counter() - start, 1)}
        print(name, json.dumps(result[name]))
        # Saved after every set, so a crash does not lose the earlier ones.
        Path(args.out).write_text(json.dumps(result, indent=2))
        Path(args.out).with_name(f"baseline_{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records))


if __name__ == "__main__":
    main()
