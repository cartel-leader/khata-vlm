"""RLAIF: another model looks at the bill and says which of two answers is better.

python scripts/judge_answers.py --answers answers/s0/answers.jsonl --out judged/s0 --seed 0
Reads the file of scripts/sample_answers.py and writes judged.jsonl: the same answers, but the pairs
are the judge's choice. The judge never sees the right answer. Because we know it, we can count how
often the judge is right.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor

from khata.config import find, load_config
from khata.eval.checker import parse_answer
from khata.train.grpo import Questions
from khata.train.pairs import open_pairs

ASK = """This is a photo of a bill. Two people answered a question about it.
Question: {question}

Answer A: {a}

Answer B: {b}

Check the numbers against the photo. Whose final answer is right? Reply with one letter, A or B."""


def readable(text):
    """Without our tags, which the judge has never seen."""
    working = text.split("<answer>")[0].replace("<think>", "").replace("</think>", "").strip()
    return f"{working}\nFinal answer: {parse_answer(text)}" if working else f"Final answer: {parse_answer(text)}"


class Duels:
    """Every pair twice, with the order swapped, because judges often prefer the first answer."""

    def __init__(self, rows, questions, model):
        self.rows, self.questions = rows, questions
        self.processor = AutoProcessor.from_pretrained(model, padding_side="left")
        self.duels = [(n, pair) for n, r in enumerate(rows)
                      for pair in open_pairs(r["texts"], random.Random(f"judge-{r['id']}"))]

    def __len__(self):
        return 2 * len(self.duels)

    def __getitem__(self, i):
        n, (a, b) = self.duels[i // 2]
        a, b = (b, a) if i % 2 else (a, b)
        row, example = self.rows[n], self.questions[self.rows[n]["index"]]
        if example["id"] != row["id"]:
            raise ValueError(f"the stored answers belong to {row['id']}, not to {example['id']}")
        text = ASK.format(question=example["question"], a=readable(row["texts"][a]), b=readable(row["texts"][b]))
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
            add_generation_prompt=True)
        return prompt, example["image"]

    def collate(self, items):
        prompts, images = zip(*items)
        return self.processor(text=list(prompts), images=[[i] for i in images], padding=True, return_tensors="pt")


def report(rows, duels, votes):
    """How good is the judge? Only pairs with exactly one right answer can tell."""
    clear = right = steady = 0
    for (n, (a, b)), (first, second) in zip(duels, votes):
        truth = [rows[n]["rewards"][i] == 1 for i in (a, b)]
        steady += (first > 0) == (second < 0)
        if truth[0] != truth[1]:
            clear += 1
            right += (first - second > 0) == truth[0]
    return {"pairs": len(votes), "one_right_answer": clear, "judge_right": round(right / max(1, clear), 4),
            "same_choice_after_swap": round(steady / max(1, len(votes)), 4)}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="** in the path searches all folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="the seed the answers were sampled with")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first bills, for a trial")
    ap.add_argument("--max-minutes", type=float, default=60)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kinds = load_config(Path(__file__).resolve().parent.parent / "configs/grpo.yaml")["train"]["kinds"]
    rows = [json.loads(line) for line in Path(find(args.answers)).read_text().splitlines()][:args.limit]
    data = Duels(rows, Questions(kinds, args.seed), args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float16).to(device).eval()
    letters = [data.processor.tokenizer.encode(x, add_special_tokens=False)[0] for x in "AB"]

    votes, start = [], time.perf_counter()
    for step, batch in enumerate(DataLoader(data, args.batch, collate_fn=data.collate, num_workers=2), 1):
        batch = batch.to(device)
        logits = model(**batch, logits_to_keep=1).logits[:, -1, letters].float()
        if not logits.isfinite().all():
            raise ValueError("the judge returned numbers that are not finite")
        # Above 0: the answer shown as A is better.
        votes += (logits[:, 0] - logits[:, 1]).tolist()
        minutes = (time.perf_counter() - start) / 60
        if step % 50 == 0:
            print(json.dumps({"asked": len(votes), "of": len(data), "minutes": round(minutes, 2)}), flush=True)
        if minutes > args.max_minutes:
            break
    votes = list(zip(votes[::2], votes[1::2]))

    for r in rows:
        r["pairs"] = []
    for (n, (a, b)), (first, second) in zip(data.duels, votes):
        rows[n]["pairs"].append((a, b) if first - second > 0 else (b, a))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model, **report(rows, data.duels, votes),
              "minutes": round((time.perf_counter() - start) / 60, 2)}
    (out / "judge.json").write_text(json.dumps(result, indent=1))
    (out / "judged.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
