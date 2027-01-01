"""Let the model answer every question of a test set, then score the answers."""
import json
import time

import torch
from torch.utils.data import DataLoader

from khata.data.collate import prompt_batch
from khata.data.dataset import KINDS, Bills
from khata.data.mix import validation
from khata.data.real import SETS, load_real, rupiah
from khata.dist import gather
from khata.eval.checker import check
from khata.eval.metrics import score
from khata.model.generate import decode, generate


@torch.no_grad()
def answer_all(model, tokenizer, dataset, n, device, rank=0, world=1, batch_size=64, workers=2,
               max_new_tokens=480, size=512):
    """Each GPU answers its share. Returns one record per question."""
    rows = []
    loader = DataLoader(dataset, batch_size, sampler=range(n)[rank::world], collate_fn=list,
                        num_workers=workers)
    for examples in loader:
        batch = prompt_batch(examples, tokenizer, model.image_tokens, size)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            tokens, _ = generate(model, batch["input_ids"], batch["attention_mask"],
                                 model.encode_images(batch["pixels"]), tokenizer.eos_token_id,
                                 max_new_tokens)
        rows += [{"id": e["id"], "kind": e["kind"], "question": e["question"], "gold": e["answer"],
                  "output": t} for e, t in zip(examples, decode(tokens, tokenizer))]
    return gather(rows)


def evaluate_split(model, tokenizer, split, n, device, **kw):
    """n questions of each type. One type at a time, so short answers do not wait for long ones."""
    records = [r for kind in KINDS
               for r in answer_all(model, tokenizer, Bills(split, kind), n, device, **kw)]
    return score(records), records


def evaluate_real(model, tokenizer, name, root, device, **kw):
    examples = load_real(name, root)
    records = answer_all(model, tokenizer, examples, len(examples), device, **kw)
    if name == "cord":
        records = [{**r, "output": rupiah(r["output"])} for r in records]
    return score(records), records


def evaluate_photos(model, tokenizer, path, device, **kw):
    """Share of right totals on the held-out training photos, for every source."""
    examples = validation(path)
    records = answer_all(model, tokenizer, examples, len(examples), device, **kw)
    hits = {}
    for r in records:
        source = r["id"].split("-")[0]
        output = rupiah(r["output"]) if source == "cord" else r["output"]
        hits.setdefault(source, []).append(check(output, "read", r["gold"])["correct"])
    return {source: round(sum(h) / len(h), 4) for source, h in sorted(hits.items())}


def evaluate_all(model, tokenizer, counts, real, out, device, rank=0, **kw):
    """Score every test set. Call this once, at the end of a run."""
    results = {}
    sets = counts.get("sets") or {"test": counts["test"], "ood_length": counts["ood"],
                                  "ood_layout": counts["ood"], "ood_values": counts["ood"]}
    kw["max_new_tokens"] = counts.get("max_new_tokens", 480)
    for name in (*sets, *SETS):
        if name in counts.get("skip", ()):
            continue
        start = time.perf_counter()
        if name in SETS:
            if not (real / name).exists():
                continue
            scores, records = evaluate_real(model, tokenizer, name, real, device, rank=rank, **kw)
        else:
            scores, records = evaluate_split(model, tokenizer, name, sets[name], device, rank=rank, **kw)
        results[name] = scores
        if rank == 0:
            print(name, round(time.perf_counter() - start), "s", json.dumps(scores), flush=True)
            # Saved after every set, so a crash does not lose the earlier ones.
            (out / "final.json").write_text(json.dumps(results, indent=2))
            (out / f"answers_{name}.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    return results
