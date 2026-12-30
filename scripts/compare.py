"""Put the finished runs of several methods into one results file.

python scripts/compare.py results/comparison.json before=runs/before grpo=runs/s0,runs/s1 ...
Folders after the comma are the same method with another seed. Every method is compared with grpo.
"""
import json
import sys
from pathlib import Path

from khata.eval.compare import GROUPS, difference, load_hits, summary

SPLITS = ("test", "ood_length", "ood_layout", "ood_values", "india", "cord")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main():
    out, methods = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[2:])
    methods = {name: folders.split(",") for name, folders in methods.items()}
    hits = {name: {s: [load_hits(f, s) for f in folders] for s in SPLITS}
            for name, folders in methods.items()}
    results = {"methods": {}, "minus_grpo": {}}
    for name, folders in methods.items():
        train = [read_lines(Path(f) / "train.jsonl") for f in folders]
        results["methods"][name] = {
            "scores": {s: summary(hits[name][s]) for s in SPLITS},
            "val": [read_lines(Path(f) / "val.jsonl") for f in folders],
            "train_minutes": [t[-1]["minutes"] for t in train if t]}
        if name != "grpo":
            results["minus_grpo"][name] = {
                s: {g: difference(hits[name][s], hits["grpo"][s], GROUPS[g]) for g in ("find", "sums")}
                for s in SPLITS[:4]}
    out.write_text(json.dumps(results, indent=1))

    print(f"{'test':12}" + "".join(f"{g:>9}" for g in GROUPS) + "   sums minus grpo")
    for name, m in results["methods"].items():
        gap = results["minus_grpo"].get(name, {}).get("test", {}).get("sums", "")
        print(f"{name:12}" + "".join(f"{m['scores']['test'][g]['accuracy']:9.1%}" for g in GROUPS), " ", gap)


if __name__ == "__main__":
    main()
