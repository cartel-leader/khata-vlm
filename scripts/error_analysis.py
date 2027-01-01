"""Count why compute and audit answers were wrong.

python scripts/error_analysis.py results/errors.json before=runs/before grpo=runs/s0,runs/s1 ...
"""
import json
import sys
from collections import Counter
from pathlib import Path

from khata.data.dataset import SPLITS, make_example
from khata.eval.checker import check
from khata.eval.errors import KINDS, first_mistake


def count(folder, split):
    reasons, asked = Counter(), 0
    for r in map(json.loads, (Path(folder) / f"answers_{split}.jsonl").read_text().splitlines()):
        if r["kind"] not in ("compute", "audit"):
            continue
        asked += 1
        if not check(r["output"], r["kind"], r["gold"])["correct"]:
            # The same bill can be made again from its number.
            bill = make_example(split, int(r["id"].split("-")[-1]), r["kind"], with_image=False)
            reasons[first_mistake(bill["response"], r["output"])] += 1
    kinds = Counter()
    for reason, n in reasons.items():
        kinds[KINDS[reason]] += n
    return {"asked": asked, "wrong": reasons.total(), "kinds": dict(kinds.most_common()),
            "reasons": dict(reasons.most_common())}


def main():
    out, methods = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[2:])
    folders = {name: [Path(f) for f in value.split(",")] for name, value in methods.items()}
    splits = [s for s in SPLITS if s != "train" and all((f / f"answers_{s}.jsonl").exists()
                                                        for fs in folders.values() for f in fs)]
    results = {name: {s: [count(f, s) for f in fs] for s in splits} for name, fs in folders.items()}
    out.write_text(json.dumps(results, indent=1))
    for name, splits in results.items():
        for split, seeds in splits.items():
            for s in seeds:
                print(f"{name:12}{split:12}{s['wrong']:4} of {s['asked']} wrong  {s['kinds']}  {s['reasons']}")


if __name__ == "__main__":
    main()
