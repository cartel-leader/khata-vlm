"""Put the finished runs of several methods into one results file.

python scripts/compare.py results/comparison.json before=runs/before grpo=runs/s0,runs/s1 ...
Folders after the comma are the same method with another seed. Every method is compared with grpo,
or with the first one if there is no grpo. Only test sets that every folder has are used.
minutes.dpo=77 adds GPU minutes that were spent before training, for example on sampling the answers.
"""
import json
import sys
from pathlib import Path

from khata.data.real import SETS
from khata.eval.compare import GROUPS, changes, difference, load_hits, summary

SPLITS = ("test", "ood_length", "ood_layout", "ood_values", "test_wide", "far_length", "far_names",
          "far_prices", "far_layout", *SETS)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main():
    out, methods = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[2:])
    earlier = {k.split(".")[1]: float(v) for k, v in methods.items() if k.startswith("minutes.")}
    methods = {name: v.split(",") for name, v in methods.items() if not name.startswith("minutes.")}
    splits = [s for s in SPLITS if all((Path(f) / f"answers_{s}.jsonl").exists()
                                       for folders in methods.values() for f in folders)]
    base = "grpo" if "grpo" in methods else next(iter(methods))
    hits = {name: {s: [load_hits(f, s) for f in folders] for s in splits}
            for name, folders in methods.items()}
    if all(s in splits for s in SETS):
        splits.append("all_photos")
        for runs in hits.values():
            runs["all_photos"] = [{q: hit for s in SETS for q, hit in runs[s][i].items()}
                                  for i in range(len(runs[splits[0]]))]
    photos = (*SETS, "all_photos")
    results = {"methods": {}, f"minus_{base}": {}}
    for name, folders in methods.items():
        train = [read_lines(Path(f) / "train.jsonl") for f in folders]
        results["methods"][name] = {
            "scores": {s: summary(hits[name][s]) for s in splits},
            "val": [read_lines(Path(f) / "val.jsonl") for f in folders],
            "train_minutes": [t[-1]["minutes"] for t in train if t]}
        if name in earlier:
            results["methods"][name]["minutes_before_training"] = earlier[name]
        if "before" in methods and name != "before":
            results["methods"][name]["changes"] = {
                s: {g: changes(hits[name][s], hits["before"][s], GROUPS[g]) for g in ("find", "compute", "audit")}
                for s in splits if s not in photos}
        if name != base:
            results[f"minus_{base}"][name] = {
                s: {g: difference(hits[name][s], hits[base][s], GROUPS[g])
                    for g in (("read",) if s in photos else ("find", "sums"))}
                for s in splits}
    out.write_text(json.dumps(results, indent=1))

    for s in splits:
        what = "read" if s in photos else "sums"
        print(f"\n{s:12}" + "".join(f"{g:>9}" for g in GROUPS) + f"   {what} minus {base}")
        for name, m in results["methods"].items():
            scores, gap = m["scores"][s], results[f"minus_{base}"].get(name, {}).get(s, {}).get(what, "")
            cells = [f"{scores[g]['accuracy']:9.1%}" if g in scores else " " * 9 for g in GROUPS]
            print(f"{name:12}" + "".join(cells), " ", gap)


if __name__ == "__main__":
    main()
