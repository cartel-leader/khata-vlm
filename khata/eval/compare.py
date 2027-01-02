"""Compare training methods on the same questions, averaged over seeds."""
import json
import random
from pathlib import Path

from khata.eval.checker import check
from khata.eval.metrics import interval

GROUPS = {"read": ("read",), "find": ("find",), "compute": ("compute",), "audit": ("audit",),
          "sums": ("compute", "audit")}


def load_hits(folder, split):
    """{(kind, id): 1.0 if the answer was right}, from the answers saved by evaluate_all."""
    lines = (Path(folder) / f"answers_{split}.jsonl").read_text().splitlines()
    return {(r["kind"], r["id"]): float(check(r["output"], r["kind"], r["gold"])["correct"])
            for r in map(json.loads, lines)}


def mean_over_seeds(runs):
    """Share of seeds that got each question right. Every run must have the same questions."""
    if any(r.keys() != runs[0].keys() for r in runs):
        raise ValueError("The runs did not answer the same questions")
    return {q: sum(r[q] for r in runs) / len(runs) for q in runs[0]}


def summary(runs):
    """Accuracy per question type: mean over seeds, each seed, and a 95% interval."""
    mean, out = mean_over_seeds(runs), {}
    for name, kinds in GROUPS.items():
        questions = [q for q in mean if q[0] in kinds]
        if questions:
            out[name] = {"n": len(questions),
                         "accuracy": round(sum(mean[q] for q in questions) / len(questions), 4),
                         "seeds": [round(sum(r[q] for q in questions) / len(questions), 4) for r in runs],
                         "ci95": [round(x, 4) for x in interval([mean[q] for q in questions])]}
    return out


def changes(runs, start, kinds):
    """What did training change? Mean number of questions per seed that it fixed and that it broke."""
    start = mean_over_seeds(start)
    pairs = [(r[q], start[q]) for r in runs for q in r if q[0] in kinds]
    return {"asked": len(pairs) // len(runs),
            "fixed": sum(now > was for now, was in pairs) / len(runs),
            "broken": sum(now < was for now, was in pairs) / len(runs)}


def difference(a, b, kinds, rounds=2000, seed=0):
    """How much better is a than b? Both answered the same questions, so resample the questions and
    keep each pair together. If 0 is outside the interval, the questions alone cannot explain it."""
    a, b = mean_over_seeds(a), mean_over_seeds(b)
    if a.keys() != b.keys():
        raise ValueError("The two methods did not answer the same questions")
    gaps = [a[q] - b[q] for q in a if q[0] in kinds]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(rounds))
    return {"gap": round(sum(gaps) / len(gaps), 4),
            "ci95": [round(means[int(0.025 * rounds)], 4), round(means[int(0.975 * rounds)], 4)]}
