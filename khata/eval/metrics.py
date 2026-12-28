"""Scores per question type, with bootstrap confidence intervals."""
import random

from khata.eval.checker import check, parse_verdict

VERDICTS = ["correct", "overcharged", "undercharged"]


def macro_f1(pairs):
    """Average F1 over the three verdicts, so the common class cannot hide the rare ones."""
    scores = []
    for v in VERDICTS:
        tp = sum(p == v and g == v for p, g in pairs)
        wrong = sum((p == v) != (g == v) for p, g in pairs)
        scores.append(2 * tp / (2 * tp + wrong) if tp else 0.0)
    return sum(scores) / len(scores)


def interval(values, rounds=1000, seed=0):
    """95% bootstrap interval: resample the answers many times and look at the spread."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def score(records):
    """records: dicts with kind, gold and output (the raw model text)."""
    out = {}
    for kind in ("read", "find", "compute", "audit"):
        rows = [r for r in records if r["kind"] == kind]
        if not rows:
            continue
        results = [check(r["output"], kind, r["gold"]) for r in rows]
        hits = [float(c["correct"]) for c in results]
        out[kind] = {"n": len(rows), "accuracy": sum(hits) / len(hits), "ci95": interval(hits),
                     "valid": sum(c["valid"] for c in results) / len(rows)}
        if kind == "audit":
            pairs = [(c["verdict"], parse_verdict(r["gold"])[0]) for c, r in zip(results, rows)]
            out[kind]["verdict_f1"] = macro_f1(pairs)
    return out
