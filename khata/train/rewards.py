"""Score one answer. The bill is generated, so the exact right answer is always known."""
from khata.eval.checker import check, parse_verdict


def reward(text, kind, gold):
    """1.0 exact, 0.2 right verdict but wrong amount, 0.1 readable but wrong, 0 unreadable."""
    result = check(text, kind, gold)
    if result["correct"]:
        return 1.0
    if kind == "audit" and result["verdict"] == parse_verdict(gold)[0]:
        return 0.2
    return 0.1 if result["valid"] else 0.0
