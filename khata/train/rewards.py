"""Score one answer. The bill is generated, so the exact right answer is always known."""
import re

from khata.data.bill import half_gst, money
from khata.eval.checker import check, parse_verdict, to_paise


def reward(text, kind, gold):
    """1.0 exact, 0.2 right verdict but wrong amount, 0.1 readable but wrong, 0 unreadable."""
    result = check(text, kind, gold)
    if result["correct"]:
        return 1.0
    if kind == "audit" and result["verdict"] == parse_verdict(gold)[0]:
        return 0.2
    return 0.1 if result["valid"] else 0.0


AMOUNT = r"(\d+(?:\.\d\d)?)"


def right_lines(lines, bill):
    """Check every line of the working against the bill. Returns True or False for each one.

    Each line is judged on its own: after one misread price, the sums that follow can still be right.
    """
    items = {(i.name, i.qty, i.rate) for i in bill.items}
    rows = {f"{i.name}: qty {i.qty}, rate {money(i.rate)}, amount {money(i.amount)}" for i in bill.items}
    known, last, verdicts = set(), 0, []  # amounts the working has already found
    for line in lines:
        right, result = line in rows, None
        if m := re.fullmatch(rf"(.+) (\d+)x{AMOUNT}={AMOUNT}", line):
            qty, rate, result = int(m[2]), to_paise(m[3]), to_paise(m[4])
            right = (m[1], qty, rate) in items and qty * rate == result
        elif m := re.fullmatch(rf"{AMOUNT}([+-]){AMOUNT}={AMOUNT}", line):
            a, b, result = to_paise(m[1]), to_paise(m[3]), to_paise(m[4])
            right = a in known and b in known and (a + b if m[2] == "+" else a - b) == result
        elif m := re.fullmatch(rf"CGST ([\d.]+)%={AMOUNT}", line):
            result = to_paise(m[2])
            right = m[1] == f"{bill.gst / 2:g}" and half_gst(last, bill.gst) == result
        elif m := re.fullmatch(rf"printed {AMOUNT}", line):
            result = to_paise(m[1])
            right = result == bill.total
        if result is not None:
            known.add(result)
            last = result
        verdicts.append(right)
    return verdicts


def step_reward(text, kind, gold, bill, needed):
    """60% for the final answer, 40% for the share of right lines. needed: lines of a full solution.

    A right answer always scores higher than a wrong one, however good the working looks.
    """
    final = reward(text, kind, gold)
    if final == 0 or needed == 0:
        return final
    think = re.fullmatch(r"\s*<think>(.*?)</think>\s*<answer>.*", text, re.DOTALL)
    lines = think[1].split("; ") if think else []
    # A line counts once, and extra or missing lines cost points. So easy filler lines do not pay.
    right = {line for line, ok in zip(lines, right_lines(lines, bill)) if ok}
    return round(0.6 * final + 0.4 * len(right) / max(len(lines), needed), 4)
