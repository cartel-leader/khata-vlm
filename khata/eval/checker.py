"""Decide whether an answer is right. RL will optimise against this file, so it must be strict."""
import re

NUMBER = r"(?:rs\.?\s*)?([0-9][0-9,]*(?:\.[0-9]{1,2})?)"


def parse_answer(text):
    """Text inside the answer tag, or None unless there is exactly one tag."""
    found = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return found[0].strip() if len(found) == 1 else None


def to_paise(s):
    """'1,250.5' -> 125050, or None if s is anything more than a single number."""
    m = re.fullmatch(NUMBER, s.strip().lower())
    if not m:
        return None
    rupees, _, paise = m[1].replace(",", "").partition(".")
    return int(rupees) * 100 + int(paise.ljust(2, "0") or 0)


def parse_verdict(s):
    """('correct', 0), ('overcharged', paise), ('undercharged', paise) or None."""
    s = s.strip().lower().rstrip(".")
    if s == "correct":
        return "correct", 0
    m = re.fullmatch(r"(overcharged|undercharged) by (.+)", s)
    amount = to_paise(m[2]) if m else None
    return (m[1], amount) if amount is not None else None


def check(text, kind, gold):
    """Returns valid (could be parsed), correct, and verdict (audit only)."""
    answer = parse_answer(text)
    parse = parse_verdict if kind == "audit" else to_paise
    value = parse(answer) if answer is not None else None
    result = {"valid": value is not None, "correct": value is not None and value == parse(gold)}
    if kind == "audit":
        result["verdict"] = value[0] if value else "invalid"
    return result
