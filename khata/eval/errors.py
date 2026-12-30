"""Why was a sum wrong? Find the first step of the model's working that changes a number.

Later mistakes are often only the first one carried along, so only the first one counts.
A skipped or repeated item comes before everything else, because it shifts all later rows.
A wrong item name is ignored, because it does not change the total.
"""
import re

ROW = re.compile(r".* (\d+)x([\d.]+)=([\d.]+)")
SUM = re.compile(r"([\d.]+)([+-])([\d.]+)=([\d.]+)")
KINDS = {  # the kind of mistake behind each reason
    "quantity": "misread", "rate": "misread", "GST rate": "misread", "printed total": "misread",
    "number of items": "wrong items", "product": "wrong sum", "adding": "wrong sum",
    "GST amount": "wrong sum", "difference": "wrong sum", "number copied wrongly": "wrong sum",
    "answer does not follow": "wrong answer", "no working": "no working"}


def steps(text):
    found = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    return found[1].split("; ") if found else []


def first_mistake(right, wrote):
    """Both are full answers: the correct one and the model's. Returns a key of KINDS."""
    right, wrote = steps(right), steps(wrote)
    if not wrote:
        return "no working"
    if sum(bool(ROW.fullmatch(s)) for s in right) != sum(bool(ROW.fullmatch(s)) for s in wrote):
        return "number of items"
    for good, step in zip(right, wrote):
        a, b = ROW.fullmatch(good), ROW.fullmatch(step)
        if a and b:
            for i, reason in enumerate(("quantity", "rate", "product"), 1):
                if a[i] != b[i]:
                    return reason
        elif good != step:
            if good.startswith("CGST"):
                return "GST amount" if good.split("=")[0] == step.split("=")[0] else "GST rate"
            if good.startswith("printed") and step.startswith("printed"):
                return "printed total"
            a, b = SUM.fullmatch(good), SUM.fullmatch(step)
            if a and b and a.group(1, 2, 3) == b.group(1, 2, 3):
                return "adding" if a[2] == "+" else "difference"
            return "number copied wrongly"
    return "answer does not follow"
