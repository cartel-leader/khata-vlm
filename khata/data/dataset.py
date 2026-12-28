"""Splits. Example i of a split is always the same, and is made on demand, so nothing is stored."""
import random

from khata.data import vocab as v
from khata.data.bill import sample_bill
from khata.data.questions import ASK, response
from khata.data.render import draw_bill, photograph

TRAIN = {"items": v.ITEMS, "shops": v.SHOPS, "fonts": v.FONTS, "layouts": v.LAYOUTS,
         "words": v.WORDS, "n_items": (2, 8), "rates": v.RATES}

# Each OOD split changes one thing, so a drop in score has one explanation.
SPLITS = {
    "train": TRAIN,
    "val": TRAIN,   # looked at during training
    "test": TRAIN,  # looked at once, at the end
    "ood_length": {**TRAIN, "n_items": (9, 10)},
    "ood_layout": {**TRAIN, "fonts": v.OOD_FONTS, "layouts": v.OOD_LAYOUTS, "words": v.OOD_WORDS},
    "ood_values": {**TRAIN, "items": v.OOD_ITEMS, "shops": v.OOD_SHOPS, "rates": v.OOD_RATES,
                   "n_items": (2, 5)},
}
KINDS, WEIGHTS = ["read", "find", "compute", "audit"], [0.20, 0.30, 0.20, 0.30]


def make_example(split, index, kind=None, with_image=True):
    spec = SPLITS[split]
    rng = random.Random(f"{split}-{index}")
    kind = kind or rng.choices(KINDS, WEIGHTS)[0]
    # Half of the bills are wrong for every question type. Otherwise "copy the printed total"
    # would solve compute, and "always say correct" would solve audit.
    bill = sample_bill(rng, spec, wrong=rng.random() < 0.5)
    question, steps, answer = ASK[kind](bill, rng)
    example = {"id": f"{split}-{index}", "kind": kind, "question": question, "answer": answer,
               "response": response(steps, answer), "bill": bill}
    layout, words = rng.choice(sorted(spec["layouts"])), rng.choice(spec["words"])
    family, size = rng.choice(spec["fonts"]), rng.randint(17, 21)
    if with_image:
        paper = draw_bill(bill, spec["layouts"][layout], words, family, size)
        example["image"] = photograph(paper, rng)
    return {**example, "layout": layout, "font": family}


class Bills:
    """A split as a PyTorch dataset. It has no end: any index gives a bill."""

    def __init__(self, split, kind=None):
        self.split, self.kind = split, kind

    def __getitem__(self, index):
        return make_example(self.split, index, self.kind)
