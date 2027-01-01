"""Real photos for training: receipts from CORD and SROIE, and Indian pharmacy invoices.

scripts/prepare_photos.py writes all of them into one file. Each photo has several questions, and
every use takes a new random crop around the answer, so the same photo never looks the same twice.
"""
import io
import random
import re

import numpy as np
import torch
from PIL import Image

from khata.data.questions import response
from khata.data.real import QUESTION, rupiah
from khata.data.render import photograph

NEXT_TO = 'What number is printed next to "{}"?'
NUMBER = r"(?:RM|Rp\.?|Rs\.?|₹|\$)?\s*(-?\d[\d.,]*)"
JUNK = r"tel\b|fax|phone|\d[:/-]\d|\b20[12]\d\b"  # phone numbers, dates and times
SOURCES = {"cord": 0.45, "sroie": 0.37, "pharmacy": 0.18}


def plain(text):
    """RM 33.90 -> 33.90, 6,862.00 -> 6862, Rp 60.000 -> 60000. None if it is not one clear number."""
    found = re.fullmatch(NUMBER, text.strip())
    # Whole numbers, 60.000 and 1,23,456 are fine. 385,0000 is a typing mistake, so we skip it.
    if not found or not re.fullmatch(r"\d+(\.\d\d)?|\d{1,3}([.,]\d{3})+([.,]\d\d)?|\d{1,2}(,\d\d)+,\d{3}(\.\d\d)?",
                                     found[1].rstrip(".,")):
        return None
    value = rupiah(found[1].rstrip(".,")).replace(",", "")
    return value if len(value) <= 12 else None


def around(boxes):
    x0, y0, x1, y1 = zip(*boxes)
    return min(x0), min(y0), max(x1), max(y1)


def left_of(tokens, box):
    """The words of the text to the left of a number, and one box around the text and the number."""
    height = box[3] - box[1]
    row = [(b, t) for t, b in tokens
           if b[2] <= box[0] + height and abs(b[1] + b[3] - box[1] - box[3]) < 0.8 * height]
    # Walk to the left as long as the words are close together. Stop at another number.
    words, boxes = [], [box]
    for b, t in sorted(row, reverse=True):
        if words and boxes[-1][0] - b[2] > 1.2 * height or plain(t) is not None:
            break
        words, boxes = [t, *words], [*boxes, b]
    return " ".join(words), around(boxes)


def pairs(tokens):
    """[(label, number, box around both)] for numbers that have a text to their left.

    tokens: [(text, (x0, y0, x1, y1))], single words or whole lines.
    """
    found = []
    for text, box in tokens:
        value = plain(text)
        if value is None:
            inside = re.fullmatch(rf"(.*[A-Za-z].*?)[\s:]+{NUMBER}", text)
            if inside:
                found.append((inside[1], plain(inside[2]), box))
            continue
        label, both = left_of(tokens, box)
        found.append((label, value, both))
    found = [(label.strip(" :.-=*"), value, box) for label, value, box in found]
    names = [label.lower() for label, _, _ in found]
    return [(label, value, box) for label, value, box in found
            if value is not None and len(value) > 1 and not re.match(r"0\d", value)
            and len(label) <= 28 and not re.search(JUNK, label.lower())
            and len(re.findall("[A-Za-z]", label)) >= 3 and names.count(label.lower()) == 1]


def finger(image):
    """A tiny picture of the photo: which of 16 x 16 cells is brighter than its right neighbour."""
    x = np.asarray(image.convert("L").resize((17, 16), Image.LANCZOS), np.int16)
    return (x[:, 1:] > x[:, :-1]).flatten()


def numbers(tokens):
    return {n.strip(".,") for text, _ in tokens for n in re.findall(r"\d[\d.,]*\d", text)}


def same_receipt(a, b):
    """The same picture, or at least half of all numbers on both photos are the same.

    Two receipts of one shop share its phone and tax number, but much less than half.
    """
    shared = len(a["numbers"] & b["numbers"])
    return bool(np.count_nonzero(a["finger"] != b["finger"]) <= 3
                or shared >= 3 and shared >= 0.5 * len(a["numbers"] | b["numbers"]))


def square(size, box, side, dx=0.5, dy=0.5):
    """A square crop with the middle of the box at (dx, dy) of its width and height."""
    side = int(min(side, *size))
    left = (box[0] + box[2]) / 2 - dx * side
    top = (box[1] + box[3]) / 2 - dy * side
    left, top = (int(min(max(0, v), full - side)) for v, full in zip((left, top), size))
    return left, top, left + side, top + side


def random_crop(image, box, unit, rng):
    """unit: the crop size used for test photos of this kind. The box always stays inside."""
    side = max(unit * rng.uniform(0.65, 1.35), 1.25 * (box[2] - box[0]), 4 * (box[3] - box[1]))
    margin = min(0.45, 0.6 * (box[2] - box[0]) / side + 0.05)
    crop = square(image.size, box, side, rng.uniform(margin, 1 - margin), rng.uniform(0.15, 0.85))
    return image.crop(crop).resize((512, 512), Image.LANCZOS)


class Photos:
    def __init__(self, path, use="train"):
        self.by_source = {}
        for photo in torch.load(path, weights_only=True):
            if photo["use"] == use:
                self.by_source.setdefault(photo["source"], []).append(photo)

    def example(self, rng, source=None):
        weights = {s: SOURCES[s] for s in self.by_source}
        source = source or rng.choices(list(weights), list(weights.values()))[0]
        photo = rng.choice(self.by_source[source])
        others = [a for a in photo["asks"] if a[0] != QUESTION]
        total = [a for a in photo["asks"] if a[0] == QUESTION]
        question, answer, box = rng.choice(others if others and rng.random() < 0.45 or not total else total)
        image = Image.open(io.BytesIO(photo["jpeg"].numpy().tobytes())).convert("RGB")
        image = photograph(random_crop(image, box, photo["unit"], rng), rng)
        return {"kind": "read", "question": question, "answer": answer, "image": image,
                "response": response([], answer), "source": source}

    def fixed(self):
        """Validation: the total of every photo, always with the same crop."""
        rows = []
        for source, photos in self.by_source.items():
            for i, photo in enumerate(photos):
                for question, answer, box in photo["asks"]:
                    if question == QUESTION:
                        image = Image.open(io.BytesIO(photo["jpeg"].numpy().tobytes())).convert("RGB")
                        crop = random_crop(image, box, photo["unit"], random.Random(f"{source}-{i}"))
                        rows.append({"id": f"{source}-{i}", "kind": "read", "question": question,
                                     "answer": answer, "image": crop, "source": source})
        return rows
