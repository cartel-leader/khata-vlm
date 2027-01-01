"""Real photos: labels, crops, and no test photo in training."""
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from khata.data.photos import pairs, plain, random_crop, same_receipt
from khata.eval.checker import check

LABELS = json.loads((Path(__file__).parent.parent / "khata/assets/real_pharmacy.json").read_text())


@pytest.mark.parametrize("text, clean", [
    ("RM 33.90", "33.90"), ("6,862.00", "6862"), ("Rp 60.000", "60000"), ("11,000", "11000"),
    ("1,23,456.50", "123456.50"), ("$8.20", "8.20"), ("₹ 620.00", "620"), ("9.00", "9"),
    ("385,0000", None), ("8,50", None), ("12-05-2021", None), ("CASH", None), ("4x", None), ("", None)])
def test_one_way_to_write_a_number(text, clean):
    assert plain(text) == clean


def test_every_clean_number_can_be_scored():
    for text in ("RM 33.90", "Rp 60.000", "6,862.00", "0.05"):
        assert check(f"<answer>{plain(text)}</answer>", "read", plain(text))["correct"]


def test_numbers_get_the_text_on_their_own_line():
    tokens = [("Sub", (10, 10, 40, 30)), ("Total", (45, 11, 90, 31)), ("42.40", (200, 10, 250, 30)),
              ("CASH", (10, 50, 60, 70)), ("RM 50.00", (190, 51, 250, 71)),
              ("Nett: RM8.75", (10, 90, 250, 110)),
              ("Tea", (10, 130, 40, 150)), ("2", (120, 130, 130, 150)), ("8.00", (200, 130, 250, 150)),
              ("TEL", (10, 170, 40, 190)), ("55423228", (60, 170, 140, 190))]
    found = {label: value for label, value, _ in pairs(tokens)}
    # 8.00 is left out: the text next to it is the quantity.
    assert found == {"Sub Total": "42.40", "CASH": "50", "Nett": "8.75"}


def test_the_box_covers_the_label_and_the_number():
    tokens = [("Sub", (10, 10, 40, 30)), ("Total", (45, 11, 90, 31)), ("42.40", (200, 10, 250, 30))]
    assert pairs(tokens) == [("Sub Total", "42.40", (10, 10, 250, 31))]


def test_same_receipt_is_found_but_not_the_same_shop():
    shop = {"03-6057", "000849", "81100", "6.00"}
    grey = np.zeros(256, bool)
    first = {"finger": grey, "numbers": shop | {"12.50", "3.20", "15.70", "20.00", "4.30"}}
    again = {"finger": ~grey, "numbers": first["numbers"] - {"81100"}}  # new photo, one number unread
    other = {"finger": ~grey, "numbers": shop | {"8.10", "9.90", "18.00", "50.00", "32.00"}}
    copy = {"finger": grey.copy(), "numbers": set()}
    assert same_receipt(first, again) and same_receipt(first, copy) and not same_receipt(first, other)


def test_a_label_that_appears_twice_is_not_asked():
    line = [("TOTAL 5.00", (0, 0, 90, 20)), ("Total 9.00", (0, 40, 90, 60)), ("CASH 10.00", (0, 80, 90, 100))]
    assert [label for label, _, _ in pairs(line)] == ["CASH"]


def test_the_answer_is_always_inside_the_crop():
    rng = random.Random(0)
    for _ in range(300):
        size = rng.randint(420, 1500), rng.randint(420, 2000)
        w, h = rng.randint(30, 200), rng.randint(12, 40)
        x, y = rng.randint(0, size[0] - w), rng.randint(0, size[1] - h)
        image = Image.new("RGB", size, "white")
        image.paste((255, 0, 0), (x, y, x + w, y + h))
        crop = np.asarray(random_crop(image, (x, y, x + w, y + h), rng.randint(350, 800), rng), int)
        red = (crop[..., 0] - crop[..., 1] > 128).any(axis=0).nonzero()[0]
        # All of the box is there, so its width in the crop agrees with the zoom.
        rows = (crop[..., 0] - crop[..., 1] > 128).any(axis=1).nonzero()[0]
        assert (red[-1] - red[0] + 1) / (rows[-1] - rows[0] + 1) == pytest.approx(w / h, rel=0.2)


def test_test_invoices_have_designs_that_training_never_sees():
    families = {use: {r["family"] for r in LABELS if r["use"] == use} for use in ("train", "test")}
    assert not families["train"] & families["test"]
    assert Counter(r["use"] for r in LABELS) == {"train": 96, "test": 30}
    assert len({r["file"] for r in LABELS}) == len(LABELS)
    test = [(r["family"], r["total"]) for r in LABELS if r["use"] == "test"]
    assert len(set(test)) == len(test)  # no invoice counts twice
