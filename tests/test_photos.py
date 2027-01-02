"""Real photos: labels, crops, and no test photo in training."""
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from khata.data.mix import Mixed, validation
from khata.data.photos import NEXT_TO, SOURCES, Photos, pairs, plain, random_crop, same_receipt
from khata.data.real import QUESTION
from khata.data.render import font
from khata.data.summary import NO_RUPEE, ROWS, amounts, draw_summary, rupees, summary_example
from khata.data.wide import FONTS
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


def test_indian_grouping():
    assert rupees(12345650, True) == "1,23,456.50"
    assert rupees(-37, True) == "-0.37"
    assert rupees(100000, True) == "1,000.00"
    assert rupees(99900, True) == "999.00"


def test_summary_rows_add_up_to_the_total():
    for seed in range(300):
        rows, total = amounts(random.Random(seed))
        kind = {label: k for k, labels in ROWS.items() for label in labels}
        by = {}
        for label, value in rows:
            by[kind[label]] = by.get(kind[label], 0) + value
        assert total % 100 == 0 and len({label for label, _ in rows}) == len(rows)
        start = by.get("taxable") or ("gross" in by and by["gross"] - by.get("less", 0))
        if start and "round" in by and ("less" in by or "taxable" in by):
            assert start + by["cgst"] + by["sgst"] + by["round"] == total


def test_summary_questions_have_one_right_answer():
    for seed in range(60):
        rows, total = draw_summary(random.Random(seed))[1:]
        e = summary_example(random.Random(seed))
        assert e["image"].size == (512, 512) and check(e["response"], "read", e["answer"])["correct"]
        values = {NEXT_TO.format(label): value for label, value in rows} | {QUESTION: total}
        assert e["answer"] == rupees(abs(values[e["question"]]), False).removesuffix(".00")


def test_the_two_indian_tests_have_no_bill_in_common():
    assets = Path(__file__).parent.parent / "khata/assets"
    old, new = (json.loads((assets / f"real_{n}.json").read_text()) for n in ("india", "india2"))
    assert len(new) == 61 and not {r["file"] for r in old} & {r["file"] for r in new}
    # 985 is on two bills of different sellers.
    assert {r["total"] for r in old} & {r["total"] for r in new} == {"985"}


def test_the_rupee_sign_is_drawn_and_not_part_of_the_answer():
    for seed in range(40):
        with_sign, plain = (draw_summary(random.Random(seed), s) for s in ("₹ ", ""))
        assert with_sign[1:] == plain[1:]  # the same rows and total
        assert not np.array_equal(with_sign[0], plain[0])
        e = summary_example(random.Random(seed), "₹ ")
        assert e["question"] == QUESTION and e["answer"].isdigit()
        assert e["answer"] + "00" == str(plain[2])
    for name in set(FONTS) - set(NO_RUPEE):  # not an empty box and not a ruble
        sign, missing, ruble = (bytes(font(name, 30).getmask(c)) for c in "₹￿₽")
        assert sign not in (missing, ruble)


@pytest.fixture
def photo_file(tmp_path):
    photos = []
    for i in range(12):
        file = io.BytesIO()
        Image.new("RGB", (500, 900), (i * 20, 90, 90)).save(file, "JPEG")
        photos.append({"source": ("cord", "sroie", "pharmacy")[i % 3], "use": "val" if i < 3 else "train",
                       "unit": 450, "jpeg": torch.frombuffer(bytearray(file.getvalue()), dtype=torch.uint8),
                       "asks": [(QUESTION, str(100 + i), [200, 400, 280, 425]),
                                (NEXT_TO.format("CASH"), str(200 + i), [200, 500, 280, 525])]})
    torch.save(photos, tmp_path / "photos.pt")
    return tmp_path / "photos.pt"


def test_validation_photos_are_never_trained_on(photo_file):
    held_out = {r["answer"] for r in validation(photo_file, 4) if r["source"] in SOURCES}
    assert held_out == {"100", "101", "102"}
    rng = random.Random(0)
    photos = Photos(photo_file)
    trained = {photos.example(rng)["answer"] for _ in range(300)}
    assert not trained & {"100", "101", "102", "200", "201", "202"} and len(trained) == 18


def test_validation_is_the_same_every_time(photo_file):
    a, b = validation(photo_file, 4), validation(photo_file, 4)
    assert all(np.array_equal(x["image"], y["image"]) and x["id"] == y["id"] for x, y in zip(a, b))


def test_shares_of_the_mix(photo_file):
    data = Mixed(photo_file, "train_wide", real=0.35, summary=0.2)
    rows = [data[i] for i in range(240)]
    source = Counter("bill" if "bill" in r else "summary" if r["source"] == "summary" else "photo" for r in rows)
    assert 0.27 < source["photo"] / 240 < 0.43 and 0.12 < source["summary"] / 240 < 0.28
    again = data[7]
    assert again["question"] == rows[7]["question"] and np.array_equal(again["image"], rows[7]["image"])
    assert all(re.search("<answer>.+</answer>", r["response"]) for r in rows)
