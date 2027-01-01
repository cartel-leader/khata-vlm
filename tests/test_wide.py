import itertools
import random

import numpy as np
import pytest

from khata.data import vocab as v
from khata.data import wide as w
from khata.data.bill import sample_bill
from khata.data.dataset import SPLITS, make_example
from khata.data.render import SIZE, draw_bill, fit, font, row_cells

WIDE_SPLITS = [s for s, spec in SPLITS.items() if "digits" in spec]


def bills(split, n=1000):
    return [make_example(split, i, with_image=False) for i in range(n)]


@pytest.mark.parametrize(("split", "number", "total", "layout", "family"), [
    ("train", 5523, 615406, "restaurant", "Lato"),
    ("test", 476, 698776, "thermal", "PT_Sans-Web"),
    ("ood_length", 8361, 1965570, "restaurant", "IBMPlexMono"),
    ("ood_layout", 5731, 903000, "wholesale", "VT323"),
    ("ood_values", 6419, 4014676, "rate_first", "Lato"),
])
def test_first_round_bills_did_not_change(split, number, total, layout, family):
    """The scores of the first round are only valid as long as its bills stay the same."""
    e = make_example(split, 3, "audit", with_image=False)
    assert (e["bill"].number, e["bill"].total, e["layout"], e["font"]) == (number, total, layout, family)


def test_training_never_shows_what_the_far_sets_ask():
    seen = bills("train_wide", 4000) + bills("val_wide")
    items = [i for e in seen for i in e["bill"].items]
    words = {word.lower() for i in items for word in i.name.split()}
    assert not words & w.HELD_OUT
    assert not {i.name for i in items} & {*w.FAR_ITEMS, *v.OOD_ITEMS}
    assert max(len(e["bill"].items) for e in seen) == 12
    assert max(i.rate for i in items) < 100_000 * 100
    assert not {e["font"] for e in seen} & set(w.FAR_FONTS)
    unseen = {"-".join(o) for o in w.FAR_ORDERS}
    unseen |= {"-".join(c[0] for c in lay["columns"]) for lay in v.OOD_LAYOUTS.values()}
    assert not {e["layout"] for e in seen} & unseen
    for field in ("subtotal", "total", "name", "qty", "rate", "amount"):
        assert not {x[field] for x in v.WORDS} & {x[field] for x in [*w.FAR_WORDS, *v.OOD_WORDS]}


def test_each_far_set_goes_beyond_training_in_one_way():
    for e in bills("far_length", 300):
        assert len(e["bill"].items) in (13, 14)
    for e in bills("far_names", 300):
        assert all(i.name in w.FAR_ITEMS for i in e["bill"].items)
    for e in bills("far_prices", 300):
        assert all(i.rate >= 100_000 * 100 for i in e["bill"].items)
    for e in bills("far_layout", 300):
        assert tuple(e["layout"].split("-")) in w.FAR_ORDERS and e["font"] in w.FAR_FONTS


def test_no_bill_is_in_two_splits():
    def key(b):
        return b.total, tuple((i.name, i.qty, i.rate) for i in b.items)

    seen = {key(e["bill"]) for e in bills("train_wide", 4000)}
    for split in WIDE_SPLITS:
        if split != "train_wide":
            assert not seen & {key(e["bill"]) for e in bills(split)}


def test_training_mixes_old_and_new_bills_and_all_price_lengths():
    seen = bills("train_wide", 3000)
    old = sum(e["layout"] in v.LAYOUTS for e in seen) / len(seen)
    assert 0.30 < old < 0.37
    new = [i for e in seen if e["layout"] not in v.LAYOUTS for i in e["bill"].items]
    for digits in (2, 3, 4, 5):
        assert 0.2 < sum(len(str(i.rate // 100)) == digits for i in new) / len(new) < 0.3
    assert len({i.name for i in new}) > 3000


@pytest.mark.parametrize("split", ["test_wide", "far_length", "far_prices", "far_layout"])
def test_wide_bills_fit_on_the_paper(split):
    spec = SPLITS[split]
    for n in range(80):
        rng = random.Random(n)
        bill = sample_bill(rng, spec, wrong=True)
        layout, words = w.random_layout(rng, spec), w.random_words(rng, spec)
        family = spec["fonts"][n % len(spec["fonts"])]
        size, placed = fit(bill, layout, words, family, 21)
        assert size >= 14
        cells = row_cells(bill, placed)
        spans = []
        for name, x, align in placed["columns"]:
            width = max(font(family, size).getlength(str(c[name])) for c in cells)
            spans.append((x, x + width) if align == "l" else (x - width, x))
        for (_, end), (start, _) in itertools.pairwise(spans):
            assert start - end >= 8  # two numbers must never read as one
        paper = np.asarray(draw_bill(bill, layout, words, family, 21))
        assert (paper[-5:] == 255).all() and (paper[50:, SIZE - 12:] == 255).all()
