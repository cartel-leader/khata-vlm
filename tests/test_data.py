import itertools
import json
import random
from pathlib import Path

import pytest

from khata.data import vocab as v
from khata.data.bill import Bill, Item, half_gst, money
from khata.data.dataset import KINDS, SPLITS, make_example
from khata.data.questions import verdict, working
from khata.data.real import rupiah
from khata.data.render import font
from khata.eval.checker import check, parse_answer, parse_verdict, to_paise
from khata.eval.metrics import macro_f1, score

N = 2000


def examples(split, n=N, kind=None):
    return [make_example(split, i, kind, with_image=False) for i in range(n)]


def test_worked_example_by_hand():
    # 4x220 + 3x40 = 1000, GST 5% = 50, so the right total is 1050.
    bill = Bill("X", 1, "01/01/2026", 5, [Item("A", 4, 22000, 88000), Item("B", 3, 4000, 12000)],
                100000, 2500, 2500, 110000)
    assert working(bill) == ["A 4x220=880", "B 3x40=120", "880+120=1000", "CGST 2.5%=25",
                             "25+25=50", "1000+50=1050"]
    assert verdict(bill) == "overcharged by 50"


def test_gst_rounds_half_up_to_a_paisa():
    assert half_gst(100, 5) == 3  # 2.5 paise
    assert half_gst(1000, 5) == 25
    assert half_gst(33300, 18) == 2997


@pytest.mark.parametrize("split", SPLITS)
def test_labels_agree_with_an_independent_sum(split):
    for e in examples(split):
        b = e["bill"]
        sub = sum(i.qty * i.rate for i in b.items)
        half = int(sub * b.gst / 200 + 0.5)
        assert b.true_total == sub + 2 * half
        assert (b.overcharge != 0) == bool(b.error)
        assert check(e["response"], e["kind"], e["answer"])["correct"]


def test_same_index_gives_the_same_bill():
    a, b = make_example("val", 7), make_example("val", 7)
    assert a["bill"] == b["bill"] and a["image"].tobytes() == b["image"].tobytes()


def test_half_of_audits_are_wrong_and_no_error_type_is_rare():
    bills = [e["bill"] for e in examples("train", kind="audit")]
    assert 0.46 < sum(b.error == "" for b in bills) / N < 0.54
    for error in ("item", "subtotal", "gst", "total"):
        assert sum(b.error == error for b in bills) / N > 0.05


def test_splits_do_not_leak():
    def key(b):
        return b.gst, b.total, tuple((i.name, i.qty, i.rate) for i in b.items)

    seen = {key(e["bill"]) for e in examples("train", 5000)}
    for split in SPLITS:
        if split != "train":
            assert not seen & {key(e["bill"]) for e in examples(split)}
    assert not set(v.ITEMS) & set(v.OOD_ITEMS)
    assert not set(v.SHOPS) & set(v.OOD_SHOPS)
    assert not set(v.FONTS) & set(v.OOD_FONTS)
    assert not set(v.LAYOUTS) & set(v.OOD_LAYOUTS)
    assert not {w["total"] for w in v.WORDS} & {w["total"] for w in v.OOD_WORDS}
    assert max(len(e["bill"].items) for e in examples("train")) == 8
    assert min(len(e["bill"].items) for e in examples("ood_length")) == 9
    assert max(i.rate for e in examples("train") for i in e["bill"].items) < 100000
    assert min(i.rate for e in examples("ood_values") for i in e["bill"].items) >= 100000


@pytest.mark.parametrize("text", [
    "", "correct", "<answer></answer>", "<answer>correct", "<answer>50</answer><answer>60</answer>",
    "<answer>overcharged</answer>", "<answer>overcharged by</answer>",
    "<answer>overcharged by 50 or 60</answer>", "<answer>correct or overcharged by 50</answer>",
    "<answer>overcharged by -50</answer>",
])
def test_checker_rejects_bad_audit_answers(text):
    assert not check(text, "audit", "overcharged by 50")["correct"]


def test_checker_accepts_the_same_amount_written_differently():
    for s in ("overcharged by 50", "Overcharged by Rs. 50.00", "overcharged by 50.0"):
        assert check(f"<answer>{s}</answer>", "audit", "overcharged by 50")["correct"]
    assert to_paise("1,250.5") == 125050
    assert to_paise("12 50") is None and to_paise("50 60") is None
    assert parse_verdict("correct") == ("correct", 0)
    assert parse_answer("<think>a</think><answer> 5 </answer>") == "5"


def test_always_saying_correct_scores_low():
    rows = [{"kind": "audit", "gold": e["answer"], "output": "<answer>correct</answer>"}
            for e in examples("val", 500, "audit")]
    s = score(rows)["audit"]
    assert s["accuracy"] < 0.56 and s["verdict_f1"] < 0.30 and s["valid"] == 1.0
    assert macro_f1([("correct", "correct"), ("overcharged", "overcharged"),
                     ("undercharged", "undercharged")]) == 1.0


def test_money():
    assert money(88000) == "880" and money(2250) == "22.50" and money(88000, True) == "880.00"
    rng = random.Random(0)
    for _ in range(1000):
        p = rng.randint(0, 10**7)
        assert to_paise(money(p)) == p


def test_numbers_have_no_easy_pattern():
    """When every subtotal ended in 0, the model learned to drop the last digit of the others."""
    last = [str(e["bill"].subtotal // 100)[-1] for e in examples("train")]
    assert all(last.count(d) / N > 0.02 for d in "0123456789")


def test_every_kind_appears():
    assert {e["kind"] for e in examples("train", 200)} == set(KINDS)


@pytest.mark.parametrize(("raw", "clean"), [
    ("60.000", "60000"), ("1,591,600", "1591600"), ("45.500,00", "45500"), ("91000", "91000"),
    ("The total is 28,000.", "The total is 28000."), ("12.50", "12.50"),
])
def test_rupiah_separators(raw, clean):
    assert rupiah(raw) == clean


def test_real_india_labels_are_whole():
    rows = json.loads(Path("khata/assets/real_india.json").read_text())
    assert len(rows) == len({r["file"] for r in rows}) == 46
    for r in rows:
        x0, y0, x1, y1 = r["box"]
        assert x1 - x0 == y1 - y0 and min(r["box"]) >= 0 and to_paise(r["total"])


@pytest.mark.parametrize("split", [s for s in SPLITS if "layouts" in SPLITS[s]])
def test_printed_columns_never_touch(split):
    """Widest numbers, largest font: '937.00' next to '4685.00' must not read as one number."""
    spec, size = SPLITS[split], 21
    top_rate = (max(r[1] for r in spec["rates"]) - 1) * 100
    top_total = int((5 * top_rate + 10000) * spec["n_items"][1] * 1.18)
    for layout in spec["layouts"].values():
        def cash(p, layout=layout):
            return money(p, layout["decimals"])
        widest = {"sno": "10", "qty": "5", "rate": cash(top_rate), "amount": cash(5 * top_rate + 10000)}
        for family in spec["fonts"]:
            spans = []
            for name, x, align in layout["columns"]:
                words = spec["items"] if name == "name" else [widest[name]]
                cells = [font(family, size).getlength(w) for w in words]
                heads = [font(family, size - 1, True).getlength(w[name]) for w in spec["words"]]
                width = max(cells + heads)
                spans.append((x, x + width) if align == "l" else (x - width, x))
            for (_, end), (start, _) in itertools.pairwise(spans):
                assert start - end >= 6, (family, layout["columns"])
            label = max(font(family, size, True).getlength(t) for w in spec["words"]
                        for t in (w["subtotal"], w["total"]))
            number = font(family, size, True).getlength(money(top_total, True))
            assert spans[-1][1] - number - (layout["summary_x"] + label) >= 6, (family, layout["columns"])
