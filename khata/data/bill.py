"""A bill as numbers. All money is in integer paise, so arithmetic is exact."""
from dataclasses import dataclass, field

from khata.data.wide import pick_items


@dataclass
class Item:
    name: str
    qty: int
    rate: int
    amount: int  # what is printed, which may be wrong


@dataclass
class Bill:
    shop: str
    number: int
    date: str
    gst: int  # percent, split equally into CGST and SGST
    items: list = field(default_factory=list)
    subtotal: int = 0
    cgst: int = 0
    sgst: int = 0
    total: int = 0
    error: str = ""  # where the mistake was made, "" for a correct bill

    @property
    def true_subtotal(self):
        return sum(i.qty * i.rate for i in self.items)

    @property
    def true_total(self):
        return self.true_subtotal + 2 * half_gst(self.true_subtotal, self.gst)

    @property
    def overcharge(self):
        return self.total - self.true_total


def half_gst(amount, gst):
    """CGST (= SGST) rounded to the nearest paisa, halves up, using integers only."""
    return (amount * gst + 100) // 200


def money(paise, decimals=False):
    """880 for whole rupees, 22.50 otherwise."""
    if paise % 100 == 0 and not decimals:
        return str(paise // 100)
    return f"{paise // 100}.{paise % 100:02d}"


def sample_bill(rng, spec, wrong):
    """spec holds the ranges of one split. wrong decides whether a mistake is injected."""
    while True:
        items = []
        if "digits" in spec:
            for name, rupees in pick_items(rng, spec):
                qty, rate = rng.randint(1, 5), rupees * 100
                items.append(Item(name, qty, rate, qty * rate))
        else:
            names = rng.sample(spec["items"], rng.randint(*spec["n_items"]))
            rates = rng.choice(spec["rates"])
            for name in names:
                qty, rate = rng.randint(1, 5), rng.randrange(*rates) * 100
                items.append(Item(name, qty, rate, qty * rate))
        bill = Bill(rng.choice(spec["shops"]), rng.randint(100, 9999),
                    f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2023, 2026)}",
                    rng.choice([0, 5, 5, 18]), items)
        fill_printed(bill, rng, wrong)
        if bool(bill.overcharge) == wrong and bill.total > 0:
            return bill


def fill_printed(bill, rng, wrong):
    """Work out the printed numbers. A mistake flows into everything computed after it."""
    delta = 0
    if wrong:
        bill.error = rng.choice(["item", "subtotal", "total"] + (["gst"] if bill.gst else []))
        delta = rng.choice([10, 20, 30, 40, 50, 60, 80, 100]) * 100
        if rng.random() < 0.25:
            delta = -delta
    if bill.error == "item":
        item = rng.choice(bill.items)
        item.amount = max(1000, item.amount + delta)
    bill.subtotal = sum(i.amount for i in bill.items) + (delta if bill.error == "subtotal" else 0)
    bill.cgst = bill.sgst = half_gst(bill.subtotal, bill.gst)
    if bill.error == "gst":
        # Charged at the wrong rate.
        bill.cgst = bill.sgst = half_gst(bill.subtotal, 18 if bill.gst == 5 else 5)
    bill.total = bill.subtotal + bill.cgst + bill.sgst + (delta if bill.error == "total" else 0)
