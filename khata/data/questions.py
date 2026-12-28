"""Turn a bill into a question, its reasoning steps and its answer."""
from khata.data.bill import half_gst, money

AUDIT = ["Is this bill correct?", "Check this bill. Was I charged the right amount?",
         "Does the total on this bill add up?"]
COMPUTE = ["What should the correct total be?",
           "Work out the right total from quantity, rate and GST."]


def working(bill):
    """The steps a careful person would write, one small sum at a time."""
    steps = [f"{i.name} {i.qty}x{money(i.rate)}={money(i.qty * i.rate)}" for i in bill.items]
    running = bill.items[0].qty * bill.items[0].rate
    for i in bill.items[1:]:
        steps.append(f"{money(running)}+{money(i.qty * i.rate)}={money(running + i.qty * i.rate)}")
        running += i.qty * i.rate
    if bill.gst:
        half = half_gst(running, bill.gst)
        tax = 2 * half
        steps += [f"CGST {bill.gst / 2:g}%={money(half)}", f"{money(half)}+{money(half)}={money(tax)}",
                  f"{money(running)}+{money(tax)}={money(running + tax)}"]
    return steps


def verdict(bill):
    if bill.overcharge == 0:
        return "correct"
    side = "overcharged" if bill.overcharge > 0 else "undercharged"
    return f"{side} by {money(abs(bill.overcharge))}"


def ask_read(bill, rng):
    options = [
        ("What total is printed on this bill?", money(bill.total)),
        ("What is the subtotal before tax?", money(bill.subtotal)),
        ("What is the bill number?", str(bill.number)),
    ]
    if bill.gst:
        options.append(("How much CGST is charged?", money(bill.cgst)))
    question, answer = rng.choice(options)
    return question, [], answer


def ask_find(bill, rng):
    """Find one item by its name. The model first copies the whole row, then answers."""
    i = rng.choice(bill.items)
    question, answer = rng.choice([
        (f"What is the rate of {i.name}?", money(i.rate)),
        (f"How many {i.name} were ordered?", str(i.qty)),
        (f"What amount is printed for {i.name}?", money(i.amount)),
    ])
    return question, [f"{i.name}: qty {i.qty}, rate {money(i.rate)}, amount {money(i.amount)}"], answer


def ask_compute(bill, rng):
    return rng.choice(COMPUTE), working(bill), money(bill.true_total)


def ask_audit(bill, rng):
    steps = working(bill) + [f"printed {money(bill.total)}"]
    if bill.overcharge:
        big, small = max(bill.total, bill.true_total), min(bill.total, bill.true_total)
        steps.append(f"{money(big)}-{money(small)}={money(big - small)}")
    return rng.choice(AUDIT), steps, verdict(bill)


ASK = {"read": ask_read, "find": ask_find, "compute": ask_compute, "audit": ask_audit}


def response(steps, answer):
    """The text the model learns to write."""
    think = f"<think>{'; '.join(steps)}</think>" if steps else ""
    return f"{think}<answer>{answer}</answer>"
