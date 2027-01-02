"""Generated close-ups of the bottom of an Indian invoice, where many numbers stand close together.

Our generated bills are clean. On real invoices the total sits between tax tables, bank details,
stamps and pen marks, and the model picked a wrong number. Here everything around it is random.
"""
import math

from PIL import Image, ImageDraw

from khata.data import vocab as v
from khata.data import wide as w
from khata.data.bill import half_gst
from khata.data.photos import NEXT_TO
from khata.data.questions import response
from khata.data.real import QUESTION
from khata.data.render import font, photograph

SIZE = 512
TOTAL = ["Grand Total", "Net Payable", "Net Amount", "Total Amount", "Amount Payable", "Bill Amount",
         "Invoice Value", "Net Payable Amount", "To Pay", "Net Amt.", "TOTAL", "Final Amount",
         "Total Payable", "Invoice Total", "Payable Amount"]
ROWS = {"gross": ["Gross Amount", "Gross", "Sub Total", "Amount", "Total Value", "Basic Amount"],
        "less": ["Discount", "Less Discount", "Cash Discount", "Disc. Amt", "Less Other", "Scheme Disc"],
        "taxable": ["Taxable Amount", "Taxable Amt", "Taxable Value", "Amount Before Tax"],
        "cgst": ["CGST", "CGST Amt", "CGST Payable", "Output CGST", "Add CGST"],
        "sgst": ["SGST", "SGST Amt", "SGST Payable", "Output SGST", "Add SGST"],
        "zero": ["IGST", "Cess", "TCS", "Credit Note", "Add Other", "Other Adj.", "Freight"],
        "round": ["Round Off", "Rounding", "R. Off", "Roundoff", "Round Off (+/-)"]}
# What stands before the total. Without the rupee sign here, the model read a printed one as a 3 or a 7.
SIGNS = ["", "", "", "Rs. ", "Rs. ", "₹ ", "₹ ", "₹ ", "₹", "₹", "₹", "$"]
# One font has no rupee sign, the other draws a Russian ruble in its place.
NO_RUPEE = ("CourierPrime", "PT_Sans-Web")
# Pen strokes for 0 to 9 inside a box of width 1 and height 2.
STROKES = {"0": [(.5, 0), (0, .8), (.3, 2), (.9, 1.5), (.9, .4), (.5, 0)], "1": [(.3, .4), (.6, 0), (.5, 2)],
           "2": [(.1, .4), (.6, 0), (.9, .6), (0, 2), (1, 1.9)],
           "3": [(.1, .1), (.8, .2), (.4, .9), (.9, 1.5), (.1, 2)],
           "4": [(.5, 0), (0, 1.2), (1, 1.1), (.8, .4), (.7, 2)],
           "5": [(.9, 0), (.2, .1), (.1, .9), (.9, 1.3), (.1, 2)],
           "6": [(.8, 0), (.1, 1.2), (.5, 2), (.9, 1.4), (.2, 1.2)], "7": [(0, .1), (1, 0), (.4, 2)],
           "8": [(.8, .3), (.2, .3), (.8, 1.5), (.4, 2), (.1, 1.5), (.8, .3)],
           "9": [(.9, .5), (.3, .1), (.2, .9), (.9, .7), (.6, 2)]}


def rupees(paise, commas):
    whole, rest = divmod(abs(paise), 100)
    text = str(whole)
    if commas and len(text) > 3:  # Indian grouping: 1,23,456
        head, tail = text[:-3], text[-3:]
        text = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1] + [tail])
    return f"{'-' if paise < 0 else ''}{text}.{rest:02d}"


def amounts(rng):
    """Rows of a summary box in their usual order, in paise, and the total in whole rupees."""
    gross = rng.randrange(10 ** rng.randint(3, 6), 10 ** 7) if rng.random() < 0.3 else \
        rng.randrange(10 ** 4, 10 ** 6)
    less = gross * rng.randint(1, 15) // 100 if rng.random() < 0.6 else 0
    taxable = gross - less
    half = half_gst(taxable, rng.choice([5, 12, 18]))
    exact = taxable + 2 * half
    total = (exact + 50) // 100 * 100
    rows = [("gross", gross), ("less", less), ("taxable", taxable), ("cgst", half), ("sgst", half)]
    rows = [r for r in rows if r[0] in ("cgst", "sgst") or rng.random() < 0.75]
    rows += [("zero", 0)] * rng.randint(0, 2) + [("round", total - exact)] * (rng.random() < 0.8)
    named, used = [], set()
    for kind, value in rows:
        label = rng.choice([x for x in ROWS[kind] if x not in used])
        used.add(label)
        named.append((label, value))
    return named, total


def pen(draw, rng, text, x, y, height, ink):
    """Write digits like a person with a pen."""
    slant, width = rng.uniform(-0.1, 0.5), rng.randint(2, 4)
    for digit in text:
        points = [(x + height * (0.32 * px + 0.25 * slant * (2 - py)) + rng.uniform(-1.5, 1.5),
                   y + height * py / 2 + rng.uniform(-1.5, 1.5)) for px, py in STROKES[digit]]
        draw.line(points, fill=ink, width=width, joint="curve")
        x += height * rng.uniform(0.42, 0.55)
        y += rng.uniform(-3, 2)
    return x


def scribbles(draw, rng):
    ink = rng.choice([(30, 40, 140), (20, 20, 25), (170, 30, 40), (70, 70, 80)])
    for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
        x, y, kind = rng.randint(0, 420), rng.randint(0, 460), rng.random()
        if kind < 0.55:  # a number, sometimes with a circle around it
            height = rng.randint(22, 46)
            end = pen(draw, rng, str(rng.randrange(10, 10 ** 5)), x, y, height, ink)
            if rng.random() < 0.4:
                draw.ellipse([x - 14, y - 14, end + 12, y + height + 14], outline=ink, width=2)
        else:  # a signature
            angle, points = rng.uniform(0, 6), []
            for _ in range(rng.randint(12, 30)):
                angle += rng.uniform(-1.6, 1.9)
                x, y = x + 13 * math.cos(angle) + 5, y + 16 * math.sin(angle)
                points.append((x, y))
            draw.line(points, fill=ink, width=rng.randint(1, 3), joint="curve")


def table_above(draw, rng, f, bottom, ink):
    """The last rows of the item table. Only its numbers matter here, as a distraction."""
    columns = [x + rng.randint(0, 14) for x in sorted(rng.sample(range(45, 496, 64), rng.randint(3, 7)))]
    for x in columns if rng.random() < 0.7 else []:
        draw.line([(x + 4, 0), (x + 4, bottom)], fill=ink)
    for y in range(rng.randint(0, 20), max(0, bottom - 22), rng.randint(20, 34)):
        for x in columns if rng.random() < 0.5 else []:
            draw.text((x, y), f"{rng.uniform(0, 10 ** rng.randint(1, 4)):.2f}", font=f, fill=ink, anchor="ra")
    draw.line([(0, bottom), (SIZE, bottom)], fill=ink, width=rng.randint(1, 2))


def draw_summary(rng, sign=None):
    """Returns the image, the rows on it as [(label, value)] and the total. Values are in paise."""
    rows, total = amounts(rng)
    paper = Image.new("RGB", (SIZE, SIZE), rng.choice([(255, 255, 255), (252, 250, 243), (240, 246, 252)]))
    draw, ink = ImageDraw.Draw(paper), (rng.randint(0, 70),) * 3
    family, size, commas = rng.choice(w.FONTS), rng.randint(13, 19), rng.random() < 0.4
    f, bold = font(family, size), font(family, size + rng.choice([0, 0, 1, 4]), True)
    small = font(family, max(11, size - 3))
    name, drawn = rng.choice(TOTAL), rng.choice(SIGNS)
    sign = drawn if sign is None else sign
    if family in NO_RUPEE:
        sign = sign.replace("₹", "Rs.")
    every = sign if rng.random() < 0.2 else ""  # some invoices print it in every row
    printed = sign + rupees(total, commas)
    if rng.random() < 0.3:  # a strip: headings above the numbers, and the total often has no name
        top = rng.randint(150, 380)
        table_above(draw, rng, small, top, ink)
        cells = rows[-rng.randint(3, 5):]
        big = font(family, size + 6, True)
        step = rng.randint(76, 88)
        # The total must end on the paper.
        x = min(rng.randint(-10, 10), SIZE - 26 - big.getlength(printed) - step * len(cells))
        for label, value in cells:
            draw.text((x + step - 6, top + 6), label[:11], font=small, fill=ink, anchor="ra")
            draw.text((x + step - 6, top + 12 + size), rupees(value, commas), font=small, fill=ink, anchor="ra")
            x += step
            draw.line([(x, top), (x, top + 2 * size + 18)], fill=ink)
        named = rng.random() < 0.3
        if named:
            draw.text((x + 8, top + 4), name, font=small, fill=ink)
        draw.text((x + 10, top + 6 + size * named), printed, font=big, fill=ink)
        bottom, rows = top + 2 * size + 20, []  # headings stand above, so "next to" would be unclear
        draw.line([(0, bottom), (SIZE, bottom)], fill=ink)
    else:
        gap = size + rng.randint(5, 13)
        top = rng.randint(20, max(21, SIZE - gap * (len(rows) + 1) - 60))
        right = rng.randint(400, 500)
        # The widest label and number still need a space between them.
        widest = max(bold.getlength(f"{a} : Rs. {rupees(b, commas)}") for a, b in [*rows, (name, total)])
        left = min(rng.randint(150, 235), right - widest - 12)
        table_above(draw, rng, small, top - 6, ink)
        colon, boxed, y = rng.random() < 0.5, rng.random() < 0.5, top
        # A second, smaller tax table at the left of the box.
        for i in range(rng.randint(0, 4)):
            draw.text((left - 20, y + i * gap), f"{rng.uniform(0, 900):.2f}", font=small, fill=ink, anchor="ra")
        for label, value in rows:
            draw.text((left, y), label + " :" * colon, font=f, fill=ink)
            draw.text((right, y), every + rupees(value, commas), font=f, fill=ink, anchor="ra")
            y += gap
            if boxed:
                draw.line([(left - 6, y - 4), (right + 6, y - 4)], fill=ink)
        if rng.random() < 0.3:
            draw.rectangle([left - 6, y - 3, right + 6, y + gap], fill=(214,) * 3)
        draw.text((left, y), name + " :" * colon, font=bold, fill=ink)
        draw.text((right, y), printed, font=bold, fill=ink, anchor="ra")
        bottom = y + gap + 4
        if boxed:
            draw.rectangle([left - 6, top - 6, right + 6, bottom - 4], outline=ink)
    for text in rng.sample([f"For, {rng.choice(v.SHOPS)}", "E. & O.E.", "Authorised Signatory",
                            f"A/C No. {rng.randrange(10 ** 9, 10 ** 12)}", "Goods once sold will not be taken back",
                            f"Outstanding: {rng.randrange(100, 30000)}.00"], rng.randint(1, 4)):
        bottom += rng.randint(4, 22)
        draw.text((rng.randint(5, 260), bottom), text, font=rng.choice([f, small, bold]), fill=ink)
        bottom += size
    scribbles(draw, rng)
    return paper, rows, total


def summary_example(rng, sign=None):
    """With a sign given, the question is always about the total behind it."""
    paper, rows, total = draw_summary(rng, sign)
    question, value = QUESTION, total
    if rows and sign is None and rng.random() < 0.4:
        label, value = rng.choice(rows)
        question, value = NEXT_TO.format(label), abs(value)
    answer = rupees(value, False).removesuffix(".00")
    return {"kind": "read", "question": question, "answer": answer, "response": response([], answer),
            "image": photograph(paper, rng), "source": "summary"}
