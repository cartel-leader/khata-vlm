"""Draw a bill on paper, then make it look like a phone photo."""
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from khata.data.bill import money

SIZE = 512
FONT_DIR = Path(__file__).parent.parent / "assets" / "fonts"


@lru_cache(maxsize=256)
def font(family, size, bold=False):
    path = FONT_DIR / f"{family}-{'Bold' if bold else 'Regular'}.ttf"
    if not path.exists():  # VT323 has no bold
        path = FONT_DIR / f"{family}-Regular.ttf"
    return ImageFont.truetype(str(path), size)


def row_cells(bill, layout):
    return [{"sno": n, "name": i.name, "qty": i.qty, "rate": money(i.rate, layout["decimals"]),
             "amount": money(i.amount, layout["decimals"])} for n, i in enumerate(bill.items, 1)]


def fit(bill, layout, words, family, size, left=26, right=SIZE - 26, gap=9):
    """For a layout without fixed positions: the largest size up to `size` where all columns and
    rows have room, and where the columns go. The spare width is shared out by layout["gaps"]."""
    rows = row_cells(bill, layout)
    while True:
        widths = [max([font(family, size - 1, True).getlength(words[c])]
                      + [font(family, size).getlength(str(r[c])) for r in rows]) for c in layout["order"]]
        shares = layout["gaps"][:len(widths) - 1]
        spare = right - left - sum(widths) - gap * len(shares)
        height = SIZE - 7 * (size + 8) - 60  # what heading, summary and lines leave for the rows
        if size == 12 or (spare >= 0 and height / len(rows) >= size + 3):
            break
        size -= 1
    columns, x = [], left
    for c, width, share in zip(layout["order"], widths, [*shares, 0], strict=True):
        columns.append((c, x, "l") if c in ("sno", "name") else (c, x + width, "r"))
        x += width + gap + spare * share / sum(shares)
    # The summary label must not run into its number.
    label = max(font(family, size, True).getlength(words[k]) for k in ("subtotal", "total"))
    number = font(family, size, True).getlength(money(max(bill.total, bill.subtotal), True))
    summary_x = max(left, min(layout["summary_x"], columns[-1][1] - number - label - 2 * gap))
    return size, {**layout, "columns": columns, "summary_x": summary_x}


def draw_bill(bill, layout, words, family, size):
    if "order" in layout:
        size, layout = fit(bill, layout, words, family, size)
    paper = Image.new("RGB", (SIZE, SIZE), "white")
    d = ImageDraw.Draw(paper)
    cash = lambda p: money(p, layout["decimals"])
    left, right = 18, SIZE - 18

    def text(x, y, s, align="l", bold=False, extra=0, fill="black"):
        d.text((x, y), str(s), font=font(family, size + extra, bold), fill=fill,
               anchor={"l": "la", "r": "ra", "c": "ma"}[align])

    def rule(y):
        if layout["rule"] == "dashed":
            for x in range(left, right, 12):
                d.line((x, y, x + 6, y), fill="black", width=2)
        else:
            d.line((left, y, right, y), fill="black", width=2)

    y = 14
    if layout["title"] == "banner":
        d.rectangle((0, 0, SIZE, 42), fill=(40, 40, 40))
        text(SIZE // 2, 8, bill.shop, "c", True, 4, "white")
        y = 48
    elif layout["title"] == "center":
        text(SIZE // 2, y, bill.shop, "c", True, 4)
        y += size + 12
    else:
        text(left + 6, y, bill.shop, "l", True, 4)
        y += size + 12
    where, x = ("l", left + 6) if layout["title"] == "left" else ("c", SIZE // 2)
    text(x, y, f"Bill No {bill.number}   {bill.date}", where, extra=-3)
    y += size + 8

    top = y
    rule(y)
    y += 6
    for name, x, align in layout["columns"]:
        text(x, y, words[name], align, bold=True, extra=-1)
    y += size + 8
    rule(y)
    y += 6
    # Rows shrink a little when there are many items, so everything stays on the paper.
    step = min(size + 11, (SIZE - y - 4 * (size + 8) - 24) // len(bill.items))
    for cells in row_cells(bill, layout):
        for name, x, align in layout["columns"]:
            text(x, y, cells[name], align)
        y += step
    rule(y + 2)
    if layout["rule"] == "box":
        d.line((left, top, left, y + 2), fill="black", width=2)
        d.line((right, top, right, y + 2), fill="black", width=2)
    y += 10

    x, x_amount = layout["summary_x"], layout["columns"][-1][1]
    rows = [(words["subtotal"], cash(bill.subtotal), False)]
    if bill.gst:
        half = f"{bill.gst / 2:g}%"
        rows += [(f"CGST {half}", money(bill.cgst, True), False),
                 (f"SGST {half}", money(bill.sgst, True), False)]
    rows.append((words["total"], cash(bill.total), True))
    for label, value, bold in rows:
        text(x, y, label, bold=bold)
        text(x_amount, y, value, "r", bold=bold)
        y += size + 8
    return paper


def photograph(paper, rng):
    """Tilt, uneven light, paper colour, blur, noise and JPEG compression."""
    table = tuple(rng.randint(60, 190) for _ in range(3))
    img = paper.rotate(rng.uniform(-2.5, 2.5), Image.BICUBIC, fillcolor=table)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8)))
    x = np.asarray(img, dtype=np.float32)

    ramp = np.linspace(rng.uniform(0.72, 1), rng.uniform(0.72, 1), SIZE, dtype=np.float32)
    x = x * (ramp[None, :, None] if rng.random() < 0.5 else ramp[:, None, None])
    x = x * np.array([1, rng.uniform(0.95, 1), rng.uniform(0.86, 1)], dtype=np.float32)
    noise = np.random.default_rng(rng.getrandbits(32)).standard_normal((SIZE, SIZE, 1), np.float32)
    x = x + noise * rng.uniform(0, 9)

    buf = io.BytesIO()
    Image.fromarray(x.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=rng.randint(55, 95))
    return Image.open(buf).convert("RGB")
