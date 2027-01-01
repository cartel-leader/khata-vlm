"""Get the real photos ready: two more test sets, and one file with all training photos.

uv run --with pyarrow python scripts/prepare_photos.py tests     data/real/sroie and data/real/pharmacy
uv run --with pyarrow python scripts/prepare_photos.py photos    photos.pt (downloads 2.6 GB, use Kaggle)
"""
import io
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

from khata.data.photos import (
    NEXT_TO,
    finger,
    left_of,
    numbers,
    pairs,
    plain,
    random_crop,
    same_receipt,
    square,
)
from khata.data.real import QUESTION

ROOT = Path(os.environ.get("KHATA_ROOT", Path(__file__).resolve().parent.parent))
RAW, REAL = Path(os.environ.get("KHATA_RAW", "data/raw")), ROOT / "data/real"
HUB = "https://huggingface.co/datasets"
CORD = [f"train-0000{i}-of-00004-{x}" for i, x in enumerate(
    ("b4aaeceff1d90ecb", "7dbbe248962764c5", "688fe1305a55e5cc", "2d0cd200555ed7fd"))]
FILES = {"cord": (f"{HUB}/naver-clova-ix/cord-v2", {"train": CORD, "test": ["test-00000-of-00001-9c204eb3f4e11791"]}),
         "sroie": (f"{HUB}/jsdnrs/ICDAR2019-SROIE", {"train": ["train-00000-of-00001"], "test": ["test-00000-of-00001"]}),
         "pharmacy": (f"{HUB}/rajdeepsingh67/indian-pharmacy-invoices",
                      {"all": [f"{s}-00000-of-00001" for s in ("dev", "holdout", "blind")]})}
PHARMACY_CROP = 520  # pixels of a page that is 1447 or 2048 wide


def rows(source, split):
    page, names = FILES[source][0], FILES[source][1][split]
    for name in names:
        path = RAW / source / f"{name}.parquet"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{page}/resolve/main/data/{name}.parquet", path)
        for batch in pq.ParquetFile(path).iter_batches(16):
            yield from batch.to_pylist()


def open_image(row):
    return Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")


def cord_photo(row):
    truth = json.loads(row["ground_truth"])
    words = [(w["text"], (min(q["x1"], q["x4"]), min(q["y1"], q["y2"]), max(q["x2"], q["x3"]), max(q["y3"], q["y4"])),
              line["category"]) for line in truth["valid_line"] for w in line["words"] for q in [w["quad"]]]
    total = truth["gt_parse"].get("total", {})
    value = total.get("total_price") if isinstance(total, dict) else None
    # The price can come as several words, such as "Rp" and "60.000".
    at = [box for text, box, category in words if category == "total.total_price" and plain(text)]
    ok = isinstance(value, str) and plain(value) and at and plain(value) in {
        plain(t) for t, _, c in words if c == "total.total_price"}
    return [(t, b) for t, b, _ in words], (plain(value), at[-1]) if ok else None


def sroie_photo(row):
    lines = [(text, tuple(box)) for text, box in zip(row["words"], row["bboxes"])]
    value, found = plain(row["entities"].get("total") or ""), []
    for text, box in lines:
        if value is None or value not in [plain(t) for t in re.findall(r"\d[\d.,]*", text)]:
            continue
        middle, height = (box[1] + box[3]) / 2, box[3] - box[1]
        beside = " ".join(t for t, b in lines if abs((b[1] + b[3]) / 2 - middle) < 0.6 * height).lower()
        if "total" in beside and "sub" not in beside:
            found.append((box[1], box))
    return lines, (value, max(found)[1]) if found else None


def odd(tokens, box):
    return any(re.search(r"\d\.\d{3}(?!\d)", t) for t, b in tokens
               if b[2] <= box[2] and b[0] >= box[0] and b[1] >= box[1] and b[3] <= box[3])


def width(tokens):
    return min(b[0] for _, b in tokens), max(b[2] for _, b in tokens)


def pharmacy_labels():
    return {r["file"].removesuffix(".jpg"): r
            for r in json.loads((ROOT / "khata/assets/real_pharmacy.json").read_text())}


def make_tests():
    sets, prints = {"sroie": [], "pharmacy": []}, {}
    for row in rows("sroie", "test"):
        tokens, total = sroie_photo(row)
        if total:
            x0, x1 = width(tokens)
            image = open_image(row)
            middle = ((x0 + x1) / 2, total[1][1], (x0 + x1) / 2, total[1][3])
            prints[row["key"]] = {"finger": finger(image), "numbers": numbers(tokens)}
            sets["sroie"].append((row["key"], image, square(image.size, middle, 1.08 * (x1 - x0)), total[0]))
    # Some receipts are in the test split twice. Keep one of each.
    chosen, seen = [], []
    for photo in random.Random(0).sample(sets["sroie"], 150):
        if not any(same_receipt(prints[photo[0]], s) for s in seen):
            chosen.append(photo)
            seen.append(prints[photo[0]])
    sets["sroie"] = chosen
    labels = pharmacy_labels()
    for row in rows("pharmacy", "all"):
        r = labels.get(row["id"])
        if r and r["use"] == "test":
            image = open_image(row)
            sets["pharmacy"].append((row["id"], image, square(image.size, r["box"], PHARMACY_CROP, 0.7, 0.6), r["total"]))
    for name, photos in sets.items():
        out = REAL / name
        out.mkdir(parents=True, exist_ok=True)
        for key, image, box, _ in photos:
            image.crop(box).resize((512, 512), Image.LANCZOS).save(out / f"{key}.jpg", quality=92)
        (out / "labels.json").write_text(json.dumps(
            [{"file": f"{key}.jpg", "total": total} for key, _, _, total in sorted(photos, key=lambda p: p[0])], indent=1))
        print(name, len(photos))


def make_photos():
    photos, tests = [], []
    readers = {"cord": cord_photo, "sroie": sroie_photo}
    for source, reader in readers.items():
        for row in rows(source, "test"):
            tests.append({"finger": finger(open_image(row)), "numbers": numbers(reader(row)[0])})
    left_out = Counter()
    for source, reader in readers.items():
        for row in rows(source, "train"):
            tokens, total = reader(row)
            asks = [(NEXT_TO.format(label), value, box) for label, value, box in pairs(tokens)]
            if source == "sroie":  # 2.600 is a petrol price in Malaysia, not two thousand six hundred
                asks = [a for a in asks if not odd(tokens, a[2])]
            asks += [(QUESTION, total[0], left_of(tokens, total[1])[1])] if total else []
            if not asks:
                left_out[source, "no clear number"] += 1
                continue
            image = open_image(row)
            photo = {"finger": finger(image), "numbers": numbers(tokens)}
            if any(same_receipt(photo, t) for t in tests):
                left_out[source, "also in a test set"] += 1
                continue
            x0, x1 = width(tokens)
            scale = min(1, 800 / (x1 - x0))  # big enough to zoom in, small enough to load fast
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
            asks = [(q, a, [round(v * scale) for v in box]) for q, a, box in asks]
            photos.append({"source": source, "image": image, "unit": round(1.08 * (x1 - x0) * scale), "asks": asks} | photo)
    labels = pharmacy_labels()
    for row in rows("pharmacy", "all"):
        r = labels.get(row["id"])
        if r and r["use"] == "train":
            x0, y0, x1, y1 = r["box"]
            box = [max(0, x0 - 5 * (y1 - y0)), y0, x1, y1]  # room for the name of the total
            photos.append({"source": "pharmacy", "image": open_image(row), "unit": PHARMACY_CROP,
                           "asks": [(QUESTION, r["total"], box)]})

    rng = random.Random(0)
    for source, n in (("cord", 60), ("sroie", 60), ("pharmacy", 12)):
        mine = [p for p in photos if p["source"] == source]
        for p in rng.sample([p for p in mine if any(a[0] == QUESTION for a in p["asks"])], n):
            p["use"] = "val"
        held_out = [p for p in mine if p.get("use") and "finger" in p]
        for p in mine:
            if "use" not in p and "finger" in p and any(same_receipt(p, h) for h in held_out):
                p["use"] = "left out"
        print(source, Counter(p.setdefault("use", "train") for p in mine), "questions", sum(len(p["asks"]) for p in mine))
    print("left out", dict(left_out))
    photos = [p for p in photos if p["use"] != "left out"]

    # Look at a few before training on them.
    sheet = Image.new("RGB", (6 * 300, 4 * 300))
    log = []
    for i, p in enumerate(rng.sample(photos, 24)):
        q, a, box = rng.choice(p["asks"])
        sheet.paste(random_crop(p["image"], box, p["unit"], rng).resize((296, 296)), (i % 6 * 300, i // 6 * 300))
        log.append(f"{i} {p['source']}: {q} {a}")
    sheet.save("photos_check.jpg")
    Path("photos_check.txt").write_text("\n".join(log))
    for p in photos:
        file = io.BytesIO()
        p.pop("finger", None), p.pop("numbers", None)
        p.pop("image").save(file, "JPEG", quality=88)
        p["jpeg"] = torch.frombuffer(bytearray(file.getvalue()), dtype=torch.uint8)
    torch.save(photos, "photos.pt")


if __name__ == "__main__":
    {"tests": make_tests, "photos": make_photos}[sys.argv[1]]()
