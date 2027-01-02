"""Crop the real photos to the total box and save them as 512 x 512 images in data/real/.

Get the raw files first:
  data/raw/india/  gst_real_*.jpg from kaggle.com/datasets/singhsandeep01/doctriage-indian-documents
  data/raw/grocery/  *.jpg from kaggle.com/datasets/surajitsadhukhan/indian-grocery-tax-invoice-image-dataset
  data/raw/cord/test.parquet  from huggingface.co/datasets/naver-clova-ix/cord-v2
Run: uv run --with pyarrow python scripts/prepare_real.py
"""
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageOps

from khata.data.real import rupiah

RAW, OUT = Path("data/raw"), Path("data/real")
TURN = {1: 0, 8: 90, 6: 270, 3: 180}  # EXIF orientation -> degrees that make the page upright


def save(image, box, path):
    image.crop(box).resize((512, 512), Image.LANCZOS).save(path, quality=92)


def india():
    out = OUT / "india"
    out.mkdir(parents=True, exist_ok=True)
    files = {p.name.removeprefix("gst_real_"): p for p in (RAW / "india").rglob("*.jpg")}
    labels = json.loads(Path("khata/assets/real_india.json").read_text())
    for r in labels:
        image = Image.open(files[r["file"]]).convert("RGB")
        save(image.rotate(TURN[r["orientation"]], expand=True), r["box"], out / r["file"])
    return out, labels


def india2():
    """61 other bills from the full dataset, made as small as the photos of the first set."""
    out = OUT / "india2"
    out.mkdir(parents=True, exist_ok=True)
    files = {p.name: p for p in (RAW / "grocery").rglob("*.jpg")}
    labels = json.loads(Path("khata/assets/real_india2.json").read_text())
    for r in labels:
        image = ImageOps.exif_transpose(Image.open(files[r["file"]])).convert("RGB")
        image = image.rotate(r["turn"], expand=True)
        image.thumbnail((1280, 1280), Image.LANCZOS)
        save(image, r["box"], out / r["file"])
    return out, labels


def cord():
    out = OUT / "cord"
    out.mkdir(parents=True, exist_ok=True)
    labels = []
    for n, row in enumerate(pq.read_table(RAW / "cord" / "test.parquet").to_pylist()):
        truth = json.loads(row["ground_truth"])
        lines = [(line["category"], w["quad"]) for line in truth["valid_line"] for w in line["words"]]
        total = truth["gt_parse"].get("total", {})
        value = total.get("total_price") if isinstance(total, dict) else None
        at = [q for category, q in lines if category == "total.total_price"]
        if not isinstance(value, str) or not at or not rupiah(value).strip("Rp. ").isdigit():
            continue
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        # A square as wide as the receipt, centred on the total.
        x0, x1 = min(q["x1"] for _, q in lines), max(q["x2"] for _, q in lines)
        side = int(min(1.08 * (x1 - x0), *image.size))
        left = int(min(max(0, (x0 + x1 - side) / 2), image.width - side))
        top = int(min(max(0, at[0]["y1"] - side / 2), image.height - side))
        save(image, (left, top, left + side, top + side), out / f"{n:03d}.jpg")
        labels.append({"file": f"{n:03d}.jpg", "total": rupiah(value).strip("Rp. ")})
    return out, labels


for folder, labels in (india(), india2(), cord()):
    (folder / "labels.json").write_text(json.dumps(labels, indent=1))
    print(folder, len(labels))
