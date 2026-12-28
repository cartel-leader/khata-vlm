"""Two small test sets of real photos. Never used for training.

india: 46 wholesale GST invoices (Kolkata), cropped to the box with the total. Source: "Indian
       Grocery Tax Invoice Image Dataset" by Surajit Sadhukhan, CC BY 4.0. Labels are ours.
cord:  receipts from the CORD-v2 test split (Indonesia), CC BY 4.0. Labels are theirs.
"""
import json
import re
from pathlib import Path

from PIL import Image

QUESTION = "What is the final total on this bill?"


def rupiah(text):
    """CORD writes sixty thousand as 60.000 or 60,000. Drop those separators, keep the digits."""
    text = re.sub(r"[.,](?=\d{3}(?:\D|$))", "", text)
    return re.sub(r"[.,]00(?=\D|$)", "", text)


def load_real(name, root="data/real"):
    folder = Path(root) / name
    rows = json.loads((folder / "labels.json").read_text())
    return [{"id": f"{name}-{r['file']}", "kind": "read", "question": QUESTION, "answer": r["total"],
             "image": Image.open(folder / r["file"]).convert("RGB")} for r in rows]
