"""Save a grid of random bills with their question and answer, to check them by eye.

usage: python scripts/preview.py train 12 outputs/preview.png
"""
import sys

from PIL import Image, ImageDraw

from khata.data.dataset import make_example
from khata.data.render import SIZE, font

split, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cols, cell = 4, SIZE + 60
sheet = Image.new("RGB", (cols * (SIZE + 10), -(-n // cols) * cell), "white")
draw = ImageDraw.Draw(sheet)
for i in range(n):
    e = make_example(split, i)
    x, y = i % cols * (SIZE + 10), i // cols * cell
    sheet.paste(e["image"], (x, y))
    draw.text((x + 4, y + SIZE + 4), e["question"], font=font("Lato", 18), fill="black")
    draw.text((x + 4, y + SIZE + 28), e["answer"], font=font("Lato", 18, bold=True), fill="green")
sheet.save(out)
