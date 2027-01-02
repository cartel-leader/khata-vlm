"""Real photos, generated close-ups and generated bills in one endless training set."""
import random

from khata.data.dataset import make_example
from khata.data.photos import Photos
from khata.data.summary import summary_example


class Mixed:
    def __init__(self, path, split, real, summary):
        self.photos, self.split, self.real, self.summary = Photos(path), split, real, summary

    def __getitem__(self, index):
        rng = random.Random(f"mix-{index}")
        choice = rng.random()
        if choice < self.real:
            return self.photos.example(rng)
        if choice < self.real + self.summary:
            return summary_example(rng)
        # Bills keep the old skills alive: finding items, totals and audits.
        return make_example(self.split, index)


def validation(path, n_summary=64):
    """Held-out training photos and new close-ups, always the same ones. "rupee": all have the sign."""
    rows = Photos(path, "val").fixed()
    for i in range(n_summary):
        rows.append({"id": f"summary-{i}", **summary_example(random.Random(f"val-{i}"))})
        rows.append({"id": f"rupee-{i}", **summary_example(random.Random(f"rupee-{i}"), "₹ "[:1 + i % 2])})
    return rows
