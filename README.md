# KhataVLM

A nano vision-language model (223M parameters) that reads Indian bills and checks their arithmetic.
Work in progress: the data, a baseline and the model are here, training comes next.

![Sample bills](docs/sample_bills.png)

## Model

| Part | Parameters | |
|---|---|---|
| Vision encoder, SigLIP2-B/16 at 512 px | 86.4M | pretrained |
| Connector: 2x2 pixel shuffle and one linear layer | 1.8M | trained from random weights |
| Language model, SmolLM2-135M-Instruct | 134.5M | pretrained |

The image becomes 256 tokens placed before the question in one sequence. See `khata/model/`.

## First check: learn 8 bills

Before any long training, `scripts/overfit.py` checks that the model can learn 8 bills perfectly. All
8 get the same question, so it has to look at the image. After 23 steps (26 seconds on a T4) it
writes all 8 answers exactly. When the images are swapped, all 8 answers follow the image.

## Data

Training bills are generated on the fly from a seed, so nothing is stored. Half of them contain one
mistake in a line amount, the subtotal, the GST or the total.

| Split | Different from training |
|---|---|
| `val`, `test` | nothing, only new bills |
| `ood_length` | 9 or 10 items (training has 2 to 8) |
| `ood_layout` | new template, fonts and column headings |
| `ood_values` | new items, new shops and rates of Rs 1,000 to 2,999 (training stays below 1,000) |

There are four kinds of question: read a printed value, find an item by its name, work out the
correct total, and audit the bill.

Two small sets of real photos test reading only, on a crop around the final total:

- **india** (46): wholesale GST invoices from the [Indian Grocery Tax Invoice Image Dataset](https://www.kaggle.com/datasets/surajitsadhukhan/indian-grocery-tax-invoice-image-dataset)
  by Surajit Sadhukhan, CC BY 4.0, taken from the upright copies in
  [DocTriage Indian Documents](https://www.kaggle.com/datasets/singhsandeep01/doctriage-indian-documents).
  The totals were labelled for this project. All 46 belong to one shop, so layouts repeat.
- **cord** (95): Indonesian receipts from the [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
  test split, CC BY 4.0.

The photos are not in this repository. `scripts/prepare_real.py` rebuilds both sets.

## Baseline

SmolVLM-256M-Instruct with no training on this task. The ranges are 95% bootstrap intervals.

| Test | n | Accuracy | 95% interval |
|---|---|---|---|
| test, read a printed value | 150 | 75% | 68-82% |
| test, find an item by name | 150 | 51% | 43-59% |
| test, work out the correct total | 150 | 20% | 14-27% |
| test, audit (exact verdict and amount) | 150 | 9% | 5-14% |
| india, read the total | 46 | 61% | 46-76% |
| cord, read the total | 95 | 80% | 72-88% |

It can read a bill but not check one. Always answering "correct" would score 47% on the same audits.
Fewer than half of its audit replies contained a verdict that could be scored.

```bash
uv run python scripts/baseline.py --out outputs/baseline.json
```

## Run

```bash
uv sync
uv run pytest -m "not weights"
uv run python scripts/preview.py train 12 preview.png
```

Fonts in `khata/assets/fonts` are under the SIL Open Font License, included next to them.
