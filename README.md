# KhataVLM

A nano vision-language model that reads Indian bills and checks their arithmetic.
Work in progress: the data and the answer checker are here, the model comes next.

![Sample bills](docs/sample_bills.png)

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

## Run

```bash
uv sync
uv run pytest -m "not weights"
uv run python scripts/preview.py train 12 preview.png
```

Fonts in `khata/assets/fonts` are under the SIL Open Font License, included next to them.
