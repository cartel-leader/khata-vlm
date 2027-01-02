# KhataVLM

A nano vision-language model (223M parameters) that reads Indian bills and checks their arithmetic.
Work in progress: the data, a baseline, the model, supervised training and a fair comparison of GRPO
(reinforcement learning) with simpler methods, a second round on wider bills and a third on real photos are here.
A comparison with more training methods comes next.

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

A second, wider kind of bill (`train_wide`) has 2 to 12 items, prices of 2 to 5 digits, thousands of item names
and random column orders and headings. A third of its bills stay as they were, so the model does not forget them.
Its test sets go beyond it in one way each:

| Split | Different from the wider training bills |
|---|---|
| `val_wide`, `test_wide` | nothing, only new bills |
| `far_length` | 13 or 14 items |
| `far_names` | 40 item names that training never uses, not even one word of them |
| `far_prices` | prices of 6 digits |
| `far_layout` | new column orders, fonts and headings |

There are four kinds of question: read a printed value, find an item by its name, work out the
correct total, and audit the bill.

Five sets of real photos test reading only, on a crop around the final total:

- **india** (46): wholesale GST invoices from the [Indian Grocery Tax Invoice Image Dataset](https://www.kaggle.com/datasets/surajitsadhukhan/indian-grocery-tax-invoice-image-dataset)
  by Surajit Sadhukhan, CC BY 4.0, taken from the upright copies in
  [DocTriage Indian Documents](https://www.kaggle.com/datasets/singhsandeep01/doctriage-indian-documents).
  The totals were labelled for this project. All 46 belong to one shop, so layouts repeat.
- **india2** (61): other bills from the same dataset, labelled later. 15 have a rupee sign before the total.
- **cord** (95): Indonesian receipts from the [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
  test split, CC BY 4.0.
- **sroie** (141): Malaysian receipts from the test split of [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE),
  CC BY 4.0. 150 drawn at random, minus 9 that are in there twice.
- **pharmacy** (30): [Indian pharmacy invoices](https://huggingface.co/datasets/rajdeepsingh67/indian-pharmacy-invoices)
  from Surat, CC BY 4.0. The totals were labelled for this project. Training never sees an invoice design of this set.

For training there are 1,200 other photos: 644 from CORD, 472 from SROIE and 84 pharmacy invoices. Receipts that
look like a copy of a test photo were left out.

The photos are not in this repository. `scripts/prepare_real.py` and `scripts/prepare_photos.py` rebuild all sets.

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

## Supervised training

The model sees a bill, a question and the right answer with its working. For the first 500 steps only
the connector learns, because it starts from random weights. Then all parts learn, with smaller steps for
the pretrained ones. See `khata/train/sft.py`.

**Run 1** (128,000 bills) did sums well but could not look up an item by its name: 84 of 184 right,
where picking a random row gives 39%. The first bills had little variety. The new ones vary
more, every line of the working starts with the item name, and single items are asked for more often.

**Run 2** (80,000 of the new bills, 98 minutes on two T4 GPUs) started from the weights of run 1:

| Test | Read | Find | Total | Audit |
|---|---|---|---|---|
| test | 99.0% | 99.5% | 90.8% | 89.0% |
| ood_length, 9 or 10 items | 95.5% | 73.5% | 2.0% | 2.5% |
| ood_layout, unseen layout | 54.0% | 79.0% | 32.0% | 27.5% |
| ood_values, new items and prices | 54.5% | 36.0% | 1.5% | 2.0% |
| india, real photos | 17.4% | | | |
| cord, real photos | 0.0% | | | |

400 questions per type on test, 200 on the harder sets. On familiar bills every remaining mistake in a
total or an audit is a calculation slip. On the harder sets the model treats the limits of its training
data as rules: it writes the right number of rows on only 53 of 400 longer bills, and drops a digit
from prices above 999. Real photos are far below SmolVLM (61% and 80%).

All numbers are in `results/sft_run1.json` and `results/sft_run2.json`.

## Does GRPO help?

All methods start from the same half-trained model and get the same 2,400 bills, 150 steps and LoRA
layers. Only the lesson differs. Sums are totals and audits together, 800 questions, mean of two seeds:

| Method | What it learns from | Sums | Find | Training on one T4 |
|---|---|---|---|---|
| start | | 67.1% | 96.5% | |
| rejection | its own right answers | 74.3% | 93.9% | 129 min |
| GRPO | a score for each of 8 answers | 74.6% | 97.1% | 113 min |
| worked solutions (SFT) | the full correct working | 77.9% | 98.2% | 18 min |

![Accuracy per method](docs/comparison.png)

GRPO works: 7.5 points better than the start (95% interval 5.3 to 9.8) without seeing the solutions of these bills.
But when the solutions exist, copying them is 3.3 points better (1.9 to 4.7) and six times faster.
Simply training longer on many more bills gives 89.9%. On the harder sets every method stays within 4 points of the start.

An early GRPO run on sums alone got better at sums and forgot how to look up one item (96.5% to 83.5%),
so the runs above mix in some of those questions.

All numbers are in `results/comparison.json`, the reasons for wrong sums in `results/errors.json`.

## Bills unlike the training bills

The first model had learned the limits of its training data as rules: it wrote too few rows on 347 of 400 longer
bills and dropped a digit from most longer prices. A second round on the wider bills (72,000 bills, 98 minutes on
two T4 GPUs) fixed that. Scores are the share of right totals and audits.

| Test set | First model | Trained on wider bills | SmolVLM-256M |
|---|---|---|---|
| Familiar bills | 89.9% | 92.0% | 14.7% |
| 9 to 10 items | 2.2% | 89.0% | |
| New names, 4-digit prices | 1.8% | 88.2% | |
| One unseen layout | 29.8% | 70.8% | |
| Wide bills, like the second round | 9.7% | 79.5% | 14.0% |
| **Beyond the second round, one new thing each** | | | |
| Names never seen in training | 8.3% | 73.3% | 12.0% |
| New column orders, fonts and headings | 2.0% | 28.3% | 7.3% |
| 13 to 14 items | 0.0% | 14.7% | 11.3% |
| 6-digit prices | 0.0% | 14.0% | 8.7% |

![Accuracy by length](docs/limits.png)

The limit moved, it did not disappear: 9 to 10 items and 4-digit prices are now inside the training range,
and the model drops a digit again at 6 digits.

One seed. SmolVLM answered 75 or 150 questions per type, our models 150 to 400.

All numbers are in `results/wide_bills.json`, the reasons for wrong sums in `results/wide_errors.json`.

## Real photos

Generated bills were not enough: the second-round model read the total on 22% of real Indian bills and on
0% of CORD receipts. So the third round mixes 35% real photos, 20% generated close-ups of invoice totals and 45%
generated bills (64,000 examples, 82 minutes on two T4 GPUs). Each test was scored once, after training.

| Real photos, right totals | Before | After (95% interval) | SmolVLM-256M |
|---|---|---|---|
| india, 46 | 21.7% | **65.2%** (52 to 78) | 60.9% |
| pharmacy, 30 | 43.3% | **86.7%** (73 to 97) | 93.3% |
| cord, 95 | 0.0% | **86.3%** (79 to 93) | 80.0% |
| sroie, 141 | 3.5% | **85.1%** (79 to 91) | 52.5% |

It is clearly better than SmolVLM on SROIE. On the other three the difference can be luck. Totals and audits
on familiar generated bills stayed the same (92.0% before, 91.2% after). Two hard sets lost a little: 13 to 14 items
(14.7% to 10.0%) and finding names never seen in training (73.3% to 64.7%).

**The rupee sign.** The model read ₹ as a digit: ₹17142 became 31742. The generated close-ups had only ever printed
"Rs." or nothing. So I first labelled the 61 new bills of india2, then added the sign to the close-ups and trained
27 minutes more:

| Real photos, all five sets | Before | After |
|---|---|---|
| Wrong answers with a false first digit | 16 | **2** |
| Right totals with a rupee sign, both Indian sets | 15 of 30 | 22 of 30 |
| Right totals, all | 302 of 373 | 302 of 373 |

The model hardly ever reads the sign as a digit now, but the score did not rise: other digit mistakes went up
by about as much. Totals and audits on generated bills
close to the training bills fell from 84.8% to 82.6%.

**What still fails.** Single digits that get lost or changed, mostly in long numbers.

**Limits.**
- The model gets a square crop that contains the total, not the full page. SmolVLM got the same crops.
- The 46 Indian bills come from one shop, and I had looked at them before making the close-ups.
- The CORD and SROIE tests are the same kind of receipts as in training.
- Only reading the total was tested on real photos. Auditing them was not. One run, one seed.
- Pharmacy labels: two OCR programs, then every total checked by eye. 126 of 134 invoices were kept.

All numbers are in `results/real_photos.json` and `results/real_photos_smolvlm.json`, those of the rupee sign in
`results/rupee_sign.json` and `results/rupee_sign_counts.json`.

## Run

```bash
uv sync
uv run pytest -m "not weights"
uv run python scripts/preview.py train 12 preview.png
uv run --with pyarrow python scripts/prepare_photos.py tests                # two test sets of real photos
uv run python scripts/train_sft.py                                          # one GPU
uv run torchrun --nproc_per_node 2 scripts/train_sft.py                     # two GPUs
uv run python scripts/train_sft.py configs/sft_wide.yaml train.init=weights.pt    # second round, wider bills
uv run python scripts/train_sft.py configs/sft_photos.yaml train.init=weights.pt train.photos=photos.pt    # third
uv run python scripts/train_grpo.py train.init=weights.pt                    # GRPO, one GPU
GPUS=2 scripts/kaggle_run.sh scripts/train_sft.py khata-sft 10800           # on Kaggle
```

The fonts in `khata/assets/fonts` come with their own open licences, included next to them.
