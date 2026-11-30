# Find a similar yogurt

**Anna Ymbern, Pati Cerda, Helena Collart, Jana Biosca — Team 3, PAIBS**

Pick the yogurt you usually buy, and the app shows you the ones whose
ingredients are closest to it, with their price per kilo when we have it.

## Run the demo

```bash
git clone https://github.com/annaymbern/Hackathon-Challenge1.git
cd Hackathon-Challenge1
pip install -r requirements.txt
streamlit run app/app.py
```

That is everything. The data is in the repository, and the model downloads
itself from Hugging Face the first time you run it (about 450 MB, a minute or
two). Nothing to configure, no API key, no account.

It opens in your browser. Pick a yogurt from the box at the top, and turn on
**Compare both models** in the sidebar to see the model we trained next to the
one we started from, on whatever product you choose.

## What it does, and why it needs AI

Deciding that two yogurts are the same kind of thing is harder than it sounds.
Ingredient lists are free text written by volunteers, in a different order
every time, and half of the Spanish catalogue has them in Italian, English,
German or Croatian. "Leche entera, fermentos lácticos" and "latte intero,
fermenti lattici" describe the same product and share no word at all.

So we turn each ingredient list into a vector with a sentence-embedding model,
and the nearest vectors are the most similar products. Then we finetuned that
model on our own products, teaching it which distinctions matter in a
supermarket, using the Open Food Facts subcategory tags as the training signal.

## Does it work

Measured on 66 products held out of training, percentage of the three
suggestions that are the same type as the one searched:

| Method | Overall | Query in Spanish | Query in another language |
|---|---|---|---|
| Random pick | 42.4% | 46.3% | 21.7% |
| Shared word count | 65.4% | 67.1% | 54.5% |
| Jaccard | 74.5% | 77.4% | 58.3% |
| Pretrained embeddings | 81.9% | 84.1% | 68.2% |
| **Our finetuned model** | **88.6%** | **89.1%** | **86.2%** |

The last column is the result we care about. Counting words loses about 19
points when the ingredients are not in Spanish. Our model loses 3.

Reproduce it:

```bash
python src/finetune.py                              # trains, about 5 minutes
python src/benchmark.py --methods all --split test  # prints the table
```

The seed is fixed, so you should get the same numbers. Full results and the
caveats are in [results/](results/) and [LOG.md](LOG.md).

## The whole supermarket

The yogurts were the proof of concept. The project now covers the full food
shelf of five Spanish chains, from the daily snapshots of
[OpenCesta](https://github.com/ruvelro/opencesta) and
[EasyCompra](https://github.com/elopositor/EasyCompra-datos):

| | Listed | Food | Shop's own categories | Food with ingredients |
|---|---|---|---|---|
| Mercadona | 4,920 | 3,541 | yes, 148 | 2,474 |
| Dia | 5,569 | 4,438 | yes, 237 | 616 |
| Ahorramas | 4,469 | 3,095 | no | no |
| Alimerka | 4,468 | 4,262 | no | no |
| Lidl | 220 | 172 | no | no |

Plus three months of daily prices for Mercadona, Dia and Ahorramas
(`data/price_history.parquet`), and every shop's price per kilo checked
against its own pack size (`price_check` and `price_per_unit_safe`).

```bash
python src/supermarkets.py        # rebuild the catalogue, a few seconds
python src/price_history.py       # rebuild the price history, about a minute
```

### How we measure it there

The yogurt benchmark uses Open Food Facts tags. On the whole shelf we use
something no method reads: the subcategory the shop itself filed the product
under. Precision@3 on 1,000 products per test:

| Method | Inside Mercadona | Inside Dia | Mercadona → Dia, same aisle |
|---|---|---|---|
| Random | 1.3% | 1.0% | 5.6% |
| Shared word count | 56.8% | 60.4% | 46.1% |
| Jaccard | 69.5% | 69.2% | 63.1% |
| TF-IDF on word pieces | 69.0% | 70.4% | 66.1% |

And on 347 Mercadona–Dia pairs that someone else judged
(`src/external_benchmark.py`), ROC AUC: shared words 0.51, Jaccard 0.50,
TF-IDF on word pieces 0.77. Counting words is a coin toss on the hard pairs,
which our yogurt benchmark did not show.

```bash
python src/catalog_benchmark.py                  # the table above
python src/external_benchmark.py                 # the AUCs
python src/finetune_catalog.py                   # train on Mercadona only
python src/catalog_benchmark.py --methods all    # adds the embedding models
```

Or in Colab:
[03_whole_catalogue.ipynb](https://colab.research.google.com/github/annaymbern/Hackathon-Challenge1/blob/main/notebooks/03_whole_catalogue.ipynb)

## What is honest about it

- **It never invents a price.** Only 8 of our 300 yogurts have one. The rest
  say "no price" instead of guessing.
- **It never says two products are identical.** It says how similar the
  ingredients are, which is a smaller claim.
- **It says which model it is using.** A result from the pretrained model is
  never passed off as a result from ours.
- **77 of 300 products have no subcategory tag**, so we cannot score the
  suggestions that land on them. We report those separately rather than
  counting them as mistakes.

## The code

| File | What it does |
|---|---|
| `src/build_yogurt_dataset.py` | Downloads products from Open Food Facts and prices from Open Prices. Category and country are parameters |
| `src/textprep.py` | Cleans names and ingredient text. Every method reads the same text, so none gets an advantage |
| `src/evaluation.py` | Decides what counts as a correct suggestion, and builds the evaluation set |
| `src/baselines.py` | The methods with no AI in them: shared word count, Jaccard, random |
| `src/similarity.py` | The embedding model and the nearest-neighbour search |
| `src/finetune.py` | Trains the model on our products, holding the test set out first |
| `src/benchmark.py` | Runs every method over the same products and prints the comparison |
| `src/pricing.py` | Reads the quantity field and works out euros per kilo |
| `src/mercadona_yogures.py` | Our first Mercadona scraper, for yogurts. Superseded by `supermarkets.py` |
| `src/supermarkets.py` | The five-chain catalogue: food filter, price cross-check, regional prices |
| `src/price_history.py` | Daily prices since 28 August, stored only when they change |
| `src/cross_chain_prices.py` | The same product at Mercadona and Dia: which is cheaper |
| `src/catalog_benchmark.py` | The whole-shelf benchmark, judged by the shops' own categories |
| `src/external_benchmark.py` | The benchmark on pairs labelled by OpenCesta, not by us |
| `src/finetune_catalog.py` | Finetunes on Mercadona's subcategories, with same-aisle hard negatives |
| `src/build_catalog.py` | Downloads 28 categories from Open Food Facts (needs a machine that can reach it) |
| `app/app.py` | The demo |

Rebuild the dataset from scratch, or try another category:

```bash
python src/build_yogurt_dataset.py                       # Spanish yogurts
python src/build_yogurt_dataset.py --category en:cheeses # anything else
```

## Train it in the browser instead

If you would rather not install anything, the whole pipeline runs in Colab:

[02_finetune_and_benchmark.ipynb](https://colab.research.google.com/github/annaymbern/Hackathon-Challenge1/blob/main/notebooks/02_finetune_and_benchmark.ipynb)

## Data

- [Open Food Facts](https://world.openfoodfacts.org/), ODbL. 300 yogurts sold
  in Spain, in `data/yogurts_spain.parquet`.
- [Open Prices](https://prices.openfoodfacts.org/), joined on the barcode.
  Coverage outside France is thin, which is why only 8 of our products have a
  price.
- [OpenCesta](https://github.com/ruvelro/opencesta), ODbL. Daily snapshots of
  Mercadona, Dia and Ahorramas, their judged Mercadona–Dia pairs, and their
  matched equivalences. It respects robots.txt and refuses to evade bot
  detection, which is why we chose it.
- [EasyCompra](https://github.com/elopositor/EasyCompra-datos), no licence
  stated. Ingredients for Mercadona and Dia, and the Lidl and Alimerka
  catalogues. Carrefour is left out on purpose: see LOG.md, 30 Nov.
- The finetuned model:
  [helenacollart/yogurt-similarity](https://huggingface.co/helenacollart/yogurt-similarity)

## What we would do next

Run the embedding models on the whole-shelf benchmarks and train the
catalogue model, then move the app from 300 yogurts to the full shelf, with
the comparison across shops in the middle of it.

Our decisions, including the ones that turned out wrong, are in
[LOG.md](LOG.md).
