# SwapScan: the same thing, for less

**Anna Ymbern, Pati Cerda, Helena Collart, Jana Biosca. Team 3, PAIBS**

Find a product you usually buy, and the app shows the products closest to it
in name and ingredients, with what each one costs per kilo at Mercadona and
how much you would save. It covers 28 supermarket categories of Open Food
Facts in Spain, plus everything Mercadona sells.

**Try it online:** https://huggingface.co/spaces/helenacollart/same-thing-for-less
(the version from before 2 December: no barcode scanner, no list and no
estimated Eco-Score yet. Run it locally, below, for the current one.)

**In one number:** for two in three products with a price, one of the six
closest matches costs less, typically **27% less per kilo** (median, 2,432 of
3,672 products). Keeping only matches of 80% or more, it is still 25%.
[How we measured it](#how-much-it-saves).

## Run the demo

```bash
git clone https://github.com/annaymbern/Hackathon-Challenge1.git
cd Hackathon-Challenge1
pip install -r requirements.txt
streamlit run app/app.py
```

That is everything. The data and the product vectors are in the repository,
so the app needs no model download, no API key and no account. To only run
the app, `pip install -r deploy/space/requirements.txt` is enough and much
lighter: it leaves out PyTorch, which only training needs.

It opens in your browser on one example, Climent decaf ground coffee, whose
closest match is Hacendado's at 36% less per kilo. Two ways in:

- **Search**: pick an aisle, type a product (`yogur griego`, `aceite de
  oliva`, `Hacendado`), and choose it from the list.
- **Scan a barcode**: with the camera, or type the number under the stripes
  (try `8480000105707`). The barcode is read with zxing-cpp.

Then three tabs:

- **Closest match**: what the model thinks is the same product, mistakes included.
- **Cheaper**: the close matches that cost less per kilo, with the saving.
- **Greener**: the close matches with an Eco-Score at least as good as yours. Where Open
  Food Facts has no grade, our second model's estimate is shown, marked "est." with its
  confidence, only when it is at least 60% sure.

And **your list**: add products, and see each one next to its closest cheaper
match of 80% or more, and what the list would cost with those swaps for the
same amounts. By default only products with a price are shown; the sidebar
turns that off to see the model on all 24,391.

The first version, yogurts only, still runs: `streamlit run app/yogurts.py`.

## The data

| | Products | With ingredients | With a price |
|---|---|---|---|
| Open Food Facts, Spain, our 28 categories | 56,370 | 21,754 | |
| Mercadona products not in Open Food Facts | 2,018 | 1,413 | |
| **What the app searches** | **24,391** | | **3,791** |

- **Products** come from [Open Food Facts](https://world.openfoodfacts.org/)
  (ODbL), read from its official daily export
  ([openfoodfacts/product-database](https://huggingface.co/datasets/openfoodfacts/product-database),
  7.7 GB, 4.8 million products) by `src/build_off_export.py`. It reads one
  column at a time and keeps only the Spanish products, in 20 seconds; the
  same filter as one DuckDB query took 5 minutes, so DuckDB does the joins
  instead. Only 1,505 of Mercadona's 3,523 food barcodes
  are in Open Food Facts; for the rest we take the product from Mercadona's
  own listing, and the app says so.
- **Prices** are joined on the barcode, in SQL run by DuckDB over the Parquet
  files ([sql/catalogue.sql](sql/catalogue.sql)): Mercadona's
  shelf price from the day before, from
  [OpenCesta](https://github.com/ruvelro/opencesta) (ODbL), and
  [Open Prices](https://prices.openfoodfacts.org/) for other shops. Every
  shop's price per kilo is checked against its own pack size first
  (`src/supermarkets.py`).
- **Nutri-Score and Eco-Score** are Open Food Facts' own, shown on every
  product that has them.

## Does it work

Measured on 1,000 products held out of training. A suggestion is right if
Open Food Facts files it as the same kind of product (`src/off_benchmark.py`):

| Method | Precision@3 | 95% interval |
|---|---|---|
| Random | 1.3% | 0.9 - 1.8 |
| Shared word count (our declared baseline) | 43.2% | 40.8 - 45.5 |
| Jaccard | 56.1% | 53.7 - 58.4 |
| TF-IDF on pieces of words | 59.0% | 56.6 - 61.1 |
| Pretrained embeddings | 51.8% | 49.4 - 54.0 |
| Our yogurt model | 51.3% | 49.0 - 53.8 |
| **Finetuned on the 28 categories** | **68.2%** | **65.9 - 70.5** |
| Half TF-IDF, half finetuned (what the app uses) | 66.9% | 64.5 - 69.0 |

And on 347 Mercadona-Dia pairs that another project judged, where the hard
cases differ by one word (olive oil against olive pomace oil, Greek yogurt
against plain), ROC AUC (`src/external_benchmark.py`):

| Method | AUC | 95% interval |
|---|---|---|
| Shared word count | 0.51 | 0.45 - 0.58 |
| Pretrained embeddings | 0.40 | 0.32 - 0.47 |
| Finetuned on the 28 categories | 0.59 | 0.51 - 0.66 |
| TF-IDF on pieces of words | 0.77 | 0.70 - 0.84 |
| Half TF-IDF, half finetuned | 0.73 | 0.66 - 0.80 |

What the two tables say together: the finetuned model is the best at knowing
what kind of product something is, and the worst at noticing the one word
that changes it. TF-IDF is the opposite. The app averages the two, which
gives up 1.3 points on the first test and gains 0.14 AUC on the second.

Reproduce it:

```bash
python src/off_benchmark.py                      # the methods with no model
python src/off_benchmark.py --methods all        # everything; downloads our model
python src/external_benchmark.py --methods all
python src/finetune_off.py --positives 1 --plain-loop   # retrain: 30 min on a laptop
python src/build_index.py                        # the vectors the app reads
python src/savings.py                            # how much the app saves
```

Or in Colab, with nothing installed:
[03_reproduce_and_publish.ipynb](https://colab.research.google.com/github/annaymbern/Hackathon-Challenge1/blob/main/notebooks/03_reproduce_and_publish.ipynb).
The model is published as
[helenacollart/supermarket-similarity](https://huggingface.co/helenacollart/supermarket-similarity).

The yogurt-only results that came first (88.6% for our yogurt model, on 66
yogurts) are in [results/benchmark_full.txt](results/benchmark_full.txt) and
in [LOG.md](LOG.md), together with why they were easier than this.

## How much it saves

`src/savings.py` runs the Cheaper tab on every product with a price per kilo
or litre, with the app's default filters: same aisle, not the same product in
another size, the closest match that is cheaper in the same unit.

| Where the cheaper match is | Products with one | Median saving per kilo | Middle half |
|---|---|---|---|
| In the 40 closest (what the Cheaper tab searches) | 3,239 of 3,672 (88%) | 26% | 12% - 44% |
| In the 6 closest (on screen by default) | 2,432 (66%) | 27% | 13% - 44% |
| In the 6 closest, match 80% or more | 808 (22%) | 25% | 13% - 42% |

The saving barely moves as the match gets stricter, so it is not coming from
bad matches. But a close match is not always a substitute: in 15 random cases
from the second row, about half were something you would really buy instead
(Coca-Cola Light for Zero, one bread stick for a pack of three), and the rest
were the same kind of product but not the same thing (goat's milk for cow's,
pumpkin seeds for sunflower). That is the one-word problem from the second
table above. Per aisle, and every product with its match: `results/savings.txt`,
`results/savings.csv`.

## What is honest about it

- **It never invents a price.** 3,791 products have one; the rest say so.
  A saving is only shown when both prices are per kilo, or both per litre,
  and both passed the cross-check.
- **It never says two products are identical.** It says how close they are.
- **It says where everything came from.** Each product says whether it is
  from Open Food Facts or from Mercadona's website, and each price which
  shop it was seen in.
- **The tags it is scored on are not perfect.** We checked 39 yogurts by hand
  and the tags were right about five times in six.

## The code

| File | What it does |
|---|---|
| `src/build_off_export.py` | Spanish products from the official Open Food Facts export |
| `src/supermarkets.py` | Five Spanish chains: food filter, price cross-check, regional prices |
| `src/price_history.py` | Daily prices since 28 August, stored only when they change |
| `sql/catalogue.sql`, `src/join_prices.py` | The join on the barcode, in DuckDB: the table the app reads |
| `src/textprep.py` | Cleans names and ingredient text, the same for every method |
| `src/scoring.py` | Every method with no model, as a matrix of scores |
| `src/off_benchmark.py` | The 28-category benchmark |
| `src/external_benchmark.py` | The benchmark on pairs judged by OpenCesta, not by us |
| `src/finetune_off.py` | Finetunes the model on the 28 categories |
| `src/build_index.py` | Embeds the app's catalogue once |
| `src/savings.py` | How much the Cheaper tab saves, over every priced product |
| `src/ecoscore_model.py` | The second model: estimates the Eco-Score where Open Food Facts has none, writes `data/ecoscore_estimates.csv` |
| `src/word_conflict.py`, `src/learned_words.py` | Two tries at the one-word weakness (olive oil against olive pomace oil), see LOG.md, 2 Dec |
| `app/app.py`, `app/look.py` | The demo, and how it looks and why |
| `web/swapscan.html`, `web/fotos/` | A static prototype of the shopper's view, made from the same data: open the HTML with a double click, with the photos folder next to it |
| `deploy/build_space.py` | Publishes the app on Hugging Face Spaces |
| `extras/` | Side studies the app does not use, see [extras/README.md](extras/README.md) |
| `src/build_yogurt_dataset.py`, `src/evaluation.py`, `src/benchmark.py`, `src/finetune.py`, `src/similarity.py`, `app/yogurts.py`, `app/style.py` | The yogurt version |

## Tools, and what each one is for

| Tool | Job |
|---|---|
| pyarrow | Reading the 7.7 GB Open Food Facts export column by column |
| DuckDB | The joins and the report, in SQL over Parquet files |
| scikit-learn | TF-IDF, the strongest method with no AI, and the food classifier in `supermarkets.py` |
| sentence-transformers, PyTorch | The embedding model and its finetuning |
| Hugging Face | Where the data comes from, where our model lives, and where the app runs |
| Streamlit | The app |

## Data licences

Open Food Facts, Open Prices and OpenCesta are ODbL.
[EasyCompra](https://github.com/elopositor/EasyCompra-datos) states no
licence; we use it only for Mercadona and Dia ingredient lists, for a
non-commercial university project, with attribution. Carrefour is left out on
purpose: see LOG.md, 30 Nov.

Our decisions, including the ones that turned out wrong, are in
[LOG.md](LOG.md).


## Reading the benchmark

Precision@3 is the share of the top three suggestions that match the query product’s Open Food Facts category, averaged across queries. Two products in the same category can still differ in ingredients, flavour, or dietary suitability.
