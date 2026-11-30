# Same thing, for less

**Anna Ymbern, Pati Cerda, Helena Collart, Jana Biosca. Team 3, PAIBS**

Find a product you usually buy, and the app shows the products closest to it
in name and ingredients, with what each one costs per kilo at Mercadona and
how much you would save. It covers 28 supermarket categories of Open Food
Facts in Spain, plus everything Mercadona sells.

## Run the demo

```bash
git clone https://github.com/annaymbern/Hackathon-Challenge1.git
cd Hackathon-Challenge1
pip install -r requirements.txt
streamlit run app/app.py
```

That is everything. The data and the product vectors are in the repository,
so the app needs no model download, no API key and no account. It opens in
your browser: pick an aisle, type a product (`yogur griego`, `aceite de
oliva`, `Hacendado`), and choose it from the list.

The first version, yogurts only, still runs: `streamlit run app/yogurts.py`.

## The data

| | Products | With ingredients | With a price |
|---|---|---|---|
| Open Food Facts, Spain, our 28 categories | 56,370 | 21,754 | |
| Mercadona products not in Open Food Facts | 2,018 | 1,413 | |
| **What the app searches** | **24,391** | | **3,791** |

- **Products** come from [Open Food Facts](https://world.openfoodfacts.org/)
  (ODbL), read from its official daily export
  ([openfoodfacts/product-database](https://huggingface.co/datasets/openfoodfacts/product-database))
  by `src/build_off_export.py`. Only 1,505 of Mercadona's 3,523 food barcodes
  are in Open Food Facts; for the rest we take the product from Mercadona's
  own listing, and the app says so.
- **Prices** are joined on the barcode (`src/join_prices.py`): Mercadona's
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
python src/finetune_off.py --positives 1 --cpu-loop   # about 30 min on a laptop
python src/off_benchmark.py --methods all        # everything
python src/external_benchmark.py --methods all
python src/build_index.py                        # the vectors the app reads
```

The yogurt-only results that came first (88.6% for our yogurt model, on 66
yogurts) are in [results/benchmark_full.txt](results/benchmark_full.txt) and
in [LOG.md](LOG.md), together with why they were easier than this.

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
| `src/join_prices.py` | Joins the two on the barcode: the table the app reads |
| `src/price_history.py` | Daily prices since 28 August, stored only when they change |
| `src/textprep.py` | Cleans names and ingredient text, the same for every method |
| `src/off_benchmark.py` | The 28-category benchmark |
| `src/external_benchmark.py` | The benchmark on pairs judged by OpenCesta, not by us |
| `src/finetune_off.py` | Finetunes the model on the 28 categories |
| `src/build_index.py` | Embeds the app's catalogue once |
| `app/app.py` | The demo |
| `src/catalog_benchmark.py`, `src/cross_chain_prices.py` | Side studies on the supermarket data, see LOG.md |
| `src/build_yogurt_dataset.py`, `src/evaluation.py`, `src/benchmark.py`, `src/finetune.py`, `src/similarity.py`, `app/yogurts.py` | The yogurt version |

## Data licences

Open Food Facts, Open Prices and OpenCesta are ODbL.
[EasyCompra](https://github.com/elopositor/EasyCompra-datos) states no
licence; we use it only for Mercadona and Dia ingredient lists, for a
non-commercial university project, with attribution. Carrefour is left out on
purpose: see LOG.md, 30 Nov.

Our decisions, including the ones that turned out wrong, are in
[LOG.md](LOG.md).
