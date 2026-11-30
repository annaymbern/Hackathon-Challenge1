"""Embed the app's catalogue once, so the demo needs no model at all.

The app searches about 24,000 products: everything with an ingredient list,
plus everything with a price even if it has no ingredients (a melon, a
bottle of wine). Embedding them takes around ten minutes on a laptop, which
is too long to make a room wait, so it is done here and saved.

Every search in the app starts from a product already in the catalogue, so
the app never has to embed new text: with these vectors saved in the repo
(about 18 MB), it runs without downloading the 470 MB model. The model is
only needed to rebuild this file.

The file stores which model made it and a fingerprint of the texts. The app
checks the fingerprint and refuses a stale index, so a changed catalogue can
slow the demo down but can never show suggestions for the wrong products.

    python src/build_index.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from off_benchmark import off_model_name
from similarity import _fingerprint, embed
from textprep import product_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRODUCTS = PROJECT_ROOT / 'data' / 'products.parquet'
INDEX = PROJECT_ROOT / 'data' / 'app_index.npz'
# The model finetuned on the 28 categories (finetune_off.py). The label is
# what the fingerprint is made from, so the same model gives the same
# fingerprint on any machine, wherever its files live.
APP_MODEL_LABEL = 'paibs/finetuned-off-28-categories'


def fingerprint(texts):
    return _fingerprint(APP_MODEL_LABEL, list(texts))


def app_catalogue(path=PRODUCTS):
    table = pd.read_parquet(path)
    table = table[table['has_ingredients'] | table['price_eur'].notna()].reset_index(drop=True)
    # The legal name ("Yogur desnatado natural con edulcorantes") says what a
    # Mercadona product is when the shelf name is a brand ("+Proteínas"), so
    # it is read with the name when there is one.
    names = [f'{n} {l}' if isinstance(l, str) and l.strip() else n
             for n, l in zip(table['product_name'], table.get('legal_name', [None] * len(table)))]
    table['text'] = [product_text(n, i) for n, i in zip(names, table['ingredients_text'].fillna(''))]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=None,
                        help='Defaults to models/finetuned_off, or OFF_MODEL_ID on the Hub.')
    args = parser.parse_args()
    model = args.model or off_model_name()
    if not model:
        raise SystemExit('No finetuned model found. Run src/finetune_off.py first.')
    table = app_catalogue()
    vectors = embed(table['text'].tolist(), model, use_cache=False)
    np.savez_compressed(INDEX, vectors=vectors.astype(np.float16),
                        barcodes=table['barcode'].astype(str).to_numpy(),
                        model=np.array(APP_MODEL_LABEL),
                        fingerprint=np.array(fingerprint(table['text'])))
    print(f'{len(table):,} products embedded with {model}, saved to {INDEX}')


if __name__ == '__main__':
    main()
