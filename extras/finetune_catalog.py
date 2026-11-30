"""Finetune the embedding model on the whole Mercadona shelf.

finetune.py taught the model five kinds of yogurt. This teaches it the 148
subcategories Mercadona files its food under, from oil to frozen prawns, using
only the Mercadona products that catalog_benchmark.py keeps for training.

The negatives are chosen to be hard. A random "different" product for Greek
yogurt is usually something like bleach or chorizo, and the model learns
nothing from being told those are different. Here the different product
comes, when possible, from the same aisle but another subcategory: Greek
yogurt against custard, olive oil against sunflower oil, serrano ham against
cooked ham. Those are the mistakes the app would actually make.

    python src/finetune_catalog.py --dry-run     # check the data, train nothing
    python src/finetune_catalog.py               # train, save to models/finetuned_catalog
    python src/catalog_benchmark.py --methods all

Dia is never used for training, so the Dia and across tests in
catalog_benchmark.py measure whether what it learned carries over to a shop
that names and files things differently.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / 'src'))

import argparse
from pathlib import Path

import numpy as np

from catalog_benchmark import build_split, load_catalogue
from finetune import BASE_MODEL, RANDOM_SEED, train

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / 'models' / 'finetuned_catalog'
POSITIVES_PER_PRODUCT = 4


def build_triplets(table, train_index, positives=POSITIVES_PER_PRODUCT, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    pool = table.loc[train_index]
    by_sub = pool.groupby('subcategory').groups
    by_cat = pool.groupby('category').groups
    everything = np.array(pool.index)

    triplets, hard = [], 0
    for anchor, row in pool.iterrows():
        same = [i for i in by_sub[row['subcategory']]
                if i != anchor and pool.at[i, 'name_key'] != row['name_key']]
        if not same:
            continue
        near = [i for i in by_cat[row['category']] if pool.at[i, 'subcategory'] != row['subcategory']]
        for positive in rng.choice(same, size=min(positives, len(same)), replace=False):
            if near:
                negative = int(rng.choice(near))
                hard += 1
            else:
                negative = int(rng.choice(everything))
                while pool.at[negative, 'subcategory'] == row['subcategory']:
                    negative = int(rng.choice(everything))
            triplets.append((int(anchor), int(positive), negative))
    rng.shuffle(triplets)
    return triplets, hard


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--positives', type=int, default=POSITIVES_PER_PRODUCT)
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--output', default=str(OUTPUT_DIR))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    table = load_catalogue()
    split = build_split(table)
    is_train = {(c, str(s)) for c, s, sp in zip(split['chain'], split['sku'], split['split'])
                if sp == 'train'}
    train_index = [i for i, (c, s) in enumerate(zip(table['chain'], table['sku']))
                   if (c, str(s)) in is_train]
    test_keys = set(table.loc[[i for i in table.index if i not in set(train_index)], 'name_key'])
    # National brands are sold in both shops under the same name ("Mayonesa
    # Hellmann's"). Training on the Mercadona one would mean the Dia test had
    # already seen that text, so those few are left out of training.
    shared = [i for i in train_index if table.at[i, 'name_key'] in test_keys]
    train_index = [i for i in train_index if table.at[i, 'name_key'] not in test_keys]
    print(f'Left out of training because Dia sells the same name: {len(shared)}')
    triplets, hard = build_triplets(table, train_index, args.positives, args.seed)

    used = {i for t in triplets for i in t}
    leaked = {table.at[i, 'name_key'] for i in used} & test_keys
    print(f'Training products (Mercadona only): {len(train_index):,}')
    print(f'Triplets: {len(triplets):,}, of which {hard:,} with a same-aisle negative')
    print(f'Test product names inside the training data: {len(leaked)}'
          f'{"  <- PROBLEM" if leaked else "  (none, as it should be)"}')
    if args.dry_run:
        print('Dry run: nothing was trained.')
        return
    saved = train(table, triplets, args.output, BASE_MODEL, args.epochs, args.batch_size, args.seed)
    print(f'\nSaved to {saved}. Now: python src/catalog_benchmark.py --methods all')


if __name__ == '__main__':
    main()
