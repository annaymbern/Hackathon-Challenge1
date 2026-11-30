"""Finetune the embedding model on the 28 Open Food Facts categories.

The yogurt model learned five kinds of yogurt. This one learns every kind
off_benchmark.py can read from the tags, across all 28 categories, from the
training products only. The negative in each example is a product of the
same category but an unrelated kind, when there is one: goat cheese against
cow's cheese, olive oil against sunflower oil. A random negative would mostly
be something like bleach against yogurt, which teaches nothing.

    python src/finetune_off.py --dry-run
    python src/finetune_off.py
    python src/off_benchmark.py --methods all
"""
import argparse
from pathlib import Path

import numpy as np

from finetune import BASE_MODEL, RANDOM_SEED, train
from off_benchmark import build_split, load

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / 'models' / 'finetuned_off'


def build_triplets(table, train_index, positives=3, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    pool = table.loc[train_index]
    by_kind = pool.groupby('kind').groups
    by_category = pool.groupby('top_category').groups
    tags = {i: set(t) for i, t in zip(pool.index, pool['tags'])}
    triplets, hard = [], 0
    for anchor, row in pool.iterrows():
        same = [i for i in by_kind[row['kind']]
                if i != anchor and pool.at[i, 'name_key'] != row['name_key']]
        if not same:
            continue
        unrelated = [i for i in by_category[row['top_category']]
                     if pool.at[i, 'kind'] != row['kind']
                     and pool.at[i, 'kind'] not in tags[anchor] and row['kind'] not in tags[i]]
        for positive in rng.choice(same, size=min(positives, len(same)), replace=False):
            if unrelated:
                negative = int(rng.choice(unrelated))
                hard += 1
            else:
                negative = int(rng.choice(pool.index))
                if pool.at[negative, 'kind'] == row['kind']:
                    continue
            triplets.append((int(anchor), int(positive), negative))
    rng.shuffle(triplets)
    return triplets, hard


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--positives', type=int, default=3)
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--output', default=str(OUTPUT_DIR))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    table = load()
    split = build_split(table)
    train_codes = set(split.loc[split['split'] == 'train', 'barcode'].astype(str))
    train_index = [i for i, b in enumerate(table['barcode']) if b in train_codes]
    test_names = set(table.loc[[i for i in table.index if table.at[i, 'barcode'] not in train_codes],
                               'name_key'])
    triplets, hard = build_triplets(table, train_index, args.positives, args.seed)
    used = {i for t in triplets for i in t}
    leaked = {table.at[i, 'name_key'] for i in used} & test_names
    print(f'Training products: {len(train_index):,} of {len(table):,}')
    print(f'Triplets: {len(triplets):,}, {hard:,} with a same-category negative')
    print(f'Test product names inside the training data: {len(leaked)}'
          f'{"  <- PROBLEM" if leaked else "  (none, as it should be)"}')
    if args.dry_run:
        return
    saved = train(table, triplets, args.output, BASE_MODEL, args.epochs, args.batch_size, args.seed)
    print(f'Saved to {saved}. Now: python src/off_benchmark.py --methods all')


if __name__ == '__main__':
    main()
