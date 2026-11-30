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


def train_on_cpu(table, triplets, output_dir, base_model=BASE_MODEL, epochs=1,
                 batch_size=16, seed=RANDOM_SEED, max_length=64, lr=2e-5, log_every=25):
    """The same training as finetune.train, written out so it runs on a laptop.

    The library's fit() goes through a general-purpose trainer that, on our
    two-core machine, spent minutes on the first step. This loop does exactly
    what MultipleNegativesRankingLoss does: for each anchor, the positive must
    score higher than every other positive in the batch and than the chosen
    negative. Two choices make it fit a CPU:

      Texts are cut at 64 word pieces. The name and the first ingredients
      come first in the text, and they are what says what a product is; the
      tail of a long ingredient list is mostly additives.

      The word-embedding table (a quarter of a billion numbers, one row per
      word piece in fifty languages) is frozen. Our 12,000 products would
      only move the few thousand rows they use, and freezing it makes each
      step several times cheaper. The twelve layers above it are trained.
    """
    import random
    import time

    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer(base_model, device=device)
    model.max_seq_length = max_length
    transformer = model[0].auto_model
    transformer.embeddings.word_embeddings.weight.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr)
    texts = table['text'].tolist()
    steps = (len(triplets) + batch_size - 1) // batch_size * epochs
    warmup = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (steps - s) / max(1, steps - warmup))
        if s >= warmup else (s + 1) / warmup)

    def encode(batch):
        features = model.tokenize(batch)
        return F.normalize(model(features)['sentence_embedding'], dim=-1)

    model.train()
    step, started = 0, time.time()
    for _ in range(epochs):
        order = list(range(len(triplets)))
        random.shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = [triplets[i] for i in order[start:start + batch_size]]
            anchors = encode([texts[a] for a, _, _ in chunk])
            others = encode([texts[p] for _, p, _ in chunk] + [texts[n] for _, _, n in chunk])
            scores = anchors @ others.T * 20.0
            loss = F.cross_entropy(scores, torch.arange(len(chunk), device=scores.device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            step += 1
            if step % log_every == 0 or step == steps:
                rate = (time.time() - started) / step
                print(f'    step {step}/{steps}  loss {loss.item():.3f}  '
                      f'{rate:.1f} s/step, about {rate * (steps - step) / 60:.0f} min left',
                      flush=True)
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.save(str(output_dir))
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--positives', type=int, default=3)
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--output', default=str(OUTPUT_DIR))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--plain-loop', '--cpu-loop', dest='cpu_loop', action='store_true',
                        help='Use the plain training loop above (train_on_cpu). It uses a '
                             'GPU when there is one; the numbers in our log came from it.')
    parser.add_argument('--max-triplets', type=int, default=None,
                        help='Train on a random subset, to fit a time budget.')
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
    if args.max_triplets and len(triplets) > args.max_triplets:
        triplets = triplets[:args.max_triplets]  # already shuffled with the seed
        print(f'Using the first {len(triplets):,} triplets')
    if args.cpu_loop:
        saved = train_on_cpu(table, triplets, args.output, BASE_MODEL, args.epochs,
                             args.batch_size, args.seed)
    else:
        saved = train(table, triplets, args.output, BASE_MODEL, args.epochs,
                      args.batch_size, args.seed)
    print(f'Saved to {saved}. Now: python src/off_benchmark.py --methods all')


if __name__ == '__main__':
    main()
