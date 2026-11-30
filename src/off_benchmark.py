"""Benchmark on the Open Food Facts catalogue, all 28 categories.

The yogurt benchmark judged a suggestion by five hand-picked subcategory
tags. With 28 categories there is no hand-picked list, so the kind of each
product is read from its own tags:

  Within its category (cheeses, say), a product's kind is the rarest tag it
  carries that at least five other products also carry: "en:goat-cheeses"
  rather than "en:cheeses". Tags that half the category shares say nothing,
  and tags fewer than five products share are too rare to compare against.

  A suggestion is right if it is the same kind, or if one kind is a narrower
  version of the other (a "plain Greek yogurt" for a "Greek yogurt"). The tags
  are entered by Open Food Facts contributors, independently of the text the
  methods read, which is why they can judge them.

Our hand check of 39 yogurts found the tags right about five times in six,
so every number here carries that much noise, for every method equally.

Products whose kind cannot be read are left out of both queries and
candidates: the app still shows them, but nothing could score them. Same rule
as before for the same product in another size: it is not a suggestion.

    python src/off_benchmark.py                  # methods that need no model
    python src/off_benchmark.py --methods all    # adds the embedding models
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import score_jaccard, score_random, score_tfidf, score_word_overlap
from textprep import clean, product_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / 'data'
SPLIT_PATH = DATA / 'off_split.csv'
RESULTS = PROJECT_ROOT / 'results' / 'off_benchmark'
SEED = 20261130
K = 3
MIN_SHARED = 5
MAX_SHARE = 0.5
TEST_FRACTION = 0.30


def product_kinds(table):
    """Each product's kind, read from its tags, within its top category."""
    kinds = pd.Series([None] * len(table), index=table.index, dtype=object)
    tag_lists = table['categories'].fillna('').map(lambda s: [t for t in s.split(',') if t])
    for category, rows in table.groupby('top_category').groups.items():
        counts = Counter(tag for i in rows for tag in set(tag_lists[i]))
        size = len(rows)
        for i in rows:
            usable = [(counts[t], -pos, t) for pos, t in enumerate(tag_lists[i])
                      if MIN_SHARED <= counts[t] <= MAX_SHARE * size]
            if usable:
                kinds[i] = min(usable)[2]
    return kinds, tag_lists


def load(with_ingredients_only=True):
    table = pd.read_parquet(DATA / 'off_spain.parquet')
    if with_ingredients_only:
        table = table[table['has_ingredients']]
    table = table[table['top_category'].ne('')].reset_index(drop=True)
    table['kind'], table['tags'] = product_kinds(table)
    table = table[table['kind'].notna()].reset_index(drop=True)
    table['text'] = [product_text(n, i) for n, i in zip(table['product_name'], table['ingredients_text'])]
    table['name_key'] = table['product_name'].map(clean)
    return table


def build_split(table, path=SPLIT_PATH, fraction=TEST_FRACTION, seed=SEED):
    """Train and test by product name, decided once and saved."""
    path = Path(path)
    if path.exists():
        saved = pd.read_csv(path, dtype={'barcode': str})
        missing = set(table['barcode']) - set(saved['barcode'])
        if missing:
            raise SystemExit(f'{path.name} does not cover {len(missing)} products. The data '
                             'changed: delete it, retrain, rerun, and log that the numbers '
                             'are not comparable with the earlier ones.')
        return saved
    rng = np.random.default_rng(seed)
    names = np.array(sorted(table['name_key'].unique()))
    rng.shuffle(names)
    test = set(names[:int(len(names) * fraction)].tolist())
    split = pd.DataFrame({'barcode': table['barcode'],
                          'split': ['test' if k in test else 'train' for k in table['name_key']]})
    split.to_csv(path, index=False)
    return split


def related(query_kind, query_tags, candidate_kind, candidate_tags):
    return (query_kind == candidate_kind or candidate_kind in query_tags
            or query_kind in candidate_tags)


def _embedding_scorer(model_name):
    def score(queries, candidates, rng=None):
        from similarity import embed
        everything = embed(list(candidates), model_name)
        lookup = {t: i for i, t in enumerate(candidates)}
        q = everything[[lookup[t] for t in queries]]
        return q @ everything.T
    return score


def _hybrid_scorer(model_name, weight=0.5):
    """Half pieces-of-words, half meaning.

    The two fail in different places: TF-IDF misses that "nata" and "crema"
    are the same thing, embeddings miss that "aceite de oliva" and "aceite de
    orujo de oliva" are not. Averaging the two cosine scores is the simplest
    way to let each cover for the other."""
    embedded = _embedding_scorer(model_name)

    def score(queries, candidates, rng=None):
        return (weight * np.asarray(score_tfidf(queries, candidates), dtype=np.float32)
                + (1 - weight) * np.asarray(embedded(queries, candidates), dtype=np.float32))
    return score


def off_model_name():
    import os
    local = PROJECT_ROOT / 'models' / 'finetuned_off'
    if (local / 'config.json').exists():
        return str(local)
    # Published on the Hugging Face Hub, with the card in deploy/model_card.md.
    return os.environ.get('OFF_MODEL_ID', 'helenacollart/supermarket-similarity')


def methods(include_models):
    chosen = {'random': score_random, 'word_overlap': score_word_overlap,
              'jaccard': score_jaccard, 'tfidf_char': score_tfidf}
    if include_models:
        from similarity import DEFAULT_MODEL, finetuned_model_name
        chosen['embeddings'] = _embedding_scorer(DEFAULT_MODEL)
        yogurt = finetuned_model_name()
        if yogurt:
            chosen['finetuned_on_yogurts'] = _embedding_scorer(yogurt)
        catalogue = off_model_name()
        if catalogue:
            chosen['finetuned_on_28_categories'] = _embedding_scorer(catalogue)
        chosen['hybrid_tfidf_embeddings'] = _hybrid_scorer(DEFAULT_MODEL)
        if catalogue:
            chosen['hybrid_tfidf_finetuned'] = _hybrid_scorer(catalogue)
    return chosen


def run(table, split, chosen, queries_n, seed=SEED):
    is_test = dict(zip(split['barcode'].astype(str), split['split'] == 'test'))
    pool = table.reset_index(drop=True)
    test_rows = np.array([i for i, b in enumerate(pool['barcode']) if is_test.get(b)])
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(test_rows, min(queries_n, len(test_rows)), replace=False))
    queries = pool.iloc[picked]

    # Vectorised version of related(), since it runs for every query against
    # every product in the catalogue.
    kinds = pool['kind'].to_numpy()
    carriers = {}
    for i, product_tags in enumerate(pool['tags']):
        for tag in product_tags:
            carriers.setdefault(tag, []).append(i)
    correct = np.zeros((len(picked), len(pool)), dtype=bool)
    for row, q in enumerate(picked):
        accepted = set(pool['tags'].iloc[q]) | {kinds[q]}
        correct[row] = np.isin(kinds, list(accepted))
        correct[row, carriers.get(kinds[q], [])] = True
    excluded = queries['name_key'].to_numpy()[:, None] == pool['name_key'].to_numpy()[None, :]
    correct &= ~excluded
    answerable = correct.any(axis=1)
    chance = float((correct.sum(1) / (~excluded).sum(1))[answerable].mean())

    rows, per_query = [], []
    texts = pool['text'].tolist()
    for name, scorer in chosen.items():
        scores = scorer(queries['text'].tolist(), texts, np.random.default_rng(seed))
        scores = np.where(excluded, -np.inf, np.asarray(scores, dtype=np.float32))
        top = np.argsort(-scores, axis=1, kind='stable')[:, :K]
        hits = np.take_along_axis(correct, top, axis=1)[answerable]
        precision = hits.mean(1)
        boot = np.random.default_rng(seed)
        draws = [precision[boot.integers(0, len(precision), len(precision))].mean()
                 for _ in range(1000)]
        rows.append({'method': name, 'queries': int(answerable.sum()), 'chance': chance,
                     'precision_at_3': float(precision.mean()),
                     'ci_low': float(np.percentile(draws, 2.5)),
                     'ci_high': float(np.percentile(draws, 97.5)),
                     'hit_at_3': float(hits.any(1).mean())})
        same_category = (pool['top_category'].to_numpy()[top]
                         == queries['top_category'].to_numpy()[:, None])[answerable]
        rows[-1]['suggestions_in_same_category'] = float(same_category.mean())
        for (_, q), p, s in zip(queries[answerable].iterrows(), precision, top[answerable]):
            per_query.append({'method': name, 'barcode': q['barcode'],
                              'product_name': q['product_name'], 'top_category': q['top_category'],
                              'kind': q['kind'], 'precision_at_3': p,
                              'suggestions': ' | '.join(pool['product_name'].iloc[s].tolist())})
    return pd.DataFrame(rows), pd.DataFrame(per_query)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--methods', default='baselines', choices=['baselines', 'all'])
    parser.add_argument('--queries', type=int, default=1000)
    args = parser.parse_args()

    table = load()
    split = build_split(table)
    print(f"{len(table):,} products with ingredients and a readable kind, "
          f"{table['kind'].nunique():,} kinds in {table['top_category'].nunique()} categories")

    summary, per_query = run(table, split, methods(args.methods == 'all'), args.queries)
    first = summary.iloc[0]
    lines = [f"{first['queries']} test queries; right if same kind or one is a narrower version "
             f"of the other. A blind pick is right {first['chance']:.1%} of the time.", '']
    for _, r in summary.iterrows():
        lines.append(f"    {r['method']:28s} precision@3 {r['precision_at_3']:6.1%}  "
                     f"({r['ci_low']:.1%} - {r['ci_high']:.1%})  hit@3 {r['hit_at_3']:6.1%}  "
                     f"same category {r['suggestions_in_same_category']:6.1%}")
    text = '\n'.join(lines)
    print(text)

    suffix = '' if args.methods == 'all' else '_baselines'
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    Path(f'{RESULTS}{suffix}.txt').write_text(text + '\n', encoding='utf-8')
    summary.to_csv(f'{RESULTS}{suffix}.csv', index=False)
    per_query.to_csv(f'{RESULTS}{suffix}_per_query.csv', index=False, encoding='utf-8-sig')
    by_category = per_query.groupby(['top_category', 'method'])['precision_at_3'].mean().unstack()
    print('\nprecision@3 by category:')
    print((by_category * 100).round(1).to_string())


if __name__ == '__main__':
    main()
