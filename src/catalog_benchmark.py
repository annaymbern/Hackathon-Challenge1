"""Benchmark the matching on the whole supermarket, not only yogurts.

The yogurt benchmark (benchmark.py) asks whether a suggestion is the same kind
of yogurt, using Open Food Facts tags. That stays as it is, so the numbers in
our log can still be reproduced. This file asks the same question across the
full shelf of 15,000 food products, and for the answer it uses something no
method here reads: where the supermarket itself put the product.

Mercadona files every product in one of 148 subcategories ("Yogures griegos",
"Aceite de oliva", "Jamón serrano"), Dia in one of 237. Those were decided by
the shops, product by product, for their own websites. Two products in the
same subcategory are, by the shop's own account, the same kind of thing.

Three tests, from easiest to the one the app actually depends on:

  mercadona   pick a Mercadona product, search Mercadona. Right if the
              suggestion is in the same subcategory.
  dia         the same, inside Dia. The finetuned model never sees Dia's
              categories, so this tests whether it learned something general
              or just Mercadona's filing system.
  across      pick a Mercadona product, search Dia. The two shops file things
              differently, so this is judged one level up, by aisle, using a
              table we wrote by hand (ACROSS_AISLES below). It is the coarsest
              test and the closest to what the app does.

Two rules that keep the numbers honest:

  The same product in another size is not a suggestion. Mercadona sells
  "Corazones de alcachofa Hacendado" in two jars; finding one from the other
  is trivial and would flatter every method. Candidates with the same name as
  the query are left out.

  The Mercadona products the finetuned model trains on are never queries.
  The split is by name, so two sizes of one product land on the same side.

    python src/catalog_benchmark.py                   # methods that need no model
    python src/catalog_benchmark.py --methods all     # adds the embedding models
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from textprep import clean, product_text, tokens

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_PATH = PROJECT_ROOT / 'data' / 'catalog_split.csv'
RESULTS = PROJECT_ROOT / 'results' / 'catalog_benchmark'
SEED = 20261130
QUERIES_PER_TEST = 1000
K = 3
TEST_FRACTION = 0.30

# Mercadona aisle -> the Dia aisles that hold the same products. Written by
# hand from the two category lists; Dia splits some aisles that Mercadona
# keeps together (cheese and cold meats) and the other way round.
ACROSS_AISLES = {
    'Aceite, especias y salsas': {'aceites-salsas-y-especias'},
    'Agua y refrescos': {'agua-y-refrescos'},
    'Aperitivos': {'aperitivos-y-frutos-secos'},
    'Arroz, legumbres y pasta': {'arroz-pastas-y-legumbres'},
    'Azúcar, caramelos y chocolate': {'chocolates-y-golosinas', 'bolleria-reposteria-y-azucar'},
    'Bebé': {'infantil'},
    'Bodega': {'cervezas-vinos-y-licores'},
    'Cacao, café e infusiones': {'cafe-cacao-e-infusiones'},
    'Carne': {'carnes'},
    'Cereales y galletas': {'galletas-cereales-y-mermeladas'},
    'Charcutería y quesos': {'charcuteria', 'quesos'},
    'Congelados': {'congelados', 'congelados-y-helados'},
    'Conservas, caldos y cremas': {'conservas-caldos-y-cremas'},
    'Fruta y verdura': {'frutas', 'verduras'},
    'Huevos, leche y mantequilla': {'huevos-leche-y-mantequilla'},
    'Marisco y pescado': {'pescados-y-mariscos'},
    'Panadería y pastelería': {'panaderia', 'bolleria-reposteria-y-azucar', 'navidad'},
    'Pizzas y platos preparados': {'platos-preparados-y-pizzas'},
    'Postres y yogures': {'yogures-y-postres'},
    'Zumos': {'zumos'},
}


def load_catalogue():
    """Food products with a shop subcategory, from Mercadona and Dia."""
    from supermarkets import load_supermarkets

    table = load_supermarkets(people_food_only=True)
    table = table[table['chain'].isin(['mercadona', 'dia'])
                  & table['subcategory'].notna()].reset_index(drop=True)
    table['text'] = [product_text(n, i) for n, i in
                     zip(table['name'], table['ingredients'].fillna(''))]
    table['name_key'] = table['name'].map(clean)
    return table


def build_split(table, path=SPLIT_PATH, fraction=TEST_FRACTION, seed=SEED):
    """Which Mercadona products the finetuning may learn from, decided once.

    By name, not by row: both jars of artichoke hearts go to the same side, or
    the model would be tested on a product it was trained on with a different
    label on the lid. Dia is all test, since the model never trains on it.
    """
    path = Path(path)
    if path.exists():
        saved = pd.read_csv(path, dtype={'sku': str})
        known = set(zip(saved['chain'], saved['sku']))
        missing = [(c, s) for c, s in zip(table['chain'], table['sku']) if (c, s) not in known]
        if missing:
            raise SystemExit(
                f'{path.name} was built for a different catalogue: {len(missing)} products '
                'are not in it. The catalogue changed (OpenCesta publishes daily), so '
                f'delete {path.name}, retrain and rerun, and say in the log that the '
                'numbers are not comparable with the earlier ones.')
        return saved
    rng = np.random.default_rng(seed)
    merc = table[table['chain'] == 'mercadona']
    names = np.array(sorted(merc['name_key'].unique()))
    rng.shuffle(names)
    test_names = set(names[:int(len(names) * fraction)].tolist())
    split = pd.DataFrame({
        'chain': table['chain'], 'sku': table['sku'].astype(str),
        'split': ['test' if (c != 'mercadona' or k in test_names) else 'train'
                  for c, k in zip(table['chain'], table['name_key'])],
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False, encoding='utf-8-sig')
    return split


# Every method gives a matrix of scores, queries x candidates. Built with
# sparse matrices so 1,000 queries against 4,000 products takes a second.

def _word_matrix(texts, vocabulary=None):
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer = CountVectorizer(analyzer=lambda t: sorted(set(tokens(t))), binary=True,
                                 vocabulary=vocabulary)
    return vectorizer.fit_transform(texts), vectorizer


def score_random(queries, candidates, rng):
    return rng.random((len(queries), len(candidates)))


def score_word_overlap(queries, candidates, rng=None):
    both, _ = _word_matrix(list(queries) + list(candidates))
    q, c = both[:len(queries)], both[len(queries):]
    return (q @ c.T).toarray().astype(float)


def score_jaccard(queries, candidates, rng=None):
    both, _ = _word_matrix(list(queries) + list(candidates))
    q, c = both[:len(queries)], both[len(queries):]
    shared = (q @ c.T).toarray().astype(float)
    sizes_q = np.asarray(q.sum(axis=1)).ravel()[:, None]
    sizes_c = np.asarray(c.sum(axis=1)).ravel()[None, :]
    union = sizes_q + sizes_c - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def score_tfidf(queries, candidates, rng=None):
    """Pieces of words, weighted by how rare they are.

    Not a neural model, and that is the point: it is the strongest method we
    could think of that needs no download and no training, so a neural model
    has to beat it to justify itself. Pieces of three to five letters let
    "yogur" match "yogures" and "desnatado" match "desnatada", which whole-word
    overlap misses; rare pieces count for more than "hacendado".
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True,
                                 preprocessor=clean, min_df=2)
    both = vectorizer.fit_transform(list(queries) + list(candidates))
    q, c = both[:len(queries)], both[len(queries):]
    return (q @ c.T).toarray()


def _embedding_scorer(model_name):
    def score(queries, candidates, rng=None):
        from similarity import embed
        q = embed(list(queries), model_name)
        c = embed(list(candidates), model_name)
        return q @ c.T
    return score


def available_methods(include_models):
    methods = {'random': score_random, 'word_overlap': score_word_overlap,
               'jaccard': score_jaccard, 'tfidf_char': score_tfidf}
    if include_models:
        from similarity import DEFAULT_MODEL
        methods['embeddings'] = _embedding_scorer(DEFAULT_MODEL)
        finetuned = catalog_model_name()
        if finetuned:
            methods['embeddings_finetuned'] = _embedding_scorer(finetuned)
    return methods


def catalog_model_name():
    """The model finetuned on the catalogue, if there is one to use.

    A local copy first, since someone who just retrained wants to test that.
    Otherwise a copy on the Hugging Face Hub, but only if CATALOG_MODEL_ID
    names one: there is no default, so the benchmark never reports a model
    that has not been trained yet.
    """
    import os
    local = PROJECT_ROOT / 'models' / 'finetuned_catalog'
    if (local / 'config.json').exists():
        return str(local)
    return os.environ.get('CATALOG_MODEL_ID') or None


def _tests(table, split):
    """(name, query rows, candidate rows, judge) for each of the three tests."""
    is_test = dict(zip(zip(split['chain'], split['sku'].astype(str)), split['split'] == 'test'))
    test_rows = table[[is_test.get((c, str(s)), False) for c, s in zip(table['chain'], table['sku'])]]
    merc_q = test_rows[test_rows['chain'] == 'mercadona']
    dia_all = table[table['chain'] == 'dia']
    merc_all = table[table['chain'] == 'mercadona']

    same_sub = lambda q, c: q['subcategory'] == c['subcategory']  # noqa: E731
    across = lambda q, c: c['category'] in ACROSS_AISLES.get(q['category'], set())  # noqa: E731
    merc_across_q = merc_q[merc_q['category'].isin(ACROSS_AISLES)]
    return [
        ('mercadona', merc_q, merc_all, same_sub, 'same subcategory'),
        ('dia', dia_all, dia_all, same_sub, 'same subcategory'),
        ('across', merc_across_q, dia_all, across, 'same aisle'),
    ]


def run(methods, table, split, queries_per_test=QUERIES_PER_TEST, seed=SEED):
    rows, per_query = [], []
    for test, queries, candidates, judge, rule in _tests(table, split):
        rng = np.random.default_rng(seed)
        if len(queries) > queries_per_test:
            queries = queries.iloc[np.sort(rng.choice(len(queries), queries_per_test,
                                                      replace=False))]
        cand = candidates.reset_index(drop=True)
        # A query has an answer only if some other product could be right.
        q_records = queries.to_dict('records')
        c_records = cand.to_dict('records')
        correct = np.array([[judge(q, c) for c in c_records] for q in q_records], dtype=bool)
        same_name = queries['name_key'].to_numpy()[:, None] == cand['name_key'].to_numpy()[None, :]
        correct &= ~same_name
        answerable = correct.any(axis=1)
        # How often a suggestion picked blindly would be right: the floor.
        chance = float((correct.sum(axis=1) / np.maximum(1, (~same_name).sum(axis=1)))[answerable].mean())

        for method, scorer in methods.items():
            scores = scorer(queries['text'].tolist(), cand['text'].tolist(),
                            np.random.default_rng(seed))
            scores = np.where(same_name, -np.inf, scores)
            top = np.argsort(-scores, axis=1, kind='stable')[:, :K]
            hits = np.take_along_axis(correct, top, axis=1)[answerable]
            precision = hits.mean(axis=1)
            rows.append({'test': test, 'rule': rule, 'method': method,
                         'queries': int(answerable.sum()), 'chance': chance,
                         'precision_at_3': float(precision.mean()),
                         'hit_at_3': float(hits.any(axis=1).mean()),
                         'ci_low': None, 'ci_high': None})
            boot = np.random.default_rng(seed)
            draws = [precision[boot.integers(0, len(precision), len(precision))].mean()
                     for _ in range(1000)]
            rows[-1]['ci_low'], rows[-1]['ci_high'] = (float(np.percentile(draws, 2.5)),
                                                       float(np.percentile(draws, 97.5)))
            for record, hit_row in zip([r for r, a in zip(q_records, answerable) if a], hits):
                per_query.append({'test': test, 'method': method, 'chain': record['chain'],
                                  'sku': record['sku'], 'name': record['name'],
                                  'category': record['category'],
                                  'subcategory': record['subcategory'],
                                  'precision_at_3': float(hit_row.mean())})
    return pd.DataFrame(rows), pd.DataFrame(per_query)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--methods', default='baselines', choices=['baselines', 'all'])
    parser.add_argument('--queries', type=int, default=QUERIES_PER_TEST)
    args = parser.parse_args()

    table = load_catalogue()
    split = build_split(table)
    print(f"{len(table):,} food products with a shop subcategory: "
          f"{table['chain'].value_counts().to_dict()}")
    print(f"Mercadona products kept out of training: "
          f"{int(((split['chain'] == 'mercadona') & (split['split'] == 'test')).sum()):,}\n")

    summary, per_query = run(available_methods(args.methods == 'all'), table, split, args.queries)

    lines = []
    for test, group in summary.groupby('test', sort=False):
        first = group.iloc[0]
        lines.append(f"{test}: {first['queries']} queries, right if {first['rule']}. "
                     f"A blind pick is right {first['chance']:.1%} of the time.")
        for _, row in group.iterrows():
            lines.append(f"    {row['method']:22s} precision@3 {row['precision_at_3']:6.1%}  "
                         f"({row['ci_low']:.1%} - {row['ci_high']:.1%})   "
                         f"hit@3 {row['hit_at_3']:6.1%}")
        lines.append('')
    text = '\n'.join(lines)
    print(text)

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    suffix = '' if args.methods == 'all' else '_baselines'
    Path(f'{RESULTS}{suffix}.txt').write_text(text, encoding='utf-8')
    summary.to_csv(f'{RESULTS}{suffix}.csv', index=False)
    per_query.to_csv(f'{RESULTS}{suffix}_per_query.csv', index=False, encoding='utf-8-sig')

    # Where each method is weakest, by Mercadona aisle: the useful part for
    # deciding what to fix next.
    weakest = (per_query[per_query['test'] == 'mercadona']
               .groupby(['method', 'category'])['precision_at_3'].mean().unstack(0))
    if not weakest.empty:
        print('Mercadona test, precision@3 by aisle:')
        print((weakest * 100).round(1).sort_values(weakest.columns[-1]).to_string())


if __name__ == '__main__':
    main()
