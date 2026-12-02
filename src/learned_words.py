"""Learn which words change the product, from Open Food Facts categories.

Why: in src/word_conflict.py, weighing the words only one name has by how rare
they are did not help. Real matches also differ by rare words ("sal yodada
fina" against "sal yodada"), so rarity cannot tell a word that changes the
product ("orujo") from one that only describes it ("extrafino"). That has to
be learned from examples.

Where the examples come from: Open Food Facts gives each product a chain of
categories, from general to specific (en:pastas ... en:penne). We build pairs
of products from the same aisle whose names look alike:

  same     the two share their most specific category.
  hard     their most specific categories differ and neither is inside the
           other (penne against pasta is skipped: that is "more detail", not
           "a different product").

What is learned: a logistic regression on
  - TF-IDF similarity of the two names (pieces of words, 3 to 5 letters),
  - one feature per word that appears in only one of the two names,
  - one feature per word the two names share.
So each word gets its own weight: how much finding it on one side only makes
two products different. Brand words are dropped with the rule from
src/word_conflict.py, so brands cannot carry the signal.

How it is measured:
  - inside Open Food Facts, on pairs whose first product never appears in
    training (split by product, so no product leaks across);
  - on the 347 OpenCesta pairs, which the model never sees. That is the
    number that matters. The settings (C of the regression) are chosen on
    Open Food Facts only, never on OpenCesta.
Decided before running: the headline is the learned model on its own against
TF-IDF on OpenCesta, with a 95% interval. Nothing here changes the app.

Run from the project root:
    python src/learned_words.py
Writes results/learned_words.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from external_benchmark import auc, bootstrap_interval  # noqa: E402
from word_conflict import catalogue, words  # noqa: E402

PAIRS = PROJECT_ROOT / 'results' / 'external_benchmark.csv'
RESULTS = PROJECT_ROOT / 'results' / 'learned_words.txt'
SEED = 42
NEIGHBOURS = 8          # look-alike names kept per product
MIN_SIMILARITY = 0.35   # below this, two names are not "look-alike"
MIN_WORD_PAIRS = 5      # a word needs this many training pairs to get a weight
GENERIC = {'en:groceries', 'en:foods', 'en:plant-based-foods-and-beverages'}


def off_products():
    p = pd.read_parquet(PROJECT_ROOT / 'data' / 'products.parquet',
                        columns=['product_name', 'categories', 'aisle'])
    p = p[p['product_name'].notna() & p['categories'].notna() & p['aisle'].notna()].copy()
    p['tags'] = p['categories'].str.split(',').map(lambda t: [x.strip() for x in t if x.strip()])
    p['last'] = p['tags'].str[-1]
    p = p[~p['last'].isin(GENERIC)]
    return p.drop_duplicates('product_name').reset_index(drop=True)


def build_pairs(products, vectoriser):
    """Look-alike pairs inside each aisle, labelled same / hard / skipped."""
    names = vectoriser.transform(products['product_name'])
    rows = []
    for _, idx in products.groupby('aisle').indices.items():
        x = names[idx]
        sims = (x @ x.T).tocsr()
        for local, i in enumerate(idx):
            row = sims.getrow(local)
            order = np.argsort(-row.data)
            taken = 0
            for k in order:
                j_local, s = row.indices[k], row.data[k]
                if j_local == local or s < MIN_SIMILARITY:
                    continue
                j = idx[j_local]
                if j < i:  # each pair once
                    continue
                a, b = products.at[i, 'last'], products.at[j, 'last']
                if a == b:
                    label = 1
                elif a in products.at[j, 'tags'] or b in products.at[i, 'tags']:
                    continue  # one is only more detailed than the other
                else:
                    label = 0
                rows.append((i, j, label))
                taken += 1
                if taken >= NEIGHBOURS:
                    break
    return pd.DataFrame(rows, columns=['i', 'j', 'same'])


class PairFeatures:
    """TF-IDF similarity, plus one column per word only one side has and per shared word."""

    def __init__(self, vectoriser, brand_words):
        self.vectoriser, self.brand_words = vectoriser, brand_words

    def _split(self, left, right):
        only, shared = [], []
        for a, b in zip(left, right):
            wa, wb = words(a) - self.brand_words, words(b) - self.brand_words
            only.append(wa ^ wb)
            shared.append(wa & wb)
        return only, shared

    def fit(self, left, right):
        only, shared = self._split(left, right)
        count_only = pd.Series([w for s in only for w in s]).value_counts()
        count_shared = pd.Series([w for s in shared for w in s]).value_counts()
        self.only_vocab = {w: n for n, w in enumerate(count_only[count_only >= MIN_WORD_PAIRS].index)}
        self.shared_vocab = {w: n for n, w in enumerate(count_shared[count_shared >= MIN_WORD_PAIRS].index)}
        return self

    def _bag(self, sets, vocab):
        rows, cols = [], []
        for r, s in enumerate(sets):
            for w in s:
                if w in vocab:
                    rows.append(r)
                    cols.append(vocab[w])
        return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), len(vocab)))

    def transform(self, left, right):
        a = normalize(self.vectoriser.transform(left))
        b = normalize(self.vectoriser.transform(right))
        sim = np.asarray(a.multiply(b).sum(axis=1))
        only, shared = self._split(left, right)
        return hstack([csr_matrix(sim * 5), self._bag(only, self.only_vocab),
                       self._bag(shared, self.shared_vocab)]).tocsr(), sim.ravel()


def main():
    rng = np.random.default_rng(SEED)
    products = off_products()
    _, brand_words, _ = catalogue()
    vectoriser = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    vectoriser.fit(products['product_name'].str.lower())
    products['product_name'] = products['product_name'].str.lower()

    pairs = build_pairs(products, vectoriser)
    left = products.loc[pairs['i'], 'product_name'].to_numpy()
    right = products.loc[pairs['j'], 'product_name'].to_numpy()
    y = pairs['same'].to_numpy()
    print(f'{len(products):,} products, {len(pairs):,} pairs ({y.mean():.0%} same).')

    # Split by product: a product in the held-out side never appears in training.
    held = rng.random(len(products)) < 0.2
    test = held[pairs['i']] | held[pairs['j']]
    train = ~held[pairs['i']] & ~held[pairs['j']]

    feats = PairFeatures(vectoriser, brand_words).fit(left[train], right[train])
    x_train, _ = feats.transform(left[train], right[train])
    x_test, sim_test = feats.transform(left[test], right[test])

    # Choose C on Open Food Facts only.
    best_c, best_auc = None, -1
    for c in (0.1, 0.3, 1.0, 3.0):
        m = LogisticRegression(C=c, max_iter=3000, class_weight='balanced').fit(x_train, y[train])
        a = roc_auc_score(y[test], m.predict_proba(x_test)[:, 1])
        print(f'  C={c}: held-out OFF AUC {a:.3f}')
        if a > best_auc:
            best_c, best_auc = c, a
    off_tfidf = roc_auc_score(y[test], sim_test)

    # Final model on every OFF pair, then OpenCesta, which it never saw.
    feats = PairFeatures(vectoriser, brand_words).fit(left, right)
    x_all, _ = feats.transform(left, right)
    model = LogisticRegression(C=best_c, max_iter=3000, class_weight='balanced').fit(x_all, y)

    ext = pd.read_csv(PAIRS, encoding='utf-8-sig')
    match = ext['verdict'].isin(['equivalent', 'substitute']).to_numpy()
    strict = ext['verdict'].isin(['equivalent', 'different']).to_numpy()
    equivalent = ext['verdict'].eq('equivalent').to_numpy()
    x_ext, sim_ext = feats.transform(ext['mercadona'].str.lower(), ext['dia'].str.lower())
    learned = model.predict_proba(x_ext)[:, 1]
    covered = np.asarray((x_ext[:, 1:] != 0).sum(axis=1)).ravel()

    rows = []
    for name, s in [('TF-IDF (best so far, from the benchmark)', ext['score_tfidf_char'].to_numpy()),
                    ('TF-IDF, this script\'s own', sim_ext),
                    ('Average of TF-IDF and our model (the app)',
                     (ext['score_tfidf_char'] + ext['score_finetuned_on_28_categories']).to_numpy() / 2),
                    ('Learned word weights (headline)', learned)]:
        low, high = bootstrap_interval(s, match)
        rows.append({'Method': name, 'AUC': auc(s, match), '95% interval': f'{low:.2f} to {high:.2f}',
                     'Equivalent vs different': auc(s[strict], equivalent[strict])})
    table = pd.DataFrame(rows)

    n_only = len(feats.only_vocab)
    weights_only = pd.Series(model.coef_[0][1:1 + n_only], index=list(feats.only_vocab))
    probe = ['orujo', 'integral', 'griego', 'desnatado', 'light', 'extrafino', 'fina', 'sabor', 'natural']
    lines = [
        'Learned word weights: trained on Open Food Facts pairs, tested on OpenCesta',
        f'Open Food Facts: {len(products):,} products, {len(pairs):,} look-alike pairs '
        f'({y.mean():.0%} same category), {n_only:,} words with their own weight.',
        f'Held-out Open Food Facts pairs (split by product): learned {best_auc:.3f}, '
        f'TF-IDF {off_tfidf:.3f}  (C={best_c}, chosen here)',
        '',
        'OpenCesta, 347 pairs never seen in training:',
        table.to_string(index=False, float_format=lambda v: f'{v:.3f}'),
        f'Pairs with at least one learned word: {np.mean(covered > 0):.0%}',
        '',
        'Words that most make two products different when only one has them:',
        '  ' + ', '.join(weights_only.sort_values().head(15).index),
        'Words that matter least (or point to "same"):',
        '  ' + ', '.join(weights_only.sort_values().tail(10).index),
        'Weight of some words (negative = makes them different):',
        '  ' + ', '.join(f'{w} {weights_only[w]:+.2f}' if w in weights_only else f'{w} (no weight)'
                         for w in probe),
    ]
    report = '\n'.join(lines)
    RESULTS.write_text(report + '\n')
    print('\n' + report)


if __name__ == '__main__':
    main()
