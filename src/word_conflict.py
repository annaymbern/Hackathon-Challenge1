"""A re-ranker that looks for the word that changes the product.

Why: on the OpenCesta pairs our finetuned model scores an AUC of 0.59 and
TF-IDF 0.77. The model knows what kind of product something is, but it blurs
the one word that makes two products different: "aceite de oliva" against
"aceite de orujo de oliva", integral rice against white.

The idea, in three steps:

  1. For each pair, keep the words that only one of the two names has.
  2. Weigh each of those words by how rare it is in the whole catalogue
     (inverse document frequency). "Hacendado" or "Dia" appear in thousands of
     names and weigh almost nothing; "orujo" or "integral" are rare, and when
     only one product has them they probably change the product.
  3. Learn, with a small logistic regression, how much that signal should
     count next to the two scores we already have (our model and TF-IDF).

No word list is written by hand. The weights come from 37,000 product names
in our own data, and brand words are dropped by a rule (a word that appears
mostly in the brand field is a brand), so nothing is chosen by looking at the
test pairs.

How it is measured: the 347 OpenCesta pairs (results/external_benchmark.csv,
which already holds each pair's TF-IDF and model score). The learned models
are scored with 5-fold cross-validation, repeated 20 times with different
splits: each pair is always scored by a model that did not see it. The AUC is
"a real match (equivalent or substitute) scores higher than a different
pair", with a 95% interval from resampling the pairs, as in
src/external_benchmark.py.

Limits, said up front: 347 pairs, of which 63 are "different", so the
intervals are wide. The verdicts were made by language models, with two human
corrections. Nothing here changes the app.

Run from the project root:
    python src/word_conflict.py
Writes results/word_conflict.txt.
"""
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from external_benchmark import auc, bootstrap_interval  # noqa: E402

PAIRS = PROJECT_ROOT / 'results' / 'external_benchmark.csv'
RESULTS = PROJECT_ROOT / 'results' / 'word_conflict.txt'
SEED = 42
REPEATS = 20
FOLDS = 5

# Grammar and pack words: they never say what the product is.
STOPWORDS = set('''
de del la las el los y e con sin para por al en a o u un una unos unas su sus
the and of with
g gr kg mg ml cl l lt litro litros pack packs unidad unidades ud uds x bote lata
botella brik tarro bolsa caja paquete envase formato pieza piezas aprox
'''.split())


def normalise(text):
    text = unicodedata.normalize('NFKD', str(text).lower())
    return ''.join(c for c in text if not unicodedata.combining(c))


def words(text):
    return {w for w in re.findall(r'[a-zñ]+', normalise(text)) if len(w) >= 3 and w not in STOPWORDS}


def catalogue():
    """Document frequency of every word, and the set of brand words."""
    shops = pd.read_parquet(PROJECT_ROOT / 'data' / 'supermarkets.parquet', columns=['name', 'brand'])
    products = pd.read_parquet(PROJECT_ROOT / 'data' / 'products.parquet', columns=['product_name', 'brands'])
    names = pd.concat([shops['name'], products['product_name']]).dropna().astype(str)
    brands = pd.concat([shops['brand'], products['brands']]).dropna().astype(str)

    in_names = Counter(w for n in names for w in words(n))
    in_brands = Counter(w for b in brands for w in words(b))
    idf = {w: np.log(len(names) / (1 + c)) for w, c in in_names.items()}
    # A word is a brand word when at least half the names that use it carry it
    # in their brand field too: "hacendado", "temptation", "maniac". Brands
    # also appear inside the names, so the test is a ratio, not "more often in
    # brands than in names" (our first version, which let every Dia sub-brand
    # through). "oliva" or "leche" sit in a few brands but in far more names,
    # so they stay.
    brand_words = {w for w, c in in_brands.items() if c >= 3 and c >= 0.5 * in_names.get(w, 0)}
    brand_words |= {'hacendado', 'mercadona', 'dia', 'deliplus', 'bosque', 'verde'}
    return idf, brand_words, len(names)


def conflict_features(left, right, idf, brand_words, n_names):
    """How much rare meaning sits in the words only one name has."""
    rare = np.log(n_names)  # weight of a word never seen in the catalogue
    rows = []
    for a, b in zip(left, right):
        wa, wb = words(a) - brand_words, words(b) - brand_words
        only = wa ^ wb
        weights_only = [idf.get(w, rare) for w in only]
        weights_all = [idf.get(w, rare) for w in wa | wb]
        rows.append({
            'conflict_max': max(weights_only, default=0.0),
            'conflict_share': sum(weights_only) / sum(weights_all) if weights_all else 0.0,
            'only_words': ' '.join(sorted(only, key=lambda w: -idf.get(w, rare))[:4]),
        })
    return pd.DataFrame(rows)


def cross_validated(features, labels):
    """Out-of-fold scores, averaged over the repeats, and the AUC of each repeat."""
    total, per_repeat = np.zeros(len(labels)), []
    for r in range(REPEATS):
        scores = np.zeros(len(labels))
        for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r).split(features, labels):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(features[train], labels[train])
            scores[test] = model.predict_proba(features[test])[:, 1]
        per_repeat.append(auc(scores, labels))
        total += scores
    return total / REPEATS, per_repeat


def main():
    pairs = pd.read_csv(PAIRS, encoding='utf-8-sig')
    match = pairs['verdict'].isin(['equivalent', 'substitute']).to_numpy()
    strict = pairs['verdict'].isin(['equivalent', 'different']).to_numpy()
    equivalent = pairs['verdict'].eq('equivalent').to_numpy()

    idf, brand_words, n_names = catalogue()
    conf = conflict_features(pairs['mercadona'], pairs['dia'], idf, brand_words, n_names)
    tfidf = pairs['score_tfidf_char'].to_numpy()
    model = pairs['score_finetuned_on_28_categories'].to_numpy()

    rows = []

    def add(name, scores, spread=None):
        low, high = bootstrap_interval(scores, match)
        rows.append({'Method': name, 'AUC': auc(scores, match), '95% interval': f'{low:.2f} to {high:.2f}',
                     'Equivalent vs different': auc(scores[strict], equivalent[strict]),
                     'Spread over repeats': spread or ''})

    add('TF-IDF (best so far)', tfidf)
    add('Our model', model)
    add('Average of the two (the app today)', (tfidf + model) / 2)
    add('Rare word only one has (no learning)', -conf['conflict_max'].to_numpy())

    two = np.column_stack([tfidf, model])
    four = np.column_stack([tfidf, model, conf['conflict_max'], conf['conflict_share']])
    for name, x in [('Learned: TF-IDF + model', two),
                    ('Learned: TF-IDF + model + rare word', four)]:
        scores, per_repeat = cross_validated(x, match)
        add(name, scores, f'{min(per_repeat):.2f} to {max(per_repeat):.2f}')
        if 'rare word' in name:
            reranked = scores

    table = pd.DataFrame(rows)
    fitted = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(four, match)
    weights = dict(zip(['TF-IDF', 'our model', 'rarest word only one has', 'share of rare meaning only one has'],
                       fitted[-1].coef_[0]))

    # Where the "different" pairs land: share of them in the bottom fifth.
    def caught(scores):
        cut = np.quantile(scores, 0.2)
        return float(np.mean(scores[~match] <= cut))

    examples = pairs.assign(**conf, before=(tfidf + model) / 2, after=reranked)
    examples['rank_before'] = examples['before'].rank(pct=True)
    examples['rank_after'] = examples['after'].rank(pct=True)
    moved = (examples[~match].assign(drop=lambda d: d.rank_before - d.rank_after)
             .sort_values('drop', ascending=False).head(5))

    lines = [
        'Word-conflict re-ranker on the OpenCesta pairs (347; 63 "different")',
        f'Learned rows: {FOLDS}-fold cross-validation, repeated {REPEATS} times; '
        'each pair is scored by a model that did not see it.',
        '',
        table.to_string(index=False, float_format=lambda v: f'{v:.3f}'),
        '',
        'Share of the "different" pairs that land in the bottom 20% of scores:',
        f'  the app today {caught((tfidf + model) / 2):.0%}, TF-IDF {caught(tfidf):.0%}, '
        f're-ranker {caught(reranked):.0%}',
        '',
        'Weights the re-ranker learns (on standardised features, all 347 pairs):',
        *[f'  {k:<36} {v:+.2f}' for k, v in weights.items()],
        '',
        '"Different" pairs the re-ranker pushes down the most (percentile before -> after):',
        *[f'  {r.mercadona[:45]:<45} | {r.dia[:45]:<45} | {r.rank_before:.0%} -> {r.rank_after:.0%}'
          f'  words: {r.only_words}' for r in moved.itertuples()],
    ]
    report = '\n'.join(lines)
    RESULTS.write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
