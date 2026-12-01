"""Estimate the Eco-Score where Open Food Facts does not have one.

Why: the Greener tab can only compare products that carry an Eco-Score. In the
app's catalogue 6,468 products have none: 4,449 are "unknown" in Open Food
Facts and 2,019 come from Mercadona's website, which has no Eco-Score at all.

What it does: learns the grade (a-plus to f) from what we already have for
every product, and is measured on products held out of training, against two
baselines with no learning.

  Features
    vectors   the app's own product vectors (data/app_index.npz), made by our
              finetuned model from name + ingredients. Reused, not recomputed.
    tfidf     TF-IDF on pieces of words (3 to 5 letters) of name + ingredients
              + labels, so "bio", "ecológico" or "MSC" can count.
    aisle     the product's aisle, one-hot.

  Baselines
    majority        always the most common grade.
    aisle majority  the most common grade in the product's aisle. The
                    Eco-Score is built mostly from the product's category, so
                    this is the rival to beat, not the first one.

  Metrics (on the held-out 20%)
    accuracy        exact grade right.
    within one      right or one grade away (b for c). The grades are ordered,
                    and one grade off is a smaller mistake than four.
    macro F1        every grade counts the same, so a model cannot score well
                    by only ever saying "b".

Run from the project root:
    python src/ecoscore_model.py

Writes results/ecoscore.txt and data/ecoscore_estimates.csv (one row per
product without an Eco-Score: the estimate and how sure the model is).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from build_index import INDEX, app_catalogue  # noqa: E402

GRADES = ['a-plus', 'a', 'b', 'c', 'd', 'e', 'f']
SEED = 42
RESULTS = PROJECT_ROOT / 'results' / 'ecoscore.txt'
ESTIMATES = PROJECT_ROOT / 'data' / 'ecoscore_estimates.csv'


def load():
    products = app_catalogue().reset_index(drop=True)
    index = np.load(INDEX, allow_pickle=True)
    by_barcode = dict(zip(index['barcodes'].astype(str), range(len(index['barcodes']))))
    rows = products['barcode'].astype(str).map(by_barcode)
    if rows.isna().any():
        raise SystemExit(f'{int(rows.isna().sum())} products have no vector: rebuild the index first.')
    vectors = index['vectors'][rows.astype(int).to_numpy()].astype(np.float32)
    text = (products['text'].fillna('') + ' ' + products['labels'].fillna('').astype(str)).str.lower()
    return products, vectors, text


def within_one(truth, guess):
    pos = {g: i for i, g in enumerate(GRADES)}
    return float(np.mean([abs(pos[t] - pos[g]) <= 1 for t, g in zip(truth, guess)]))


def scores(truth, guess):
    return (accuracy_score(truth, guess), within_one(truth, guess),
            f1_score(truth, guess, labels=GRADES, average='macro', zero_division=0))


def main():
    products, vectors, text = load()
    grade = products['environmental_score_grade']
    known = grade.isin(GRADES).to_numpy()
    print(f'{known.sum():,} products with an Eco-Score, {(~known).sum():,} without.')

    idx = np.flatnonzero(known)
    train, test = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=grade[idx])
    y_train, y_test = grade[train].to_numpy(), grade[test].to_numpy()

    # Baselines
    rows = []
    overall = pd.Series(y_train).mode()[0]
    rows.append(('Majority grade', *scores(y_test, [overall] * len(test))))
    by_aisle = (pd.DataFrame({'aisle': products.loc[train, 'aisle'].to_numpy(), 'g': y_train})
                .groupby('aisle')['g'].agg(lambda s: s.mode()[0]))
    aisle_guess = products.loc[test, 'aisle'].map(by_aisle).fillna(overall).to_numpy()
    rows.append(('Most common grade in the aisle', *scores(y_test, aisle_guess)))

    # Features, fitted on the training products only
    tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3,
                            max_features=150_000, sublinear_tf=True)
    onehot = OneHotEncoder(handle_unknown='ignore')
    tfidf.fit(text[train])
    onehot.fit(products.loc[train, ['aisle']].fillna('none'))

    def features(rows_, use):
        parts = []
        if 'vectors' in use:
            parts.append(csr_matrix(vectors[rows_]))
        if 'tfidf' in use:
            parts.append(tfidf.transform(text[rows_]))
        if 'aisle' in use:
            parts.append(onehot.transform(products.loc[rows_, ['aisle']].fillna('none')))
        return hstack(parts).tocsr()

    models = {}
    for name, use in [('Our vectors + aisle', ('vectors', 'aisle')),
                      ('TF-IDF + aisle', ('tfidf', 'aisle')),
                      ('Our vectors + TF-IDF + aisle', ('vectors', 'tfidf', 'aisle'))]:
        model = LogisticRegression(max_iter=2000, C=4.0, class_weight='balanced')
        model.fit(features(train, use), y_train)
        proba_test = model.predict_proba(features(test, use))
        guess = model.classes_[proba_test.argmax(1)]
        rows.append((name, *scores(y_test, guess)))
        sure = proba_test.max(1) >= 0.6
        models[name] = (model, use, float(sure.mean()), float((guess[sure] == y_test[sure]).mean()))
        print(f'  done: {name}')

    table = pd.DataFrame(rows, columns=['Method', 'Accuracy', 'Within one grade', 'Macro F1'])
    best = table.iloc[2:].sort_values('Accuracy', ascending=False).iloc[0]['Method']
    lines = [
        'Eco-Score estimate, held-out 20% of the products that have one',
        f'train {len(train):,}  test {len(test):,}  seed {SEED}',
        '',
        table.to_string(index=False, float_format=lambda v: f'{v:.1%}'),
        '',
        f'Accuracy has a 95% interval of about +/- {1.96 * (0.25 / len(test)) ** 0.5:.1%} at this test size.',
        f'Used for the estimates: {best}',
        f'On the test products, {models[best][2]:.0%} get a confidence of 60% or more, '
        f'and those are right {models[best][3]:.0%} of the time.',
    ]

    # Estimates for the products without an Eco-Score, from the best model
    # refitted on every product that has one.
    model, use = models[best][:2]
    model.fit(features(idx, use), grade[idx].to_numpy())
    # "not-applicable" is Open Food Facts saying the score does not apply
    # (water, for instance), so it is not estimated.
    missing = np.flatnonzero(~known & (grade != 'not-applicable').to_numpy())
    proba = model.predict_proba(features(missing, use))
    out = products.loc[missing, ['barcode', 'product_name', 'aisle', 'data_source',
                                 'environmental_score_grade']].copy()
    out['estimated_grade'] = model.classes_[proba.argmax(1)]
    out['confidence'] = proba.max(1).round(3)
    out.to_csv(ESTIMATES, index=False)
    sure = (out['confidence'] >= 0.6).mean()
    lines.append(f'Estimated {len(out):,} products; {sure:.0%} with confidence of 60% or more.')

    report = '\n'.join(lines)
    RESULTS.write_text(report + '\n')
    print('\n' + report)


if __name__ == '__main__':
    main()
