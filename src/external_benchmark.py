"""Test the model on someone else's answers.

Every number we had before this was measured against the Open Food Facts
subcategory tags, the same tags the finetuned model learned from. The test
products were held out, so the model never saw their answers, but it was being
examined on the task it was trained for. That is a fair test of whether it
learned the categories. It is a weak test of whether it does what the app
claims: tell you that a product in one supermarket is the same thing as a
product in another.

This file measures that, on labels we did not make.

OpenCesta (github.com/ruvelro/opencesta, ODbL 1.0) matches Mercadona products
to Dia products and publishes its judgement on 347 pairs: "equivalent",
"substitute" or "different", each with a one-line reason. Those pairs were
proposed by OpenCesta's own matcher, so none of them is easy: the "different"
ones are olive oil against olive pomace oil, not yogurt against chorizo. A
method that just checks whether two names share words will struggle on
exactly those.

What the labels are, stated plainly because it matters: OpenCesta made them
with large language models in interactive sessions (Claude models, per the
file), plus two corrections by people. They are not hand-labelled by humans.
They are independent of us, of our model and of the Open Food Facts tags,
which is what this test needs.

The metric is ROC AUC: pick one pair the labels call a match and one they call
different, and AUC is the chance the method scores the match higher. 0.5 is a
coin, 1.0 is perfect. It needs no threshold, which matters because the app
never applies one; it ranks.

    python src/external_benchmark.py                # methods that need no model
    python src/external_benchmark.py --methods all  # adds the embedding models
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from textprep import product_text, product_tokens

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRS_PATH = PROJECT_ROOT / 'data' / 'external_pairs.csv'
OPENCESTA_VERDICTS = ('https://raw.githubusercontent.com/ruvelro/opencesta/main/'
                      'verdicts.jsonl')
BOOTSTRAP_ROUNDS = 2000
SEED = 20261130


def fetch_pairs(path=PAIRS_PATH):
    """Download OpenCesta's judged pairs once and keep a fixed copy.

    Fixed, because their file grows as they judge more pairs, and a benchmark
    whose test set changes underneath it cannot be compared with itself.
    """
    import urllib.request

    path = Path(path)
    if path.exists():
        return pd.read_csv(path)

    request = urllib.request.Request(
        OPENCESTA_VERDICTS,
        headers={'User-Agent': 'PAIBS-Team3-university-project '
                               '(+https://github.com/annaymbern/Hackathon-Challenge1)'})
    with urllib.request.urlopen(request, timeout=60) as response:
        lines = response.read().decode('utf-8').splitlines()

    rows = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get('verdict') not in ('equivalent', 'substitute', 'different'):
            continue
        rows.append({'mercadona': item['a'], 'dia': item['b'],
                     'verdict': item['verdict'], 'reason': item.get('reason', ''),
                     'labelled_by': item.get('model', '')})

    pairs = pd.DataFrame(rows).drop_duplicates(['mercadona', 'dia']).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(path, index=False, encoding='utf-8-sig')
    return pairs


# Pairwise versions of the methods in baselines.py and similarity.py. Each
# takes two lists of texts and returns one score per pair.

def score_word_overlap(left, right):
    return np.array([len(product_tokens(a, '') & product_tokens(b, ''))
                     for a, b in zip(left, right)], dtype=float)


def score_jaccard(left, right):
    scores = []
    for a, b in zip(left, right):
        ta, tb = product_tokens(a, ''), product_tokens(b, '')
        union = len(ta | tb)
        scores.append(len(ta & tb) / union if union else 0.0)
    return np.array(scores, dtype=float)


def score_tfidf(left, right):
    """Character pieces weighted by rarity, the same as in catalog_benchmark.py.

    Fitted on the names of both sides of every pair, so the weights come from
    this vocabulary and not from the labels, which it never sees."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from textprep import clean
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True,
                                 preprocessor=clean, min_df=1)
    both = vectorizer.fit_transform(list(left) + list(right))
    a, b = both[:len(left)], both[len(left):]
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


def _embedding_scorer(model_name):
    def score(left, right):
        from similarity import embed
        texts = [product_text(t, '') for t in left] + [product_text(t, '') for t in right]
        vectors = embed(texts, model_name)
        half = len(left)
        return np.sum(vectors[:half] * vectors[half:], axis=1)
    return score


def auc(scores, labels):
    """Mann-Whitney AUC, with ties counted as half."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    positive, negative = scores[labels], scores[~labels]
    if len(positive) == 0 or len(negative) == 0:
        return float('nan')
    wins = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(positive) * len(negative)))


def bootstrap_interval(scores, labels, rounds=BOOTSTRAP_ROUNDS, seed=SEED):
    """95% interval for the AUC, by resampling the pairs.

    With 347 pairs, and 63 of them "different", a single AUC hides how much it
    would move on a different sample. The interval says it in one line, and
    whether two methods' intervals overlap is the honest answer to "is this
    one actually better".
    """
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    values = []
    for _ in range(rounds):
        sample = rng.integers(0, len(scores), len(scores))
        value = auc(scores[sample], labels[sample])
        if value == value:
            values.append(value)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def available_methods(include_models):
    methods = {'word_overlap': score_word_overlap, 'jaccard': score_jaccard,
               'tfidf_char': score_tfidf}
    if include_models:
        from similarity import DEFAULT_MODEL, finetuned_model_name
        methods['embeddings'] = _embedding_scorer(DEFAULT_MODEL)
        finetuned = finetuned_model_name()
        if finetuned:
            methods['embeddings_finetuned'] = _embedding_scorer(finetuned)
        from catalog_benchmark import catalog_model_name
        catalogue_model = catalog_model_name()
        if catalogue_model:
            methods['embeddings_finetuned_catalog'] = _embedding_scorer(catalogue_model)
        from off_benchmark import off_model_name
        off_model = off_model_name()
        if off_model:
            methods['finetuned_on_28_categories'] = _embedding_scorer(off_model)
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--methods', default='baselines', choices=['baselines', 'all'])
    parser.add_argument('--save', default=str(PROJECT_ROOT / 'results' / 'external_benchmark.csv'))
    args = parser.parse_args()

    pairs = fetch_pairs()
    counts = pairs['verdict'].value_counts().to_dict()
    print(f'{len(pairs)} Mercadona-Dia pairs judged by OpenCesta: {counts}')
    print('Labels made by language models plus two human corrections; '
          'independent of us and of Open Food Facts.\n')

    any_match = pairs['verdict'].isin(['equivalent', 'substitute']).to_numpy()
    equivalent = pairs['verdict'].eq('equivalent').to_numpy()
    strict = pairs['verdict'].isin(['equivalent', 'different']).to_numpy()

    rows, scored = [], pairs.copy()
    for name, scorer in available_methods(args.methods == 'all').items():
        scores = scorer(pairs['mercadona'].tolist(), pairs['dia'].tolist())
        scored[f'score_{name}'] = scores
        loose = auc(scores, any_match)
        low, high = bootstrap_interval(scores, any_match)
        tight = auc(scores[strict], equivalent[strict])
        means = {v: float(np.mean(scores[pairs['verdict'].eq(v).to_numpy()]))
                 for v in ('equivalent', 'substitute', 'different')}
        ordered = means['equivalent'] >= means['substitute'] >= means['different']
        rows.append({'method': name, 'auc_match_vs_different': loose,
                     'ci_low': low, 'ci_high': high,
                     'auc_equivalent_vs_different': tight,
                     'ranks_classes_in_order': ordered})

    table = pd.DataFrame(rows).set_index('method')
    shown = table.copy()
    shown['95% interval'] = [f'{lo:.3f} - {hi:.3f}' for lo, hi in zip(table.ci_low, table.ci_high)]
    shown = shown[['auc_match_vs_different', '95% interval',
                   'auc_equivalent_vs_different', 'ranks_classes_in_order']]
    shown.columns = ['AUC match vs different', '95% interval',
                     'AUC equivalent vs different', 'orders the 3 classes']
    print(shown.round(3).to_string())
    print('\nAUC 0.5 is a coin toss. Where two intervals overlap, the data does not '
          'show one method beating the other.')

    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(save, index=False, encoding='utf-8-sig')
    table.to_json(save.with_suffix('.summary.json'), orient='index', indent=2)
    print(f'\nPer-pair scores: {save}')


if __name__ == '__main__':
    main()
