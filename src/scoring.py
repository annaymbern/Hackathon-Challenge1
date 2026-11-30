"""Every method as a matrix of scores: one row per query, one column per candidate.

Shared by off_benchmark.py (the main benchmark) and the side studies in
extras/, so every benchmark scores the methods with exactly the same code.
Built on sparse matrices, so 1,000 queries against 17,000 products takes
seconds.
"""
import numpy as np

from textprep import clean, tokens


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
