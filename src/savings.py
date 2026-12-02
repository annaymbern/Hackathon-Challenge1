"""How much the app saves: the Cheaper tab, run on every product with a price.

For each product with a price per kilo (or per litre), this does exactly what
the Cheaper tab in app/app.py does with its default filters: same aisle, not
the same product in another size, the 40 closest matches by the app's score
(half finetuned model, half TF-IDF), and among those the closest one that
costs less per kilo, compared only in the same unit.

It reports two views:

  top 40   what the Cheaper tab can show (POOL in app.py)
  top 6    only the matches on screen by default in Closest match, the
           stricter view: the cheaper option is one of the most similar
  80%+     top 6 and a match figure of at least 80%, the strictest view.
           Chosen after looking at examples, so it is a sensitivity check,
           not a tuned result.

A hand check of 15 random top-6 cases found about half were a product
someone would really buy instead (Coca-Cola Light for Zero, one bread
stick for a pack of three); the rest were the same kind but not the same
thing (goat's milk for cow's, pumpkin seeds for sunflower). The same
one-word problem as in external_benchmark.py.

The saving is per kilo or per litre, the shelf price of the day before. It
says nothing about taste or quality, only that the cheaper product is among
the closest by name and ingredients.

    python src/savings.py

Writes results/savings.txt and results/savings.csv (one row per product).
"""
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from build_index import INDEX, app_catalogue, fingerprint  # noqa: E402
from textprep import clean                                  # noqa: E402

POOL = 40      # as in app/app.py
SHOWN = 6      # products on screen by default in app/app.py
WEIGHT = 0.5   # as in app/app.py
RESULTS = PROJECT_ROOT / 'results'


def fold(text):
    text = unicodedata.normalize('NFKD', str(text or '').casefold())
    return ''.join(c for c in text if not unicodedata.combining(c))


def main():
    products = app_catalogue()
    saved = np.load(INDEX)
    if str(saved['fingerprint']) != fingerprint(products['text']):
        sys.exit('The catalogue changed since the index was built. Run: python src/build_index.py')
    vectors = saved['vectors'].astype(np.float32)

    from sklearn.feature_extraction.text import TfidfVectorizer
    pieces = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True,
                             preprocessor=clean, min_df=2).fit_transform(list(products['text']))

    value = products['price_per_kilo'].to_numpy(dtype=float)
    unit = products['price_unit'].astype(str).to_numpy()
    usable = products['price_eur'].notna().to_numpy() & np.isin(unit, ['kg', 'L']) \
        & np.isfinite(value) & (value > 0)
    aisle = products['aisle'].astype(str).to_numpy()
    names = products['product_name'].map(fold).to_numpy()

    rows = []
    queries = np.flatnonzero(usable)
    for start in range(0, len(queries), 256):
        batch = queries[start:start + 256]
        scores = WEIGHT * (vectors[batch] @ vectors.T) \
            + (1 - WEIGHT) * (pieces[batch] @ pieces.T).toarray()
        for q, row_scores in zip(batch, scores):
            mask = (aisle == aisle[q]) & (names != names[q])
            mask[q] = False
            ranked = [i for i in np.argsort(-np.where(mask, row_scores, -np.inf))[:POOL] if mask[i]]
            cheaper = [(rank, i) for rank, i in enumerate(ranked)
                       if usable[i] and unit[i] == unit[q] and value[q] - value[i] > 0.005]
            record = {'product_name': products.at[q, 'product_name'], 'aisle': aisle[q],
                      'unit': unit[q], 'price_per_unit': value[q], 'found': bool(cheaper)}
            if cheaper:
                rank, i = cheaper[0]
                record.update(alternative=products.at[i, 'product_name'],
                              alternative_price_per_unit=value[i],
                              saving_per_unit=value[q] - value[i],
                              saving_share=(value[q] - value[i]) / value[q],
                              match=float(row_scores[i]), rank=rank + 1)
            rows.append(record)

    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / 'savings.csv', index=False)

    def view(label, found):
        cut = found['saving_share']
        return (f'{label:<8}{len(found):>6,} of {len(table):,} products ({len(found) / len(table):.0%}) '
                f'have a cheaper close match.  Saving per kilo or litre: median {cut.median():.0%}, '
                f'mean {cut.mean():.0%}, middle half {cut.quantile(.25):.0%}-{cut.quantile(.75):.0%}.  '
                f'Median match {found["match"].median():.0%}.')

    top40 = table[table['found']]
    top6 = top40[top40['rank'] <= SHOWN]
    strict = top6[top6['match'] >= 0.8]
    lines = [
        'Savings: the Cheaper tab on every product with a price per kilo or litre',
        f'{len(table):,} products; same aisle, not the same product in another size, '
        f'closest cheaper match in the same unit',
        '',
        view('top 40', top40),
        view('top 6', top6),
        view('80%+', strict),
        '',
        'By aisle, top 6 (aisles with at least 30 priced products):',
    ]
    by_aisle = table.assign(hit=table['found'] & (table['rank'] <= SHOWN)).groupby('aisle')
    summary = pd.DataFrame({
        'products': by_aisle.size(),
        'with a cheaper match': by_aisle['hit'].mean(),
        'median saving': table.loc[table['found'] & (table['rank'] <= SHOWN)]
                         .groupby('aisle')['saving_share'].median(),
    })
    summary = summary[summary['products'] >= 30].sort_values('median saving', ascending=False)
    lines.append(summary.to_string(formatters={'with a cheaper match': '{:.0%}'.format,
                                               'median saving': '{:.0%}'.format}))
    lines += ['', 'Prices are shelf prices of the day before, mostly Mercadona. A close match is '
              'close in name and ingredients, not a promise of the same taste or quality.']
    text = '\n'.join(lines)
    (RESULTS / 'savings.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
