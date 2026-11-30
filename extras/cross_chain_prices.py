"""Same product, two shops: which one is cheaper?

OpenCesta's matcher pairs Mercadona products with Dia products every day and
publishes the pairs (equivalences.jsonl, ODbL 1.0). Two kinds matter here:

  brand-size-name   the same branded product in the same size at both shops:
                    Hellmann's mayonnaise 450 ml against Hellmann's mayonnaise
                    450 ml. The only difference is the shop, so the price
                    difference is purely the shop's.
  own-brand-*       Hacendado against Dia's own brand, for the same kind of
                    product. Not the same product, so this compares the two
                    own-brand ranges rather than prices of one thing.

Prices are joined from our catalogue (same day's snapshot) and compared per
kilo or litre, using only prices that passed the cross-check in
supermarkets.py.

    python src/cross_chain_prices.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / 'src'))

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAIRS = PROJECT_ROOT / 'data' / 'equivalences.jsonl'
SOURCE = 'https://github.com/ruvelro/opencesta/releases/latest/download/equivalences.jsonl'
OUTPUT = PROJECT_ROOT / 'results' / 'cross_chain_prices.csv'
USER_AGENT = ('PAIBS-Team3-university-project '
              '(+https://github.com/annaymbern/Hackathon-Challenge1)')


def fetch_pairs(path=PAIRS):
    path = Path(path)
    if not path.exists():
        request = urllib.request.Request(SOURCE, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return pd.DataFrame([{
        'kind': 'same product' if r['method'] == 'brand-size-name' else 'own brands',
        'method': r['method'], 'brand': r.get('brand'),
        'mercadona_sku': str(r['a']['sku']), 'dia_sku': str(r['b']['sku']),
    } for r in rows])


def main():
    from supermarkets import load_supermarkets

    pairs = fetch_pairs()
    catalogue = load_supermarkets(people_food_only=False)
    price = catalogue.set_index(['chain', 'sku'])[['name', 'price_per_unit_safe', 'unit']]

    def side(chain, skus):
        keys = list(zip([chain] * len(skus), skus))
        found = price.reindex(keys)
        return found.reset_index(drop=True).add_prefix(f'{chain}_')

    table = pd.concat([pairs.reset_index(drop=True),
                       side('mercadona', pairs['mercadona_sku']),
                       side('dia', pairs['dia_sku'])], axis=1)
    comparable = table.dropna(subset=['mercadona_price_per_unit_safe', 'dia_price_per_unit_safe'])
    comparable = comparable[comparable['mercadona_unit'] == comparable['dia_unit']].copy()
    comparable['dia_vs_mercadona_pct'] = (comparable['dia_price_per_unit_safe']
                                          / comparable['mercadona_price_per_unit_safe'] - 1) * 100
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    comparable.to_csv(OUTPUT, index=False, encoding='utf-8-sig')

    lines = [f'{len(pairs)} Mercadona-Dia pairs from OpenCesta, '
             f'{len(comparable)} with a checked price per kilo or litre on both sides.\n']
    for kind, group in comparable.groupby('kind'):
        diff = group['dia_vs_mercadona_pct']
        lines.append(f'{kind} ({len(group)} pairs):')
        lines.append(f'    cheaper at Mercadona {int((diff > 1).sum())}, at Dia {int((diff < -1).sum())}, '
                     f'within 1% {int((diff.abs() <= 1).sum())}')
        lines.append(f'    Dia vs Mercadona: median {diff.median():+.1f}%, '
                     f'middle half {np.percentile(diff, 25):+.1f}% to {np.percentile(diff, 75):+.1f}%')
    text = '\n'.join(lines)
    print(text)
    OUTPUT.with_suffix('.txt').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
