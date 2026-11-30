"""Download every major supermarket category sold in Spain, not only yogurts.

The project started on 300 Spanish yogurts. That proved the idea but it is not
a product: nobody shops for yogurt only, and with 300 products the finetuning
had little to learn from. This builds the full catalogue the app searches and
the model trains on.

It reuses the downloader in build_yogurt_dataset.py, which already worked
against the Open Food Facts API and already respects its search rate limit,
and calls it once per category. Three things matter for a run that takes the
best part of an hour:

  Each category is counted first. If one of the tags below is misspelled or
  does not exist, it comes back with zero products and is skipped, instead of
  failing the whole run half way through.

  Each category is saved the moment it finishes, in data/off_catalog/. If the
  connection drops or the laptop sleeps, running this again picks up where it
  stopped instead of starting over.

  Open Prices is queried once at the end for every barcode, rather than once
  per category.

    python src/build_catalog.py                 # all categories below
    python src/build_catalog.py --only en:cheeses,en:milks
    python src/build_catalog.py --refresh       # ignore saved categories
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import build_yogurt_dataset as off  # noqa: E402

CHECKPOINTS = PROJECT_ROOT / 'data' / 'off_catalog'
OUTPUT = PROJECT_ROOT / 'data' / 'off_spain.parquet'
REPORT = PROJECT_ROOT / 'data' / 'off_spain.report.json'

# The categories a Spanish supermarket shopper buys most often and where an own
# brand usually competes with a national one, which is the case this tool is
# for. They are Open Food Facts category tags. A wrong tag costs nothing: it
# is counted first and skipped if empty.
CATEGORIES = [
    'en:yogurts', 'en:dairy-desserts', 'en:cheeses', 'en:milks',
    'en:plant-based-milk-alternatives', 'en:butters', 'en:creams',
    'en:breakfast-cereals', 'en:biscuits', 'en:breads', 'en:chocolates',
    'en:pastas', 'en:rices', 'en:olive-oils', 'en:sauces', 'en:jams',
    'en:hams', 'en:sausages', 'en:canned-fishes', 'en:canned-vegetables',
    'en:fruit-juices', 'en:sodas', 'en:coffees', 'en:teas',
    'en:crisps', 'en:ice-creams', 'en:frozen-foods', 'en:legumes',
]


def count_products(category, country='en:spain'):
    """How many products Open Food Facts lists for a tag, without downloading them."""
    query = urlencode({'categories_tags': category, 'countries_tags': country,
                       'fields': 'code', 'page_size': 1, 'page': 1})
    from contextlib import closing
    with closing(off.open_url(off.PRODUCT_API + '?' + query)) as response:
        payload = json.load(response)
    return int(payload.get('count') or 0)


def checkpoint_path(category):
    return CHECKPOINTS / f'{off.tag_slug(category)}.parquet'


def fetch_category(category, country='en:spain'):
    products, mode = off.collect_products(0, 'api', category, country)
    products = products.copy()
    products['top_category'] = category
    products['source_mode'] = mode
    return products


def leaf_category(categories):
    """The most specific Open Food Facts tag a product carries.

    Open Food Facts lists a product's categories from the most general to the
    most specific, so the last tag is the narrowest description of what it is:
    "greek-style-yogurts" rather than "dairies". That ordering is a convention
    of the database rather than a guarantee, so this is an approximation, and
    the evaluation does not lean on it alone.
    """
    if not isinstance(categories, str) or not categories.strip():
        return None
    tags = [t.strip() for t in categories.split(',') if t.strip()]
    return tags[-1] if tags else None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', default=None,
                        help='Comma-separated category tags, instead of the full list.')
    parser.add_argument('--refresh', action='store_true',
                        help='Download again even the categories already saved.')
    parser.add_argument('--skip-prices', action='store_true',
                        help='Skip the final Open Prices lookup.')
    args = parser.parse_args()

    categories = ([c.strip() for c in args.only.split(',') if c.strip()]
                  if args.only else CATEGORIES)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    print('1/4 Counting products per category before downloading anything...', flush=True)
    counts = {}
    for category in categories:
        try:
            counts[category] = count_products(category)
        except Exception as exc:  # noqa: BLE001
            counts[category] = None
            print(f'    {category:38s} could not count: {exc}', flush=True)
            continue
        print(f'    {category:38s} {counts[category]:>7,}', flush=True)
        time.sleep(6.5)  # the count is a search request too

    wanted = [c for c in categories if counts.get(c)]
    skipped = [c for c in categories if counts.get(c) == 0]
    if skipped:
        print(f'    Skipping {len(skipped)} tag(s) with no Spanish products: {", ".join(skipped)}')
    total = sum(counts[c] for c in wanted)
    minutes = total / off.PAGE_SIZE * 6.5 / 60
    print(f'    About {total:,} products, roughly {minutes:.0f} minutes at the API rate limit.\n')

    print('2/4 Downloading, one category at a time, saving each as it finishes...', flush=True)
    frames, failures = [], {}
    for position, category in enumerate(wanted, start=1):
        path = checkpoint_path(category)
        if path.exists() and not args.refresh:
            frames.append(pd.read_parquet(path))
            print(f'    [{position}/{len(wanted)}] {category}: already saved, reusing', flush=True)
            continue
        print(f'    [{position}/{len(wanted)}] {category}: downloading...', flush=True)
        try:
            products = fetch_category(category)
        except Exception as exc:  # noqa: BLE001 - one category failing must not sink the rest
            failures[category] = str(exc)
            print(f'        failed: {exc}. Rerun to retry this one.', flush=True)
            continue
        products.to_parquet(path, index=False)
        frames.append(products)
        print(f'        {len(products):,} usable products saved', flush=True)

    if not frames:
        raise SystemExit('Nothing was downloaded.')

    print('\n3/4 Combining...', flush=True)
    combined = pd.concat(frames, ignore_index=True)
    before = len(combined)
    # A yogurt is also a dairy dessert in some records. Keep its first category
    # and drop the repeats, so no product is counted twice.
    combined = combined.drop_duplicates('barcode').reset_index(drop=True)
    combined['leaf_category'] = combined['categories'].map(leaf_category)
    print(f'    {before:,} rows, {len(combined):,} distinct products', flush=True)

    if not args.skip_prices:
        print('4/4 Looking up Open Prices for every barcode at once...', flush=True)
        try:
            prices = off.latest_spanish_prices(set(combined['barcode']))
            combined = combined.merge(prices, on='barcode', how='left', validate='one_to_one')
        except Exception as exc:  # noqa: BLE001
            failures['open_prices'] = str(exc)
            print(f'    Open Prices failed ({exc}); continuing without it.', flush=True)

    combined['retrieved_at_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    combined.to_parquet(OUTPUT, index=False)

    report = {
        'built_at_utc': combined['retrieved_at_utc'].iloc[0],
        'counted': counts, 'skipped_empty': skipped, 'failures': failures,
        'products': len(combined),
        'per_top_category': combined['top_category'].value_counts().to_dict(),
        'with_open_prices': int(combined['price_eur'].notna().sum())
                            if 'price_eur' in combined else 0,
        'own_brand_candidates': int(combined['is_private_label'].sum()),
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"\nDone: {len(combined):,} products across {combined['top_category'].nunique()} categories.")
    for category, n in report['per_top_category'].items():
        print(f'    {category:38s} {n:>7,}')
    if failures:
        print(f'Failures (rerun to retry): {list(failures)}')
    print(f'\nWrote {OUTPUT}\nand   {REPORT}')


if __name__ == '__main__':
    main()
