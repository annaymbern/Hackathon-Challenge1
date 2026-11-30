"""Every food product Open Food Facts lists for Spain, from its official export.

extras/build_catalog.py did this through the search API, one page of 100 products
every six and a half seconds. On 30 November the search API answered "page
temporarily unavailable" to every request, and Open Food Facts asks people
who need many products not to hammer it anyway: for bulk use it publishes the
whole database as one Parquet file, refreshed daily, on its own Hugging Face
account (openfoodfacts/product-database, ODbL). This reads that file.

It is 7.7 GB for 4.8 million products from every country. It is read one row
group at a time, so it never has to fit in memory, and only the Spanish
products are kept. The download is cached outside the repository.

We tried this first in DuckDB, the tool we chose in Work 1, as one query:

    SELECT count(*) FROM 'food.parquet' WHERE list_contains(countries_tags, 'en:spain')

It took 5 min 19 s on our two-core machine, because it decodes every list of
countries in full. Reading only the country column, one row group at a time,
and fetching the other columns only for the groups that have Spanish rows,
takes 20 seconds. So the scan stays here, in pyarrow, and DuckDB does what it
is best at: the joins in sql/catalogue.sql, over the small files this writes.

The output has the same columns as data/yogurts_spain.parquet, so everything
that reads the yogurts (evaluation, pricing, the app) reads this too, plus:

  top_category       which of the 28 supermarket categories below (CATEGORIES)
                     the product falls in, or empty if none
  nutriscore_grade, nova_group, environmental_score_grade
                     what Open Food Facts already computes, for the
                     environmental angle of the course
  stores             where contributors saw it on sale

    python src/build_off_export.py                         # download and build
    python src/build_off_export.py --source food.parquet   # from a local copy
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from build_yogurt_dataset import own_brand_candidate  # noqa: E402

REPO = 'openfoodfacts/product-database'
FILE = 'food.parquet'
OUTPUT = PROJECT_ROOT / 'data' / 'off_spain.parquet'
REPORT = PROJECT_ROOT / 'data' / 'off_spain.report.json'
COUNTRY = 'en:spain'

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
COLUMNS = ['code', 'product_name', 'brands', 'ingredients_text', 'countries_tags',
           'categories_tags', 'quantity', 'obsolete', 'nutriscore_grade', 'nova_group',
           'environmental_score_grade', 'stores', 'labels_tags', 'last_modified_t',
           'completeness', 'unique_scans_n', 'images', 'lang']
IMAGE_ROOT = 'https://images.openfoodfacts.org/images/products'


def pick_text(entries, prefer=('es', 'main', 'en')):
    """The Spanish text if there is one, else the main language, else any.

    Names and ingredients are stored per language. A Spanish shopper reads the
    Spanish label, and the models compare better within one language, so
    Spanish wins when it exists. Products sold in Spain with only an Italian or
    German ingredient list keep that list: it is still the product's recipe.
    """
    if entries is None or len(entries) == 0:
        return ''
    by_lang = {e.get('lang'): (e.get('text') or '').strip() for e in entries}
    for lang in prefer:
        if by_lang.get(lang):
            return by_lang[lang]
    return next((t for t in by_lang.values() if t), '')


def image_url(code, images, lang=None):
    """The front photo of the pack, as Open Food Facts serves it.

    Photos are stored per language ("front_es", "front_fr"); the Spanish one
    is preferred, then the product's main language, then any front photo.
    Long barcodes are split into folders of three digits, which is how Open
    Food Facts lays out its image server.
    """
    if images is None or len(images) == 0:
        return None
    fronts = {i.get('key'): i.get('rev') for i in images
              if str(i.get('key') or '').startswith('front') and i.get('rev')}
    for key in ['front_es', f'front_{lang}', 'front'] + sorted(fronts):
        if key in fronts:
            code = str(code)
            if len(code) > 8:
                padded = code.zfill(13)
                folder = '/'.join([padded[:3], padded[3:6], padded[6:9], padded[9:]])
            else:
                folder = code
            return f'{IMAGE_ROOT}/{folder}/{key}.{int(fronts[key])}.400.jpg'
    return None


def top_category(tags):
    """The first of our 28 categories the product carries, in list order.

    The order in CATEGORIES puts the narrow ones before the wide ones where it
    matters (yogurts before dairy desserts, so a yogurt is a yogurt).
    """
    tags = set() if tags is None else set(tags)
    return next((c for c in CATEGORIES if c in tags), '')


def download(cache_dir):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE, repo_type='dataset', cache_dir=cache_dir)


def mercadona_barcodes():
    """Barcodes on Mercadona's shelf, from supermarkets.py, if it has been run.

    A product Mercadona sells is sold in Spain whatever its country tags say.
    94 of them are tagged only with other countries in Open Food Facts, and
    without this they would be lost.
    """
    path = PROJECT_ROOT / 'data' / 'supermarkets.parquet'
    if not path.exists():
        return set()
    shop = pd.read_parquet(path, columns=['chain', 'ean', 'for_people'])
    return set(shop.loc[(shop['chain'] == 'mercadona') & shop['for_people'], 'ean'].dropna())


def read_spain(path, extra_codes=frozenset()):
    parquet = pq.ParquetFile(path)
    available = [c for c in COLUMNS if c in parquet.schema_arrow.names]
    frames, scanned = [], 0
    for group in range(parquet.num_row_groups):
        head = parquet.read_row_group(group, columns=['countries_tags', 'code'])
        countries = head.column(0).to_pylist()
        codes = head.column(1).to_pylist()
        scanned += len(countries)
        wanted = [i for i, (tags, code) in enumerate(zip(countries, codes))
                  if (tags and COUNTRY in tags) or code in extra_codes]
        if wanted:
            table = parquet.read_row_group(group, columns=available).take(wanted)
            frames.append(table.to_pandas())
        if group % 500 == 0:
            kept = sum(len(f) for f in frames)
            print(f'    row group {group:>5}/{parquet.num_row_groups}: '
                  f'{scanned:,} scanned, {kept:,} Spanish', flush=True)
    return pd.concat(frames, ignore_index=True), scanned


def to_project_columns(raw):
    """Into the shape of data/yogurts_spain.parquet."""
    join = lambda tags: ','.join(tags) if tags is not None else ''  # noqa: E731
    table = pd.DataFrame({
        'barcode': raw['code'].astype(str).str.strip(),
        'product_name': raw['product_name'].map(pick_text),
        'brands': raw['brands'].fillna('').astype(str).str.strip(),
        'ingredients_text': raw['ingredients_text'].map(pick_text),
        'countries_tags': raw['countries_tags'].map(join),
        'categories': raw['categories_tags'].map(join),
        'quantity': raw['quantity'].fillna('').astype(str).str.strip(),
        'top_category': raw['categories_tags'].map(top_category),
        'nutriscore_grade': raw.get('nutriscore_grade'),
        'nova_group': raw.get('nova_group'),
        'environmental_score_grade': raw.get('environmental_score_grade'),
        'stores': raw.get('stores'),
        'labels': raw['labels_tags'].map(join) if 'labels_tags' in raw else '',
        'unique_scans_n': raw.get('unique_scans_n'),
        'last_modified_t': raw.get('last_modified_t'),
        'obsolete': raw['obsolete'].fillna(False).astype(bool) if 'obsolete' in raw else False,
        'image_url': [image_url(c, i, l) for c, i, l in
                      zip(raw['code'], raw['images'], raw.get('lang', [None] * len(raw)))],
    })
    valid = table['barcode'].str.fullmatch(r'\d{8}|\d{12}|\d{13}|\d{14}', na=False)
    table = table[valid & table['product_name'].ne('') & ~table['obsolete']]
    # Open Food Facts merges duplicates over time, but a few barcodes still
    # appear twice. Keep the most recently edited one.
    table = (table.sort_values('last_modified_t', ascending=False)
                  .drop_duplicates('barcode').reset_index(drop=True))
    table['is_private_label'] = table['brands'].map(own_brand_candidate)
    table['has_ingredients'] = table['ingredients_text'].str.len() >= 8
    return table.drop(columns=['obsolete'])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=None, help='A local copy of food.parquet.')
    parser.add_argument('--cache-dir', default=str(Path.home() / '.cache' / 'paibs-off'))
    parser.add_argument('--all-categories', action='store_true',
                        help='Keep Spanish products outside the 28 categories too.')
    args = parser.parse_args()

    source = args.source or download(args.cache_dir)
    print(f'1/3 Reading {source} one row group at a time...', flush=True)
    shelf = mercadona_barcodes()
    raw, scanned = read_spain(source, shelf)
    print(f'2/3 {len(raw):,} Spanish rows out of {scanned:,}. Cleaning...', flush=True)
    table = to_project_columns(raw)
    spanish = len(table)
    table['sold_at_mercadona'] = table['barcode'].isin(shelf)
    if not args.all_categories:
        # Our 28 categories, plus anything Mercadona sells: those have a
        # price, and a priced product is worth keeping whatever its category.
        table = table[table['top_category'].ne('') | table['sold_at_mercadona']].reset_index(drop=True)
    table['retrieved_at_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    table.to_parquet(OUTPUT, index=False)

    usable = table[table['has_ingredients']]
    report = {
        'built_at_utc': table['retrieved_at_utc'].iloc[0],
        'source': f'https://huggingface.co/datasets/{REPO} ({FILE}), ODbL 1.0',
        'products_scanned': scanned,
        'spanish_products': spanish,
        'kept': len(table),
        'in_our_categories': int(table['top_category'].ne('').sum()),
        'mercadona_food_barcodes': len(shelf),
        'mercadona_barcodes_in_open_food_facts': int(table['sold_at_mercadona'].sum()),
        'with_ingredients': len(usable),
        'own_brand_candidates': int(table['is_private_label'].sum()),
        'per_category': table['top_category'].value_counts().to_dict(),
        'per_category_with_ingredients': usable['top_category'].value_counts().to_dict(),
        'with_nutriscore': int(table['nutriscore_grade'].isin(list('abcde')).sum()),
        'with_environmental_score': int(table['environmental_score_grade']
                                        .isin(['a-plus', 'a', 'b', 'c', 'd', 'e', 'f']).sum()),
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"    Mercadona: {report['mercadona_barcodes_in_open_food_facts']:,} of its "
          f"{len(shelf):,} food barcodes are in Open Food Facts")
    print(f"3/3 {report['in_our_categories']:,} products in our 28 categories "
          f"({report['with_ingredients']:,} with ingredients), "
          f"of {spanish:,} Spanish products.")
    for category, n in report['per_category'].items():
        print(f"    {category:38s} {n:>7,}  ({report['per_category_with_ingredients'].get(category, 0):,} with ingredients)")
    print(f'\nWrote {OUTPUT}\nand   {REPORT}')


if __name__ == '__main__':
    main()
