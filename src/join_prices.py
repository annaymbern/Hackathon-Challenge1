"""Put a price on the Open Food Facts products: the table the app reads.

Open Food Facts says what a product is (ingredients, category, Nutri-Score,
Eco-Score). It says almost nothing about what it costs. The prices come from
two places, joined on the barcode, which is the one identifier both sides
share:

  Mercadona    every food product on its website, with yesterday's price and
               its price per kilo, already cross-checked in supermarkets.py.
               It is the only chain whose barcodes are published, which is
               why it is the price source here, and it is also Spain's
               largest supermarket.
  Open Prices  prices people photographed on receipts and shelves, the price
               database of the Open Food Facts project itself. For Spain it is
               thin (about a thousand observations), but it covers shops the
               Mercadona data does not, like Lidl, Carrefour or Consum.

Open Food Facts first, Mercadona second. Only 1,505 of Mercadona's 3,523 food
barcodes are in Open Food Facts. For the other 2,018 we take the product
itself from Mercadona's own listing, and the row says so in data_source.

The join is SQL, in sql/catalogue.sql, run by DuckDB straight over the
Parquet files: the same tool we chose in Work 1 for this job. Three small
Python functions (reading a pack size, spotting an own brand, writing a size)
are registered so the SQL can call them, rather than being rewritten in SQL.

    python src/join_prices.py
    python src/join_prices.py path/to/open_prices.parquet   # local copy
"""
import json
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

DATA = PROJECT_ROOT / 'data'
SQL = PROJECT_ROOT / 'sql' / 'catalogue.sql'
OUTPUT = DATA / 'products.parquet'
REPORT = DATA / 'products.report.json'
OPEN_PRICES = 'https://huggingface.co/datasets/openfoodfacts/open-prices/resolve/main/prices.parquet'


def _size_label(grams, unit='kg'):
    """750 -> '750 g', 1200 -> '1.2 kg'; in millilitres and litres for drinks."""
    if grams is None or grams != grams or not grams > 0:
        return ''
    small, big = ('ml', 'l') if unit == 'L' else ('g', 'kg')
    return f'{grams / 1000:g} {big}' if grams >= 1000 else f'{grams:g} {small}'


def connect(open_prices_source=OPEN_PRICES):
    import duckdb
    from build_yogurt_dataset import own_brand_candidate
    from pricing import parse_quantity_grams

    if str(open_prices_source).startswith('http'):
        cache = Path.home() / '.cache' / 'paibs-off' / 'open_prices.parquet'
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(open_prices_source, cache)
        open_prices_source = cache

    con = duckdb.connect()
    views = {'off': DATA / 'off_spain.parquet', 'shop': DATA / 'supermarkets.parquet',
             'history': DATA / 'price_summary.parquet', 'open_prices': Path(open_prices_source)}
    for name, path in views.items():
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    con.create_function('grams', lambda q: parse_quantity_grams(q) if q else None,
                        ['VARCHAR'], 'DOUBLE', null_handling='special')
    con.create_function('own_brand', lambda b: bool(own_brand_candidate(b or '')),
                        ['VARCHAR'], 'BOOLEAN', null_handling='special')
    con.create_function('size_label', _size_label, ['DOUBLE', 'VARCHAR'], 'VARCHAR',
                        null_handling='special')
    return con


def main(open_prices_source=OPEN_PRICES):
    con = connect(open_prices_source)
    con.execute(SQL.read_text(encoding='utf-8'))
    table = con.execute('SELECT * EXCLUDE (price_unit) RENAME (price_unit_checked AS price_unit) '
                        'FROM catalogue').df()
    table.to_parquet(OUTPUT, index=False)

    # The report is SQL too, over the table just built.
    con.register('result', table)
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    report = {
        'products': one('SELECT count(*) FROM result'),
        'from_open_food_facts': one("SELECT count(*) FROM result WHERE data_source = 'Open Food Facts'"),
        'from_mercadona_only': one("SELECT count(*) FROM result WHERE data_source <> 'Open Food Facts'"),
        'mercadona_subcategories_mapped_to_our_categories': one('SELECT count(*) FROM subcategory_map'),
        'with_ingredients': one('SELECT count(*) FROM result WHERE has_ingredients'),
        'with_price': one('SELECT count(*) FROM result WHERE price_eur IS NOT NULL'),
        'with_price_per_kilo': one('SELECT count(*) FROM result WHERE price_per_kilo IS NOT NULL'),
        'price_from_mercadona': one('SELECT count(*) FROM result WHERE in_mercadona'),
        'price_from_open_prices_only': one("SELECT count(*) FROM result WHERE price_source = 'Open Prices'"),
        'with_photo': one('SELECT count(*) FROM result WHERE photo_url IS NOT NULL'),
        'with_aisle': one('SELECT count(*) FROM result WHERE aisle IS NOT NULL'),
        'per_aisle': {row[0]: {'products': row[1], 'priced': row[2], 'priced_with_ingredients': row[3]}
                      for row in con.execute(
                          'SELECT aisle, count(*), count(price_eur), '
                          'count(price_eur) FILTER (WHERE has_ingredients) '
                          'FROM result GROUP BY aisle ORDER BY 3 DESC').fetchall()},
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_aisle'}, indent=2))
    print(f'Wrote {OUTPUT}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else OPEN_PRICES)
