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

Mercadona wins where both exist: it is yesterday's shelf price, the other may
be months old. Every row says where its price came from and on which date.

Open Food Facts first, Mercadona second. Only 1,505 of Mercadona's 3,523 food
barcodes are in Open Food Facts. For the other 2,018 we take the product
itself from Mercadona's own listing (name, ingredients, legal name), and the
row says so in data_source. That keeps the cheapest own-brand alternatives in
the app even when no Open Food Facts contributor has scanned them yet.

Every product also gets an aisle in Spanish, Mercadona's own (Postres y
yogures, Charcutería y quesos...), so the app can be browsed the way a shop is.
For products Mercadona does not sell, the aisle is the one Mercadona uses most
for that Open Food Facts category, learned from the products both share.

    python src/join_prices.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

DATA = PROJECT_ROOT / 'data'
OUTPUT = DATA / 'products.parquet'
REPORT = DATA / 'products.report.json'
OPEN_PRICES = 'https://huggingface.co/datasets/openfoodfacts/open-prices/resolve/main/prices.parquet'


def open_prices_spain(source=OPEN_PRICES):
    """Latest Spanish observation per barcode, from the Open Prices export."""
    import duckdb
    from build_yogurt_dataset import PRICE_SQL

    if str(source).startswith('http'):
        cache = Path.home() / '.cache' / 'paibs-off' / 'open_prices.parquet'
        if not cache.exists():
            import urllib.request
            cache.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(source, cache)
        source = cache
    con = duckdb.connect()
    products = pd.read_parquet(DATA / 'off_spain.parquet', columns=['barcode'])
    con.register('wanted', products)
    return con.execute(PRICE_SQL, [str(source)]).df()


def _size_label(grams):
    if grams is None or grams != grams or not grams > 0:
        return ''
    return f'{grams / 1000:g} kg' if grams >= 1000 else f'{grams:g} g'


def main(open_prices_source=OPEN_PRICES):
    from pricing import parse_quantity_grams
    from supermarkets import load_supermarkets

    products = pd.read_parquet(DATA / 'off_spain.parquet')
    shop = load_supermarkets(people_food_only=False)
    merc = shop[(shop['chain'] == 'mercadona') & shop['ean'].notna()].copy()
    merc = merc.drop_duplicates('ean')
    merc = merc.rename(columns={
        'ean': 'barcode', 'name': 'shop_name', 'price_eur': 'shop_price_eur',
        'price_per_unit_safe': 'shop_price_per_unit', 'unit': 'shop_unit',
        'url': 'shop_url', 'photo_url': 'shop_photo_url', 'captured_at': 'shop_price_date',
        'category': 'shop_category', 'subcategory': 'shop_subcategory'})
    keep = ['barcode', 'shop_name', 'shop_price_eur', 'shop_price_per_unit', 'shop_unit',
            'price_check', 'price_min_eur', 'price_max_eur', 'shop_url', 'shop_photo_url',
            'shop_price_date', 'shop_category', 'shop_subcategory', 'legal_name']
    table = products.merge(merc[keep], on='barcode', how='left')
    table['in_mercadona'] = table['shop_price_eur'].notna()

    # Three months of Mercadona prices, so the app can say whether today's
    # price is the usual one.
    history = DATA / 'price_summary.parquet'
    if history.exists():
        summary = pd.read_parquet(history)
        summary = summary[summary['chain'] == 'mercadona'][['sku', 'price_first', 'price_changes',
                                                            'change_pct', 'first_seen']]
        skus = shop[shop['chain'] == 'mercadona'][['ean', 'sku']].dropna().drop_duplicates('ean')
        summary = summary.merge(skus, on='sku').rename(columns={'ean': 'barcode'}).drop(columns='sku')
        table = table.merge(summary.drop_duplicates('barcode'), on='barcode', how='left')

    try:
        observed = open_prices_spain(open_prices_source)
        observed = observed.rename(columns={c: f'op_{c}' for c in observed.columns if c != 'barcode'})
        table = table.merge(observed, on='barcode', how='left')
    except Exception as exc:  # noqa: BLE001
        print(f'Open Prices skipped: {exc}')
        table['op_price_eur'] = None

    # One price per product for the app, with where it came from.
    grams = table['quantity'].map(parse_quantity_grams)
    op_per_kilo = table['op_price_eur'] * 1000.0 / grams
    table['price_eur'] = table['shop_price_eur'].fillna(table['op_price_eur'])
    table['price_per_kilo'] = table['shop_price_per_unit'].where(
        table['shop_unit'].isin(['kg', 'L']), None)
    table['price_per_kilo'] = table['price_per_kilo'].fillna(op_per_kilo.where(table['shop_price_eur'].isna()))
    liquid = table['quantity'].fillna('').str.contains(r'\d\s*(?:ml|cl|l|litros?)\b', case=False)
    table['price_unit'] = table['shop_unit'].where(table['shop_price_eur'].notna(),
                                                   liquid.map({True: 'L', False: 'kg'}))
    table.loc[table['price_per_kilo'].isna(), 'price_unit'] = None
    table['price_source'] = None
    table.loc[table['op_price_eur'].notna(), 'price_source'] = 'Open Prices'
    table.loc[table['in_mercadona'], 'price_source'] = 'Mercadona'
    # Open Prices stores the full street address; the shop's name is the part
    # before the first comma.
    short_store = table['op_price_store'].astype('string').str.split(',').str[0].str.strip()
    table['price_store'] = short_store.where(table['price_source'] == 'Open Prices', 'Mercadona')
    table.loc[table['price_source'].isna(), 'price_store'] = None
    table['price_date'] = table['shop_price_date'].where(table['in_mercadona'], table.get('op_price_date'))

    table['data_source'] = 'Open Food Facts'

    # Mercadona products Open Food Facts does not have.
    food = shop[(shop['chain'] == 'mercadona') & shop['for_people'] & shop['ean'].notna()]
    missing = food[~food['ean'].isin(table['barcode'])].drop_duplicates('ean')
    extra = pd.DataFrame({
        'barcode': missing['ean'], 'product_name': missing['name'],
        'brands': missing['brand'].fillna(''),
        'ingredients_text': missing['ingredients'].fillna(''),
        'quantity': missing['pack_grams'].map(_size_label), 'categories': '',
        'countries_tags': 'en:spain',
        'shop_name': missing['name'], 'shop_price_eur': missing['price_eur'],
        'shop_price_per_unit': missing['price_per_unit_safe'], 'shop_unit': missing['unit'],
        'price_check': missing['price_check'], 'price_min_eur': missing['price_min_eur'],
        'price_max_eur': missing['price_max_eur'], 'shop_url': missing['url'],
        'shop_photo_url': missing['photo_url'], 'shop_price_date': missing['captured_at'],
        'shop_category': missing['category'], 'shop_subcategory': missing['subcategory'],
        'legal_name': missing['legal_name'], 'in_mercadona': True, 'sold_at_mercadona': True,
        'data_source': 'Mercadona (not in Open Food Facts)',
    })
    from build_yogurt_dataset import own_brand_candidate
    extra['is_private_label'] = extra['brands'].map(own_brand_candidate)
    extra['has_ingredients'] = extra['ingredients_text'].str.len() >= 8
    extra['price_eur'] = extra['shop_price_eur']
    extra['price_per_kilo'] = extra['shop_price_per_unit'].where(extra['shop_unit'].isin(['kg', 'L']))
    extra['price_unit'] = extra['shop_unit'].where(extra['price_per_kilo'].notna())
    extra['price_source'] = 'Mercadona'
    extra['price_store'] = 'Mercadona'
    extra['price_date'] = extra['shop_price_date']

    # Which of our 28 categories a Mercadona subcategory corresponds to,
    # learned from products that are in both, kept only when clear (60%+).
    both = table[table['in_mercadona'] & table['top_category'].ne('')]
    votes = both.groupby('shop_subcategory')['top_category'].agg(
        lambda s: (s.value_counts().index[0], s.value_counts(normalize=True).iloc[0]))
    sub_to_top = {sub: top for sub, (top, share) in votes.items() if share >= 0.6}
    extra['top_category'] = extra['shop_subcategory'].map(sub_to_top).fillna('')
    table = pd.concat([table, extra], ignore_index=True)
    table['in_mercadona'] = table['in_mercadona'].fillna(False).astype(bool)

    # The aisle, in Spanish.
    shared = table[table['in_mercadona'] & table['top_category'].ne('')]
    top_to_aisle = shared.groupby('top_category')['shop_category'].agg(lambda s: s.value_counts().index[0])
    table['aisle'] = table['shop_category'].fillna(table['top_category'].map(top_to_aisle))

    table.to_parquet(OUTPUT, index=False)
    with_ingredients = table['has_ingredients']
    report = {
        'products': len(table),
        'from_open_food_facts': int((table['data_source'] == 'Open Food Facts').sum()),
        'from_mercadona_only': int((table['data_source'] != 'Open Food Facts').sum()),
        'mercadona_subcategories_mapped_to_our_categories': len(sub_to_top),
        'with_ingredients': int(with_ingredients.sum()),
        'with_price': int(table['price_eur'].notna().sum()),
        'with_price_per_kilo': int(table['price_per_kilo'].notna().sum()),
        'price_from_mercadona': int(table['in_mercadona'].sum()),
        'price_from_open_prices_only': int((table['price_source'] == 'Open Prices').sum()),
        'with_aisle': int(table['aisle'].notna().sum()),
        'per_category': {c: {'products': int(len(g)), 'priced': int(g['price_eur'].notna().sum()),
                             'priced_with_ingredients': int((g['price_eur'].notna()
                                                             & g['has_ingredients']).sum())}
                         for c, g in table.groupby('aisle')},
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_category'}, indent=2))
    print(f'Wrote {OUTPUT}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else OPEN_PRICES)
