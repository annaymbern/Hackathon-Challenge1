"""Products and prices from Spanish supermarkets, in one table.

Our first price source, Open Prices, covered 8 of our 300 yogurts. Scraping
Mercadona ourselves got that to 32. Both were too thin to show anyone a real
saving, so instead of writing more scrapers we use two open projects that
already collect this every day, and that publish their method:

  OpenCesta (github.com/ruvelro/opencesta), ODbL 1.0, the same licence as
  Open Food Facts, so the two combine cleanly. Its data policy is the reason
  we trust it: public endpoints only, robots.txt respected, an identifiable
  user agent, and an explicit refusal to evade bot detection. We take its
  Mercadona catalogue (barcodes, legal names, packaging) and its set of
  judged product pairs, which external_benchmark.py uses.

  EasyCompra (github.com/elopositor/EasyCompra-datos), regenerated daily.
  It carries what OpenCesta's catalogue does not: price, price per kilo, and
  for Mercadona and Dia the full ingredient list. It has no stated licence;
  the data belongs to the supermarkets and to Open Food Facts, and we use it
  for a non-commercial university project with attribution.

Carrefour is left out by default, on purpose. EasyCompra reads it through a
browser built to avoid bot detection, which is the exact practice OpenCesta
refuses, and the Carrefour rows carry neither ingredients nor a price per
kilo, so they would add a price we cannot compare. Pass --include-carrefour if
the team decides otherwise; the reasoning is in LOG.md.

    python src/supermarkets.py                 # download and build
    python src/supermarkets.py --offline DIR   # build from a local copy
"""
import argparse
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT = DATA_DIR / 'supermarkets.parquet'
PROVENANCE = DATA_DIR / 'supermarkets.provenance.json'

EASYCOMPRA = 'https://raw.githubusercontent.com/elopositor/EasyCompra-datos/main'
OPENCESTA = 'https://raw.githubusercontent.com/ruvelro/opencesta/main'

CHAINS = ['mercadona', 'dia', 'lidl', 'alimerka']
OPTIONAL_CHAINS = ['carrefour']

USER_AGENT = ('PAIBS-Team3-university-project '
              '(+https://github.com/annaymbern/Hackathon-Challenge1)')

# Supermarkets write the unit of their reference price however they like:
# Mercadona says "kg" and "L", Dia says "KILO" and "LITRO", and both
# sometimes quote per 100 g or 100 ml. Everything is brought to one of four
# units, and the app only ever compares two prices that share a unit. A price
# per dozen eggs and a price per kilo of flour are both real, and comparing
# them would be nonsense.
_UNITS = {
    'kg': ('kg', 1.0), 'kilo': ('kg', 1.0), 'kilos': ('kg', 1.0),
    '100 g': ('kg', 10.0), '100g': ('kg', 10.0),
    'l': ('L', 1.0), 'litro': ('L', 1.0), 'litros': ('L', 1.0),
    '100 ml': ('L', 10.0), '100 ml.': ('L', 10.0), '100ml': ('L', 10.0),
    'ud': ('unit', 1.0), 'unidad': ('unit', 1.0), 'unidades': ('unit', 1.0),
    'dc': ('dozen', 1.0), 'dz': ('dozen', 1.0), 'docena': ('dozen', 1.0),
}


def normalise_unit(reference_price, reference_format):
    """(price, unit) on a common scale, or (None, None) if it cannot be read."""
    if reference_price is None or reference_format is None:
        return None, None
    try:
        price = float(reference_price)
    except (TypeError, ValueError):
        return None, None
    if not price > 0:
        return None, None
    key = re.sub(r'\s+', ' ', str(reference_format).strip().lower())
    if key not in _UNITS:
        return None, None
    unit, factor = _UNITS[key]
    return round(price * factor, 4), unit


def _fetch_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode('utf-8'))


def _fetch_bytes(url):
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _read_easycompra(chain, offline_dir=None):
    if offline_dir:
        return json.loads((Path(offline_dir) / 'EasyCompra-datos' / f'{chain}.json')
                          .read_text(encoding='utf-8'))
    return _fetch_json(f'{EASYCOMPRA}/{chain}.json')


def _read_opencesta_catalogue(offline_dir=None):
    import io
    if offline_dir:
        return pd.read_parquet(Path(offline_dir) / 'opencesta' / 'catalog' / 'mercadona.parquet')
    return pd.read_parquet(io.BytesIO(_fetch_bytes(f'{OPENCESTA}/catalog/mercadona.parquet')))


def _clean_ean(value):
    """Barcodes as text with no decoration. Some sources store them as
    numbers, which drops leading zeros and turns 13 digits into 8.41e12."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = re.sub(r'\D', '', str(value).split('.')[0])
    return text if 8 <= len(text) <= 14 else None


# Amounts of a nutrient written into the product name ("+Proteínas 20 g",
# "Proteína 20 gr", "fibra 5 g"). They look exactly like a pack size and are
# not one, so they are removed before the name is read for a weight.
_NUTRIENT_AMOUNT = re.compile(
    r'(?:\+\s*)?(?:prote[ií]nas?|fibra|az[uú]car(?:es)?|grasas?|sal|calcio|'
    r'col[aá]geno|vitamina\s*\w)\s*\d+(?:[.,]\d+)?\s*(?:g|gr|mg)\b',
    re.IGNORECASE)

# Supermarket shelf names write multipacks their own way: "125 g. pack 6",
# "120 g pack 8", "pack de 4". The count comes after the size, which is the
# opposite of the "4 x 125 g" that the Open Food Facts quantity field uses.
_SIZE_THEN_PACK = re.compile(
    r'(\d+(?:[.,]\d+)?)\s*(kg|g|gr|ml|cl|l)\.?\s*(?:pack|paquete|caja|x|×)\s*(?:de\s*)?(\d+)\b',
    re.IGNORECASE)

# Food sold in a liquid (tins, jars) must show its price per kilo of drained
# weight: what is left once the brine or oil is poured off. So a 111 g jar of
# mussels in escabeche is priced per kilo of the 69 g of mussels in it, and the
# shop's figure is higher than the pack weight suggests. That is the law being
# followed, not an error, and the first version of this check flagged dozens
# of them as wrong before we understood why.
_IN_LIQUID = re.compile(
    r'escabeche|al natural|en aceite|en salmuera|en conserva|cocid[oa]s?|'
    r'guisantes|esp[aá]rragos|aceitunas?|alcaparras|pepinillos|mejillones|'
    r'berberechos|almejas|navajas|at[uú]n|bonito|sardinas|caballa|anchoas|'
    r'jud[ií]as|garbanzos|lentejas|alubias|ma[ií]z|champi[nñ]ones|setas|'
    r'pimientos|alcachofas|palmito|melocot[oó]n en alm[ií]bar|pi[nñ]a en',
    re.IGNORECASE)


# Pet food sits on the same shelves and in the same catalogues as people food,
# and its names read alike: "Paté con salmón gato adulto" is a perfectly good
# match for a salmon pâté as far as a text model is concerned. The first full
# build had 301 such products across all four chains, 78 of them at Mercadona.
# Suggesting cat food as a cheaper alternative would end the demo.
#
# "Lengua de gato" is a Spanish biscuit, not a pet product, so it is let through.
_PET = re.compile(r'\b(?:gatos?|perros?|mascotas?|felinos?|caninos?|cachorros?|'
                  r'pienso|arena para|higiene animal)\b', re.IGNORECASE)
_PET_FALSE_FRIEND = re.compile(r'lenguas?\s+de\s+gato', re.IGNORECASE)
_NON_FOOD = re.compile(r'\b(?:detergente|suavizante|lej[ií]a|champ[uú]|gel de ba[nñ]o|'
                       r'desodorante|pa[nñ]al(?:es)?|compresas|papel higi[eé]nico|'
                       r'servilletas|bolsas de basura|insecticida|ambientador|toallitas)\b',
                       re.IGNORECASE)


def is_for_people(name):
    """False for pet food and household products, which share the catalogue."""
    if not isinstance(name, str):
        return True
    if _PET.search(name) and not _PET_FALSE_FRIEND.search(name):
        return False
    return not _NON_FOOD.search(name)


def shelf_name_grams(name):
    """Pack weight in grams read from a supermarket shelf name, or None."""
    from pricing import parse_quantity_grams, _TO_GRAMS

    if not isinstance(name, str) or not name.strip():
        return None
    cleaned = _NUTRIENT_AMOUNT.sub(' ', name)
    pack = _SIZE_THEN_PACK.search(cleaned)
    if pack:
        size = float(pack.group(1).replace(',', '.'))
        unit = _TO_GRAMS.get(pack.group(2).lower())
        count = float(pack.group(3))
        if unit and 0 < count <= 100:
            return size * unit * count
    return parse_quantity_grams(cleaned)


def _cross_check_prices(table):
    """Recompute the price per kilo from the pack size in the name, and flag
    the rows where the supermarket's own figure disagrees.

    The shops publish both a price and a price per kilo, and nearly always the
    two agree. When they do not, one of them is wrong, and a saving computed
    from the wrong one would tell somebody to buy the expensive product. The
    first build caught an Iberian ham shoulder listed at 49 euros for 750 g
    with a reference price of 980 euros per kilo: the pack size says 65.

    We do not overwrite the shop's figure, because our reading of the name can
    be wrong too. We mark the row, and the app will not use a flagged price to
    claim a saving.
    """
    checks = []
    for name, price, per_unit, unit in zip(table['name'], table['price_eur'],
                                           table['price_per_unit'], table['unit']):
        if unit not in ('kg', 'L') or not price or not per_unit or price != price:
            checks.append('not checked')
            continue
        grams = shelf_name_grams(name)
        if not grams:
            checks.append('not checked')
            continue
        from_name = float(price) * 1000.0 / grams
        ratio = max(from_name, per_unit) / min(from_name, per_unit)
        if ratio <= 1.5:
            checks.append('agrees')
            continue
        # The shop's per-kilo implies a lighter product than the pack: in a
        # liquid, that is the drained weight, and between 40% and 95% of the
        # pack is the range drained weights fall in.
        implied_share = from_name / per_unit
        if _IN_LIQUID.search(name) and 0.40 <= implied_share <= 0.95:
            checks.append('drained weight')
        else:
            checks.append('disagrees')
    table['price_check'] = checks
    return table


def build(include_carrefour=False, offline_dir=None):
    chains = CHAINS + (OPTIONAL_CHAINS if include_carrefour else [])
    frames, counts, failures = [], {}, {}

    for chain in chains:
        try:
            rows = _read_easycompra(chain, offline_dir)
        except Exception as exc:  # noqa: BLE001 - one chain failing must not sink the rest
            failures[chain] = str(exc)
            continue
        frame = pd.DataFrame(rows)
        if frame.empty:
            failures[chain] = 'empty file'
            continue
        frame['chain'] = chain
        frames.append(frame)
        counts[chain] = len(frame)

    if not frames:
        raise SystemExit(f'No supermarket data could be read: {failures}')

    raw = pd.concat(frames, ignore_index=True)

    def text(column):
        if column not in raw:
            return pd.Series([None] * len(raw))
        return raw[column].where(raw[column].notna(), None)

    table = pd.DataFrame({
        'chain': raw['chain'],
        'sku': text('external_id').astype(str),
        'ean': text('ean').map(_clean_ean),
        'name': text('name').fillna('').astype(str).str.strip(),
        'brand': text('brand'),
        'ingredients': text('ingredients'),
        'allergens': text('allergens'),
        'price_eur': pd.to_numeric(text('unit_price'), errors='coerce'),
        'url': text('share_url'),
        'photo_url': text('photo_url'),
    })

    normalised = [normalise_unit(p, f) for p, f
                  in zip(text('reference_price'), text('reference_format'))]
    table['price_per_unit'] = [p for p, _ in normalised]
    table['unit'] = [u for _, u in normalised]

    for column in ['energy_kcal_100g', 'fat_100g', 'saturated_fat_100g',
                   'carbohydrates_100g', 'sugars_100g', 'proteins_100g', 'salt_100g']:
        table[column] = pd.to_numeric(text(column), errors='coerce')

    # Mercadona's legal name ("Leche con cacao. UHT.") says what a product is
    # far more plainly than its shelf name, and it is what a regulator made
    # them write. OpenCesta has it for nearly every Mercadona barcode.
    try:
        catalogue = _read_opencesta_catalogue(offline_dir)
        catalogue = catalogue.assign(ean=catalogue['ean'].map(_clean_ean)).dropna(subset=['ean'])
        catalogue = catalogue.drop_duplicates('ean')[['ean', 'legal_name', 'packaging', 'origin']]
        table = table.merge(catalogue, on='ean', how='left')
    except Exception as exc:  # noqa: BLE001
        failures['opencesta_catalogue'] = str(exc)
        for column in ['legal_name', 'packaging', 'origin']:
            table[column] = None

    table = table[table['name'] != ''].drop_duplicates(['chain', 'sku']).reset_index(drop=True)
    table = _cross_check_prices(table)
    # Kept in the file and marked rather than dropped, so the count is visible
    # and anyone can check what was excluded and why.
    table['for_people'] = table['name'].map(is_for_people)
    # What the similarity model reads. The name always, the legal name when
    # we have it, the ingredients when we have them. A product with only a
    # name can still be matched, just with less to go on, and the app says so.
    table['has_ingredients'] = table['ingredients'].fillna('').str.len() > 10
    table['match_basis'] = table['has_ingredients'].map(
        {True: 'name and ingredients', False: 'name only'})

    provenance = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'sources': {
            'easycompra': {'url': EASYCOMPRA, 'licence': 'none stated; data belongs to '
                           'the supermarkets and to Open Food Facts (ODbL)'},
            'opencesta_catalogue': {'url': f'{OPENCESTA}/catalog/mercadona.parquet',
                                    'licence': 'ODbL 1.0'},
        },
        'carrefour_included': include_carrefour,
        'rows_per_chain': counts,
        'failures': failures,
        'rows': len(table),
        'with_barcode': int(table['ean'].notna().sum()),
        'with_ingredients': int(table['has_ingredients'].sum()),
        'with_price_per_unit': int(table['price_per_unit'].notna().sum()),
        'price_check': table['price_check'].value_counts().to_dict(),
        'excluded_pet_or_household': int((~table['for_people']).sum()),
    }
    return table, provenance


def load_supermarkets(path=OUTPUT, people_food_only=True):
    """The catalogue, without pet food and household products unless asked."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Run src/supermarkets.py first.')
    table = pd.read_parquet(path)
    if people_food_only and 'for_people' in table:
        table = table[table['for_people']].reset_index(drop=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--include-carrefour', action='store_true',
                        help='Off by default: see the module docstring for why.')
    parser.add_argument('--offline', default=None,
                        help='Folder holding local clones of EasyCompra-datos and opencesta.')
    args = parser.parse_args()

    table, provenance = build(args.include_carrefour, args.offline)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT, index=False)
    PROVENANCE.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"Products:              {provenance['rows']:,}")
    for chain, count in provenance['rows_per_chain'].items():
        print(f'    {chain:12s} {count:,}')
    print(f"With a barcode:        {provenance['with_barcode']:,}")
    print(f"With ingredients:      {provenance['with_ingredients']:,}")
    print(f"With a comparable price: {provenance['with_price_per_unit']:,}")
    print(f"Price per kilo cross-checked against the pack size: {provenance['price_check']}")
    print(f"Pet food and household products marked and left out: "
          f"{provenance['excluded_pet_or_household']}")
    if provenance['failures']:
        print(f"Could not read: {provenance['failures']}")
    print(f'\nWrote {OUTPUT}\nand   {PROVENANCE}')


if __name__ == '__main__':
    main()
