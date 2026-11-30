"""Products and prices from five Spanish supermarkets, in one table.

Our first price source, Open Prices, covered 8 of our 300 yogurts. Scraping
Mercadona ourselves got that to 32. Both were too thin to show anyone a real
saving, so instead of writing more scrapers we reuse two open projects that
already collect this every day and publish how they do it.

  OpenCesta (github.com/ruvelro/opencesta), ODbL 1.0, the same licence as
  Open Food Facts, so the two combine cleanly. It publishes a snapshot every
  day as a GitHub release: the full shelf of Mercadona (four regions), Dia and
  Ahorramas, with yesterday's price, the price per kilo and, for Mercadona and
  Dia, the shop's own category and subcategory. Its data policy is why we
  trust it: public endpoints only, robots.txt respected, an identifiable user
  agent, and an explicit refusal to evade bot detection. Reading its release
  means we send no request to any supermarket at all.

  EasyCompra (github.com/elopositor/EasyCompra-datos), regenerated daily. It
  has what the snapshot lacks: ingredient lists and nutrition for Mercadona
  and Dia, joined here by the shop's product id. It is also our only source
  for Lidl and Alimerka. It has no stated licence; the data belongs to the
  supermarkets and to Open Food Facts, and we use it for a non-commercial
  university project with attribution.

Every row is marked rather than silently dropped, so the counts can be checked:

  for_people   False for household, cosmetics, pet food and nappies. Taken
               from the shop's category where it has one, otherwise guessed by
               a classifier trained on the shops that do (see _food_classifier).
  price_check  whether the shop's price per kilo agrees with the price and the
               pack size. price_per_unit_safe is the figure the app may use.

Carrefour is left out by default, on purpose. EasyCompra reads it through a
browser built to avoid bot detection, which is the exact practice OpenCesta
refuses (OpenCesta tried Carrefour with an honest user agent and was blocked;
it stopped there and documented it). The Carrefour rows also carry neither
ingredients nor a price per kilo. Pass --include-carrefour if the team decides
otherwise; the reasoning is in LOG.md.

    python src/supermarkets.py                 # download and build (seconds)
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
# The daily snapshot, published as a release asset. 'latest' always points
# at the newest day, and the date it was captured is saved in provenance.
OPENCESTA_RELEASE = ('https://github.com/ruvelro/opencesta/releases/latest/download/'
                     'prices.tar.gz')

CHAINS = ['mercadona', 'dia', 'lidl', 'alimerka']  # from EasyCompra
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
    'g': ('kg', 1000.0), 'ml': ('L', 1000.0),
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
    r'pimientos|alcachofas?|palmito|melocot[oó]n en alm[ií]bar|pi[nñ]a en|'
    r'mozzarella|burrata|queso fresco|feta|en alm[ií]bar|encurtid|vinagre|guindillas?|'
    r'piparras?|banderillas?|altramuces|cebollitas|variantes|jalape[nñ]os|berenjenas',
    re.IGNORECASE)
_TINNED = re.compile(r'conservas', re.IGNORECASE)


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
                       r'servilletas|bolsas de basura|insecticida|ambientador|toallitas|pasta dental|'
                       r'dent[ií]frico|bandejas? de aluminio|papel de aluminio|papel film|pilas?)\b',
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
    checks, safe = [], []
    # Mercadona's shelf names carry no size ("Aceite de oliva 0,4º Hacendado");
    # the size comes separately, and is used when the name has none.
    stated = table['pack_grams'] if 'pack_grams' in table else [None] * len(table)
    filed = table['category'] if 'category' in table else [None] * len(table)
    for name, price, per_unit, unit, pack, category in zip(
            table['name'], table['price_eur'], table['price_per_unit'], table['unit'],
            stated, filed):
        usable = per_unit if per_unit == per_unit else None
        if unit not in ('kg', 'L') or not price or not per_unit or price != price:
            checks.append('not checked')
            safe.append(usable)
            continue
        grams = shelf_name_grams(name) or (pack if pack == pack else None)
        if not grams:
            checks.append('not checked')
            safe.append(usable)
            continue
        from_name = float(price) * 1000.0 / grams
        ratio = max(from_name, per_unit) / min(from_name, per_unit)
        if ratio <= 1.5:
            checks.append('agrees')
            safe.append(usable)
            continue
        # The shop's per-kilo implies a lighter product than the pack: in a
        # liquid, that is the drained weight, and between 40% and 95% of the
        # pack is the range drained weights fall in.
        implied_share = from_name / per_unit
        # A shop that files the product under tinned and jarred food has
        # already told us it comes in a liquid, whatever the name says.
        in_liquid = _IN_LIQUID.search(name) or _TINNED.search(str(category or ''))
        if in_liquid and 0.40 <= implied_share <= 0.95:
            checks.append('drained weight')
            safe.append(usable)
            continue
        # A multipack priced per litre of one can. Ahorramas does this: a pack
        # of four 25 cl Red Bulls at 5.96 euros is listed at 23.84 euros per
        # litre, which is the price of the pack divided by one can. The real
        # figure is 5.96. When the shop's number is off by exactly the count
        # in the pack, that is the explanation, and the pack size is used.
        count = _pack_count(name)
        if count and count > 1 and abs(per_unit / from_name - count) / count < 0.05:
            checks.append('shop ignored pack size')
            safe.append(round(from_name, 4))
            continue
        checks.append('disagrees')
        safe.append(None)
    table['price_check'] = checks
    # The figure the app may use to claim a saving: the shop's own, except
    # where the check above showed it wrong, in which case either the
    # corrected one or nothing.
    table['price_per_unit_safe'] = safe
    return table


_PACK_COUNT = re.compile(r'(?:pack|paquete|caja|x|×)\s*(?:de\s*)?(\d{1,3})\b|(\d{1,3})\s*(?:x|×)\s*\d',
                         re.IGNORECASE)


def _pack_count(name):
    match = _PACK_COUNT.search(_NUTRIENT_AMOUNT.sub(' ', name or ''))
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def _read_opencesta_release(offline_dir=None):
    """The latest daily snapshot OpenCesta publishes, as one table.

    It is a GitHub release asset, a tar of Parquet files laid out as
    chain=.../zone=.../date=.../prices.parquet. Reading the release rather than
    calling the supermarkets means we put no load on their servers at all:
    OpenCesta already made one polite request per page, once a day, and we
    reuse what it published.
    """
    import io
    import tarfile
    import tempfile

    if offline_dir:
        root = Path(offline_dir) / 'opencesta-release'
        files = sorted(root.rglob('prices.parquet'))
    else:
        payload = _fetch_bytes(OPENCESTA_RELEASE)
        root = Path(tempfile.mkdtemp(prefix='opencesta-'))
        with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
            archive.extractall(root, filter='data')
        files = sorted(root.rglob('prices.parquet'))
    if not files:
        raise RuntimeError('the OpenCesta release held no price files')
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# Shop categories that are not food. Mercadona and Dia file every product
# under a category, so for them deciding what is food is a lookup rather than
# a guess. Baby food stays in; nappies do not. Supplements and parafarmacia go,
# because a vitamin pill is not something anyone compares by price per kilo.
NON_FOOD_CATEGORIES = {
    'Cuidado del cabello', 'Cuidado facial y corporal', 'Fitoterapia y parafarmacia',
    'Limpieza y hogar', 'Maquillaje', 'Mascotas',
    'cabello-y-belleza', 'cabello-y-perfumeria', 'higiene-y-cuidado-del-cuerpo',
    'limpieza-y-hogar', 'mascotas', 'salud-y-parafarmacia',
}
NON_FOOD_SUBCATEGORIES = {
    'Toallitas y pañales', 'Higiene y cuidado', 'Biberón y chupete',
    'panales-y-toallitas', 'higiene-y-cuidado',
}


def food_from_category(category, subcategory):
    """True or False from the shop's own filing, or None if there is none."""
    if not isinstance(category, str) or not category.strip():
        return None
    if category in NON_FOOD_CATEGORIES or subcategory in NON_FOOD_SUBCATEGORIES:
        return False
    return True


def _food_classifier(names, labels):
    """Learn food from not-food on the names the shops already filed.

    Ahorramas, Alimerka and Lidl publish no categories, and their catalogues
    mix yogurt with eyeliner and floor cleaner. A word list catches the obvious
    cases and misses the rest. Instead, about ten thousand Mercadona and Dia
    products whose shop category says food or not-food teach a small text
    classifier, which then labels the shops that do not say.

    Character n-grams rather than whole words, so "friegasuelos" and
    "limpiasuelos" look alike without anyone listing both. The accuracy on
    products held out from training is reported in the provenance file, so
    the guess comes with its error rate.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline

    def model():
        return make_pipeline(
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                            sublinear_tf=True, strip_accents='unicode', lowercase=True),
            LogisticRegression(max_iter=2000, C=4.0, class_weight='balanced'))

    train_x, test_x, train_y, test_y = train_test_split(
        names, labels, test_size=0.2, random_state=20261130, stratify=labels)
    checked = model().fit(train_x, train_y)
    predicted = checked.predict(test_x)
    test_y = pd.Series(test_y).to_numpy()
    accuracy = float((predicted == test_y).mean())
    # How often something that is not food would be shown as food: the error
    # that matters, since it puts shampoo among the suggestions.
    not_food = test_y == False  # noqa: E712
    leak = float((predicted[not_food] == True).mean()) if not_food.any() else 0.0  # noqa: E712
    final = model().fit(names, labels)
    return final, {'held_out_accuracy': round(accuracy, 4),
                   'non_food_shown_as_food': round(leak, 4),
                   'trained_on': len(names)}


def _size_grams(size, size_format):
    """OpenCesta's pack size (0.425, 'kg') in grams or millilitres."""
    try:
        size = float(size)
    except (TypeError, ValueError):
        return None
    if not size > 0:
        return None
    factor = {'kg': 1000.0, 'l': 1000.0}.get(str(size_format).strip().lower())
    return size * factor if factor else None


def _from_opencesta(snapshot):
    """One row per product for each chain in the OpenCesta snapshot.

    Mercadona is published for four zones (Madrid, Barcelona, Valencia,
    Alicante) because its prices are regional. The shelf price used here is
    Madrid's, and the cheapest and dearest zone are kept alongside so the app
    can say when a price depends on where you live.
    """
    snapshot = snapshot.copy()
    snapshot['sku'] = snapshot['sku'].astype(str)
    rows = []
    for chain, group in snapshot.groupby('chain'):
        spread = group.groupby('sku')['unit_price'].agg(['min', 'max', 'nunique'])
        preferred = {'mercadona': 'mad1'}.get(chain)
        if preferred:
            group = group.assign(_first=(group['zone'] != preferred).astype(int))
            group = group.sort_values(['sku', '_first'])
        group = group.drop_duplicates('sku').set_index('sku')
        group = group.join(spread)
        group['chain'] = chain
        rows.append(group.reset_index())
    table = pd.concat(rows, ignore_index=True)

    normalised = [normalise_unit(p, f) for p, f
                  in zip(table['reference_price'], table['reference_format'])]
    blank = lambda s: s.where(s.astype(str).str.strip() != '', None)  # noqa: E731
    return pd.DataFrame({
        'chain': table['chain'],
        'sku': table['sku'],
        'ean': table['ean'].map(_clean_ean) if 'ean' in table else None,
        'name': table['display_name'].fillna('').astype(str).str.strip(),
        'brand': table['brand'],
        'category': blank(table['category'].fillna('')),
        'subcategory': blank(table['subcategory'].fillna('')),
        'price_eur': pd.to_numeric(table['unit_price'], errors='coerce'),
        'price_min_eur': table['min'],
        'price_max_eur': table['max'],
        'price_per_unit': [p for p, _ in normalised],
        'unit': [u for _, u in normalised],
        'url': table['url'],
        'photo_url': table.get('thumbnail'),
        'pack_grams': [_size_grams(v, f) for v, f in zip(table['unit_size'], table['size_format'])],
        'captured_at': table['captured_at'].astype(str),
        'source': 'opencesta',
    })


def _from_easycompra(raw):
    def text(column):
        if column not in raw:
            return pd.Series([None] * len(raw), index=raw.index)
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
        'source': 'easycompra',
    })
    normalised = [normalise_unit(p, f) for p, f
                  in zip(text('reference_price'), text('reference_format'))]
    table['price_per_unit'] = [p for p, _ in normalised]
    table['unit'] = [u for _, u in normalised]
    for column in NUTRIENTS:
        table[column] = pd.to_numeric(text(column), errors='coerce')
    return table


MERCADONA_BRANDS = r'\b(Hacendado|Deliplus|Bosque Verde|Compy)\b'

NUTRIENTS = ['energy_kcal_100g', 'fat_100g', 'saturated_fat_100g',
             'carbohydrates_100g', 'sugars_100g', 'proteins_100g', 'salt_100g']
DETAIL_COLUMNS = ['ingredients', 'allergens'] + NUTRIENTS


def build(include_carrefour=False, offline_dir=None):
    failures, counts = {}, {}

    # 1. Easycompra: ingredients and nutrition for Mercadona and Dia, and the
    #    whole catalogue for the chains OpenCesta does not cover.
    easy_frames = []
    for chain in CHAINS + (OPTIONAL_CHAINS if include_carrefour else []):
        try:
            frame = pd.DataFrame(_read_easycompra(chain, offline_dir))
        except Exception as exc:  # noqa: BLE001 - one chain failing must not sink the rest
            failures[f'easycompra:{chain}'] = str(exc)
            continue
        if frame.empty:
            failures[f'easycompra:{chain}'] = 'empty file'
            continue
        frame['chain'] = chain
        easy_frames.append(frame)
    easy = _from_easycompra(pd.concat(easy_frames, ignore_index=True)) if easy_frames \
        else pd.DataFrame(columns=['chain', 'sku'])

    # 2. OpenCesta: the full shelf, with the shop's own categories and
    #    yesterday's price, for every chain it covers.
    try:
        snapshot = _read_opencesta_release(offline_dir)
        fresh = _from_opencesta(snapshot)
        release_date = str(snapshot['captured_at'].astype(str).max())
    except Exception as exc:  # noqa: BLE001
        failures['opencesta_release'] = str(exc)
        fresh, release_date = pd.DataFrame(columns=['chain', 'sku']), None

    covered = set(fresh['chain'].unique())
    if len(fresh):
        details = easy[easy['chain'].isin(covered)][['chain', 'sku'] + DETAIL_COLUMNS
                                                    + ['ean', 'brand', 'photo_url']].rename(
            columns={'ean': 'ean_easy', 'brand': 'brand_easy', 'photo_url': 'photo_easy'})
        fresh = fresh.merge(details.drop_duplicates(['chain', 'sku']),
                            on=['chain', 'sku'], how='left')
        fresh['ean'] = fresh['ean'].fillna(fresh.pop('ean_easy'))
        fresh['brand'] = fresh['brand'].fillna(fresh.pop('brand_easy'))
        fresh['photo_url'] = fresh['photo_url'].fillna(fresh.pop('photo_easy'))
        # Mercadona publishes no brand field, but its own brands are always in
        # the shelf name ("Yogur griego natural Hacendado").
        named = fresh['name'].str.extract(MERCADONA_BRANDS, expand=False)
        is_merc = fresh['chain'] == 'mercadona'
        fresh.loc[is_merc, 'brand'] = fresh.loc[is_merc, 'brand'].fillna(named[is_merc])
    table = pd.concat([fresh, easy[~easy['chain'].isin(covered)]], ignore_index=True)

    # Mercadona's legal name ("Leche con cacao. UHT.") says what a product is
    # far more plainly than its shelf name, and it is what a regulator made
    # them write. OpenCesta's catalogue has it, with the barcode, per SKU.
    try:
        catalogue = _read_opencesta_catalogue(offline_dir)
        catalogue = catalogue.assign(chain='mercadona', sku=catalogue['sku'].astype(str),
                                     ean_catalogue=catalogue['ean'].map(_clean_ean))
        catalogue = catalogue.drop_duplicates('sku')[
            ['chain', 'sku', 'ean_catalogue', 'legal_name', 'packaging', 'origin']]
        table = table.merge(catalogue, on=['chain', 'sku'], how='left')
        table['ean'] = table['ean'].fillna(table.pop('ean_catalogue'))
    except Exception as exc:  # noqa: BLE001
        failures['opencesta_catalogue'] = str(exc)
        for column in ['legal_name', 'packaging', 'origin']:
            table[column] = None

    table = table[table['name'] != ''].drop_duplicates(['chain', 'sku']).reset_index(drop=True)
    for column in ['category', 'subcategory', 'price_min_eur', 'price_max_eur', 'captured_at']:
        if column not in table:
            table[column] = None
    counts = table['chain'].value_counts().to_dict()
    table = _cross_check_prices(table)

    # What is food. The shop's category where there is one; otherwise a
    # classifier trained on the shops that have one. Pet food is caught by
    # name on top of that, because "paté de salmón para gatos" reads like
    # food to any model that does not know cats are not customers.
    by_category = [food_from_category(c, s) for c, s
                   in zip(table['category'], table['subcategory'])]
    table['food_basis'] = ['shop category' if v is not None else 'predicted from name'
                           for v in by_category]
    known = [v is not None for v in by_category]
    classifier_report = None
    labelled = table[known]
    if labelled.shape[0] > 500 and labelled['name'].nunique() > 500:
        classifier, classifier_report = _food_classifier(
            labelled['name'].tolist(), [bool(v) for v in pd.Series(by_category)[known]])
        unknown = [not k for k in known]
        guesses = classifier.predict(table.loc[unknown, 'name'].tolist()) if any(unknown) else []
        filled = list(by_category)
        for position, guess in zip([i for i, u in enumerate(unknown) if u], guesses):
            filled[position] = bool(guess)
    else:
        filled = [True if v is None else v for v in by_category]
    table['for_people'] = [bool(f) and is_for_people(n) for f, n in zip(filled, table['name'])]

    table['has_ingredients'] = table['ingredients'].fillna('').str.len() > 10
    table['match_basis'] = table['has_ingredients'].map(
        {True: 'name and ingredients', False: 'name only'})

    food = table[table['for_people']]
    provenance = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'prices_captured_on': release_date,
        'sources': {
            'opencesta_release': {'url': OPENCESTA_RELEASE, 'licence': 'ODbL 1.0',
                                  'chains': sorted(covered)},
            'opencesta_catalogue': {'url': f'{OPENCESTA}/catalog/mercadona.parquet',
                                    'licence': 'ODbL 1.0'},
            'easycompra': {'url': EASYCOMPRA, 'licence': 'none stated; data belongs to '
                           'the supermarkets and to Open Food Facts (ODbL)',
                           'used_for': 'ingredients and nutrition, and the whole catalogue '
                                       'of the chains OpenCesta does not cover'},
        },
        'carrefour_included': include_carrefour,
        'rows_per_chain': counts,
        'food_per_chain': food['chain'].value_counts().to_dict(),
        'failures': failures,
        'rows': len(table),
        'food_rows': len(food),
        'food_with_shop_category': int(food['category'].notna().sum()),
        'food_with_barcode': int(food['ean'].notna().sum()),
        'food_with_ingredients': int(food['has_ingredients'].sum()),
        'food_with_price_per_unit': int(food['price_per_unit'].notna().sum()),
        'price_check': table['price_check'].value_counts().to_dict(),
        'mercadona_regional_prices': {
            'products_in_all_zones': int(table.loc[table['chain'] == 'mercadona',
                                                   'price_max_eur'].notna().sum()),
            'products_whose_price_depends_on_zone': int(
                ((table['chain'] == 'mercadona')
                 & (table['price_max_eur'] > table['price_min_eur'])).sum()),
        },
        'food_classifier': classifier_report,
        'not_food_marked': int((~table['for_people']).sum()),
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

    print(f"Prices captured on:    {provenance['prices_captured_on']}")
    print(f"Products:              {provenance['rows']:,}, of which food: {provenance['food_rows']:,}")
    for chain, count in provenance['rows_per_chain'].items():
        food = provenance['food_per_chain'].get(chain, 0)
        print(f'    {chain:12s} {count:>6,} listed, {food:>6,} food')
    print(f"Food with the shop's own category:  {provenance['food_with_shop_category']:,}")
    print(f"Food with a barcode:                {provenance['food_with_barcode']:,}")
    print(f"Food with ingredients:              {provenance['food_with_ingredients']:,}")
    print(f"Food with a comparable price:       {provenance['food_with_price_per_unit']:,}")
    print(f"Price per kilo cross-checked against the pack size: {provenance['price_check']}")
    regional = provenance['mercadona_regional_prices']
    print(f"Mercadona products whose price depends on the zone: "
          f"{regional['products_whose_price_depends_on_zone']:,} of {regional['products_in_all_zones']:,}")
    if provenance['food_classifier']:
        report = provenance['food_classifier']
        print(f"Food / not-food guessed for shops without categories, by a classifier "
              f"trained on {report['trained_on']:,} filed products: "
              f"{report['held_out_accuracy']:.1%} right on held-out products, "
              f"{report['non_food_shown_as_food']:.1%} of non-food let through")
    if provenance['failures']:
        print(f"Could not read: {provenance['failures']}")
    print(f'\nWrote {OUTPUT}\nand   {PROVENANCE}')


if __name__ == '__main__':
    main()
