"""The demo: scan a barcode or search, see what else is the same thing and what it costs.

Run it from the project root:
    streamlit run app/app.py

The yogurt-only version of this page is still in app/yogurts.py, and how the
page looks, and why, is in app/look.py.

Two ways in, one place to look:

  Search          pick a product by name, in an aisle.
  Scan a barcode  point the camera at the barcode, or type its number. The
                  barcode is read from the photo with zxing-cpp.

Then three tabs, which are also the three parts of the demo:

  Closest match   what the model thinks is the same thing, in order. This is
                  the AI on its own, including its mistakes.
  Cheaper         the close matches that cost less per kilo, with the saving.
                  This is the reason anybody would use it.
  Greener         the close matches with a better Eco-Score, Open Food Facts'
                  environmental grade, and what they cost.

And a list: add the products you buy, and see what they cost at shelf price.

What it refuses to fake, because its value is that someone would act on it
standing in a shop:

  It never invents a price. Products without one say so, and a saving is
  only shown when both prices are per kilo (or both per litre) and both
  passed the cross-check in supermarkets.py. The store counts are read from
  the data, not typed in.
  It never calls two products identical. It says how close they are.
  It says where every product and every price came from.
"""
import html
import io
import sys
import unicodedata
from pathlib import Path

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'app'))

from build_index import INDEX, app_catalogue, fingerprint             # noqa: E402
from look import (AISLE_ICONS, CSS, ECO_ORDER, STORE_COLOURS,  # noqa: E402
                  eco_chip, euros, grade_badge, hi_res, icon_layer, nutri_strip)
from textprep import clean                                             # noqa: E402

st.set_page_config(page_title='Same thing, for less', page_icon='🏷️', layout='wide')
st.markdown(CSS, unsafe_allow_html=True)

POOL = 40      # how many close matches the Cheaper and Greener tabs choose from
WEIGHT = 0.5   # half finetuned model, half TF-IDF: see the LOG, 30 Nov evening


@st.cache_data(show_spinner='Reading the catalogue...')
def get_catalogue():
    return app_catalogue()


@st.cache_resource(show_spinner='Loading the index...')
def get_vectors(texts):
    """The finetuned model's vectors for this exact catalogue, saved in the repo.

    No model is loaded: every search starts from a product already embedded.
    If the catalogue changed since the index was built, the page says so
    instead of pairing vectors with the wrong products.
    """
    if not INDEX.exists():
        return RuntimeError(f'{INDEX.name} is missing. Run: python src/build_index.py')
    saved = np.load(INDEX)
    if str(saved['fingerprint']) != fingerprint(texts):
        return RuntimeError('The catalogue changed since the index was built. '
                            'Run: python src/build_index.py')
    return saved['vectors'].astype(np.float32)


@st.cache_resource(show_spinner='Reading the words...')
def get_pieces(texts):
    """TF-IDF on pieces of words, the other half of the score."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True,
                                 preprocessor=clean, min_df=2)
    return vectorizer.fit_transform(list(texts))


def fold(text):
    text = unicodedata.normalize('NFKD', str(text or '').casefold())
    return ''.join(c for c in text if not unicodedata.combining(c))


def has(value):
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    return str(value).strip() not in ('', 'nan', 'None', '<NA>')


def esc(value, limit=None):
    text = str(value).strip() if has(value) else ''
    text = text.replace('_', '')  # Open Food Facts marks allergens as _leche_
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + '…'
    return html.escape(text)


def per_unit(row):
    value, unit = row.get('price_per_kilo'), row.get('price_unit')
    if has(value) and unit in ('kg', 'L'):
        return float(value), unit
    return None, None


def saving(row, reference):
    """(euros less per unit, share less), or None if it cannot honestly be said."""
    value, unit = per_unit(row)
    ref_value, ref_unit = reference
    if value is None or ref_value is None or unit != ref_unit or ref_value <= 0:
        return None
    gap = ref_value - value
    return (gap, gap / ref_value) if gap > 0.005 else None


def eco_rank(grade):
    grade = str(grade or '').lower()
    return ECO_ORDER.index(grade) if grade in ECO_ORDER else None


def shot(row, inner='', hi=False):
    """A product photo box, with `inner` drawn on top of it.

    The photo is the top layer and the aisle's icon sits under it, so a missing
    photo shows the icon, never a broken-image box. `hi` asks for the full-size
    photo, for the big views; grids use the 400 px one.
    """
    layers = [icon_layer(AISLE_ICONS.get(row.get('aisle'), '🛒'))]
    url = row.get('photo_url')
    if has(url) and str(url).startswith('https://'):
        layers.insert(0, f'url("{html.escape(hi_res(url) if hi else str(url))}")')
    return (f'<div class="shot" style=\'background-image:{", ".join(layers)}\'>'
            f'{inner}</div>')


def who(row):
    bits = [esc(row.get('brands'), 40) or 'unknown brand']
    if has(row.get('quantity')):
        bits.append(esc(row.get('quantity'), 24))
    if row.get('data_source') and row['data_source'] != 'Open Food Facts':
        bits.append("from Mercadona's website")
    return ' · '.join(bits)


def card(row, score, reference, sticker=''):
    own = '<span class="own">own brand</span>' if row.get('is_private_label') else ''
    percent = max(0, min(100, round(score * 100)))
    value, unit = per_unit(row)
    if has(row.get('price_eur')):
        price = (f'<div class="price"><div class="big">{euros(float(row["price_eur"]))}</div>'
                 f'<div class="kg">{euros(value) + "/" + unit if value else "size unknown"}</div></div>'
                 f'<div class="where">{esc(row.get("price_store"), 24)}</div>')
    else:
        price = '<div class="price"><div class="nil">no price yet</div></div>'
    return f"""
<div class="card">
  {shot(row, sticker)}
  <div class="body">
    <div class="match"><b>{percent}%</b> match <span class="bar"><i style="width:{percent}%"></i></span></div>
    <div class="name">{esc(row['product_name'], 90) or '(no name)'}{own}</div>
    <div class="meta">{who(row)}</div>
    <div class="scores">{nutri_strip(row.get('nutriscore_grade'))}{eco_chip(row.get('environmental_score_grade'))}</div>
    <div class="foot">{price}</div>
  </div>
</div>"""


def money_sticker(cut, unit='kg'):
    return f'<div class="sticker">-{cut:.0%}<small>per {unit}</small></div>' if cut else ''


def phone(row, alt, alt_saving, reference):
    """The scanner in the hero: your product, and the switch if there is one."""
    reticle = ('<div class="reticle"><i class="tl"></i><i class="tr"></i>'
               '<i class="bl"></i><i class="br"></i><i class="beam"></i></div>')
    if alt is None:
        swap = ''
    elif alt_saving:
        gap, cut = alt_saving
        swap = (f'<div class="swap"><div class="lbl">Switch to</div>'
                f'<div class="nm">{esc(alt["product_name"], 44)}</div>'
                f'<div class="save">{euros(gap)}/{reference[1]} less · {cut:.0%}</div></div>')
    else:
        swap = (f'<div class="swap none"><div class="lbl">Closest match</div>'
                f'<div class="nm">{esc(alt["product_name"], 44)}</div>'
                f'<div class="save">No cheaper price for it yet</div></div>')
    return (f'<div class="phone"><div class="screen">'
            f'<div class="cam-view">{shot(row, reticle, hi=True)}</div>'
            f'<div class="scan-res"><div class="top">{grade_badge(row.get("nutriscore_grade"))}'
            f'<div><div class="nm">{esc(row["product_name"], 44)}</div>'
            f'<div class="sm">{esc(row.get("brands"), 30) or "unknown brand"}</div></div></div>'
            f'{swap}</div></div></div>')


# ---------------------------------------------------------------- the scanner

def read_barcode(photo):
    """The first barcode in a camera photo, as text, or None."""
    import zxingcpp
    from PIL import Image
    image = Image.open(io.BytesIO(photo.getvalue())).convert('RGB')
    found = zxingcpp.read_barcodes(image)
    return found[0].text if found else None


def find_barcode(products, code):
    """The catalogue row with this barcode, or None. EAN-8, UPC-A and EAN-13 all
    become 13 digits, so a UPC typed with its leading zero still matches."""
    digits = ''.join(c for c in str(code) if c.isdigit())
    if not digits:
        return None
    column = products['barcode'].astype(str).str.zfill(13)
    hits = products.index[column == digits.zfill(13)]
    return int(hits[0]) if len(hits) else None


def drop_scan():
    """Searching again puts the page back in search: the last thing touched wins."""
    st.session_state.pop('scan_pick', None)


def scan_panel(products):
    """The camera, or a typed number. Returns the product's row index, or None."""
    st.caption('Point the camera at the barcode, flat and in good light. Or type the number '
               'under the stripes.')
    photo = st.camera_input('Camera', label_visibility='collapsed', key='camera')
    typed = st.text_input('Or type the barcode', placeholder='for example 8076802085738',
                          key='typed_code')
    code = typed.strip()
    if not code and photo is not None:
        try:
            code = read_barcode(photo) or ''
        except Exception:  # a corrupt or empty photo should not break the page
            code = ''
        if not code:
            st.caption('No barcode found in that photo. Try closer, or type the number.')
    # A new code is looked up once; the same code on later reruns keeps its result.

    if code != st.session_state.get('seen_code', ''):
        st.session_state['seen_code'] = code
        st.session_state['scan_pick'] = find_barcode(products, code) if code else None
        st.session_state['scan_missing'] = bool(code) and st.session_state['scan_pick'] is None
    hit = st.session_state.get('scan_pick')
    if code and st.session_state.get('scan_missing'):
        digits = ''.join(c for c in code if c.isdigit())
        st.warning(f'Barcode {digits} is not in our catalogue yet.')
        st.markdown(f'Look it up on [Open Food Facts](https://world.openfoodfacts.org/product/{digits}).')
    elif hit is not None:
        st.success(f'Found {esc(products.loc[hit, "product_name"], 60)}. Search above to go back to search.')
    elif code:
        st.caption('Showing your search. Type or scan a new barcode to switch back.')
    return hit


# --------------------------------------------------------------- the search

def pick_by_search(products):
    """The aisle, the words and the product. Returns the row index, or None."""
    aisles = ['All aisles'] + sorted(products['aisle'].dropna().unique())
    left, right = st.columns([1, 2])
    aisle = left.selectbox('Aisle', aisles, on_change=drop_scan,
                           index=aisles.index('Postres y yogures') if 'Postres y yogures' in aisles else 0)
    search = right.text_input('Search', value='yogur griego', on_change=drop_scan,
                              placeholder='yogur griego, aceite de oliva, Hacendado...')

    pool = products if aisle == 'All aisles' else products[products['aisle'] == aisle]
    if search.strip():
        words = fold(search).split()
        haystack = pool['product_name'].map(fold) + ' ' + pool['brands'].map(fold)
        pool = pool[[all(w in h for w in words) for h in haystack]]
    # Priced, well-known products first: the case where the tool does its job.
    pool = pool.assign(_p=pool['price_eur'].isna(), _b=~pool['brands'].map(has))
    pool = pool.sort_values(['_p', '_b', 'product_name']).head(400)
    if pool.empty:
        st.info('Nothing matches that. Try fewer words, or "All aisles".')
        return None

    def label(i):
        row = products.loc[i]
        price = f" · {euros(float(row['price_eur']))}" if has(row['price_eur']) else ''
        brand = row['brands'] if has(row['brands']) else 'unknown brand'
        return f"{row['product_name']} · {brand}{price}"

    return st.selectbox(f'Your product ({len(pool):,} found)', pool.index, format_func=label,
                        on_change=drop_scan)


def headline(products):
    priced = products['price_eur'].notna()
    mercadona = int((priced & (products['price_store'] == 'Mercadona')).sum())
    st.markdown(f"""
<div class="brandrow"><div class="brandmark">€</div>
  <div class="brandname">Same thing, for less <span>· PAIBS Team 3</span></div></div>
<h1 class="masthead">Don't buy blind.<br><em>Scan it.</em></h1>
<p class="standfirst">Scan a barcode or search for what you usually buy. We find the product that is
really the same, in any language, and show what it costs per kilo next to its closest cheaper match.</p>
<p class="facts"><b>{len(products):,}</b> products we can compare, with an ingredient list or a price · <b>{int(priced.sum()):,}</b> with a price,
<b>{mercadona:,}</b> of them at Mercadona, from the day before · Open Food Facts, OpenCesta and Open Prices</p>
""", unsafe_allow_html=True)


def steps():
    st.markdown("""
<div class="steps">
  <div class="step"><b>Scan or search</b><span>A barcode, a name or an aisle.</span></div>
  <div class="step"><b>See what is the same</b><span>The closest products, in order, with a match figure.</span></div>
  <div class="step"><b>Switch when it is cheaper</b><span>Only when both prices per kilo are checked.</span></div>
</div>""", unsafe_allow_html=True)


def add_to_list(index):
    if 'list' not in st.session_state:
        st.session_state['list'] = []
    if index not in st.session_state['list']:
        st.session_state['list'].append(index)


def clear_list():
    st.session_state['list'] = []


def render_list(products):
    items = st.session_state.get('list', [])
    if not items:
        return
    rows, total, known = [], 0.0, 0
    for i in items:
        row = products.loc[i]
        if has(row['price_eur']):
            price = float(row['price_eur'])
            total += price
            known += 1
            cell = f'<span class="p">{euros(price)}</span>'
        else:
            cell = '<span class="p nil">no price yet</span>'
        brand = esc(row.get('brands'), 24)
        rows.append(f'<div class="li"><span>{esc(row["product_name"], 60)}'
                    f'{" <small>" + brand + "</small>" if brand else ""}</span>{cell}</div>')
    summary = (f'<div class="sum"><span>Known prices <small>({known} of {len(items)} items)</small>'
               f'</span><span>{euros(total)}</span></div>')
    st.markdown('<h2 class="sect">Your list</h2>'
                '<p class="sectnote">Shelf prices, one pack each. Products without a price are not added up.</p>'
                f'<div class="listing">{"".join(rows)}{summary}</div>', unsafe_allow_html=True)
    st.button('Clear list', on_click=clear_list)


def render_chains(products):
    priced = products[products['price_eur'].notna()]
    counts = priced['price_store'].value_counts()
    mercadona = int(counts.get('Mercadona', 0))
    cards = [f'<div class="chain"><div class="wm"><span class="dot" '
             f'style="background:{STORE_COLOURS["Mercadona"]}"></span>Mercadona</div>'
             f'<div class="n">{mercadona:,}</div>'
             f'<div class="t">Prices from OpenCesta, the day before. Matched by barcode.</div></div>']
    for store, n in [(s, int(c)) for s, c in counts.items() if s != 'Mercadona'][:4]:
        colour = STORE_COLOURS.get(store, '#65706A')
        cards.append(f'<div class="chain"><div class="wm"><span class="dot" style="background:{colour}">'
                     f'</span>{esc(store, 22)}</div><div class="n">{n:,}</div>'
                     f'<div class="t">Open Prices: shoppers report them, with the date and the store.</div></div>')
    cards.append('<div class="chain pending"><div class="wm">Dia, Alimerka, Ahorramas</div>'
                 '<div class="n">Not matched yet</div>'
                 '<div class="t">They publish prices but no barcodes. We will match them by name, '
                 'with a stated confidence, or not at all.</div></div>')
    st.markdown('<h2 class="sect">Where the prices come from</h2>'
                '<p class="sectnote">Only what we have checked. Each store is counted from the data '
                'above, not typed in.</p>'
                f'<div class="chains">{"".join(cards)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------- page

def main():
    products = get_catalogue()
    priced = products['price_eur'].notna().to_numpy()

    with st.sidebar:
        st.markdown('**Filters**')
        how_many = st.slider('Products to show', 2, 12, 6, step=2)
        priced_only = st.toggle('Only products with a price', value=False,
                                help='About 3,800 products have one, mostly from Mercadona, '
                                     'from the day before.')
        same_aisle = st.toggle('Only from the same aisle', value=True)
        own_only = st.toggle('Only own brands', value=False)
        st.markdown(
            '<div class="note">Products, ingredients, Nutri-Score and Eco-Score: Open Food '
            'Facts (ODbL). Prices: Mercadona via OpenCesta (ODbL) and Open Prices. The match '
            'figure is half our finetuned model, half TF-IDF on pieces of words.</div>',
            unsafe_allow_html=True)

    hero_left, hero_right = st.columns([1.3, 1], gap='large')
    with hero_left:
        headline(products)
        search_tab, scan_tab = st.tabs(['Search', 'Scan a barcode'])
        with search_tab:
            choice = pick_by_search(products)
        with scan_tab:
            scanned = scan_panel(products)
    phone_slot = hero_right.empty()   # filled once the product is known

    if scanned is not None:
        choice = scanned
    if choice is None:
        return

    steps()
    query = products.loc[choice]
    reference = per_unit(query)

    if has(query['price_eur']):
        value, unit = reference
        change = query.get('change_pct')
        history = ''
        if has(query.get('price_first')) and has(change):
            history = ('same price since August' if abs(change) < 0.5 else
                       f"{'up' if change > 0 else 'down'} {abs(change):.0f}% since August")
        tag = (f'<div class="pricetag"><div class="big">{euros(float(query["price_eur"]))}</div>'
               f'<div class="kg">{euros(value) + "/" + unit if value else "size unknown"}</div>'
               f'<div class="src">{esc(query.get("price_store"), 26)}'
               f'{" · " + history if history else ""}</div></div>')
    else:
        tag = '<div class="pricetag none"><div class="big">No price yet</div></div>'

    st.markdown(f"""
<h2 class="sect">Your product</h2>
<div class="yours">
  {shot(query, hi=True)}
  <div>
    <div class="name">{esc(query['product_name'])}</div>
    <div class="meta">{who(query)} · {esc(query.get('aisle'))}</div>
    <div class="scores" style="margin-top:.55rem">{nutri_strip(query.get('nutriscore_grade'))}{eco_chip(query.get('environmental_score_grade'))}</div>
    <div class="ing">{esc(query.get('ingredients_text'), 260) or '<i>no ingredient list</i>'}</div>
  </div>
  {tag}
</div>""", unsafe_allow_html=True)
    st.button('Add to my list', on_click=add_to_list, args=(choice,))

    vectors = get_vectors(tuple(products['text']))
    if isinstance(vectors, Exception):
        phone_slot.markdown(phone(query, None, None, reference), unsafe_allow_html=True)
        st.error('No suggestions: the product index did not load.')
        st.caption(str(vectors))
        return
    pieces = get_pieces(tuple(products['text']))

    # Half the finetuned model, half TF-IDF on pieces of words. The model
    # knows what kind of product something is (68% on our benchmark against
    # 59% for TF-IDF); TF-IDF catches the one word that changes the product,
    # "integral", "griego", "de orujo", which the model tends to blur (0.77
    # against 0.59 on the OpenCesta pairs). The mix keeps most of both.
    scores = WEIGHT * (vectors @ vectors[choice]) \
        + (1 - WEIGHT) * np.asarray((pieces @ pieces[choice].T).todense()).ravel()

    mask = np.ones(len(products), dtype=bool)
    mask[choice] = False
    # The same product in another size is not an alternative.
    mask &= products['product_name'].map(fold).to_numpy() != fold(query['product_name'])
    if priced_only:
        mask &= priced
    if same_aisle and has(query.get('aisle')):
        mask &= (products['aisle'] == query['aisle']).to_numpy()
    if own_only:
        mask &= products['is_private_label'].fillna(False).astype(bool).to_numpy()
    ranked = [i for i in np.argsort(-np.where(mask, scores, -np.inf))[:POOL]
              if mask[i]]

    # The cheaper close matches, closest first. Both the scanner and the
    # Cheaper tab read this list.
    cheap = [(i, saving(products.loc[i], reference)) for i in ranked]
    cheap = [(i, s) for i, s in cheap if s]
    if cheap:
        alt, alt_cut = cheap[0]
    elif ranked:
        alt, alt_cut = ranked[0], None
    else:
        alt, alt_cut = None, None
    phone_slot.markdown(phone(query, products.loc[alt] if alt is not None else None, alt_cut, reference),
                        unsafe_allow_html=True)

    closest, cheaper, greener = st.tabs(['Closest match', 'Cheaper', 'Greener'])

    with closest:
        st.markdown('<div class="tabnote">What the model thinks is the same product, closest '
                    'first, before looking at price. Its mistakes show here too.</div>',
                    unsafe_allow_html=True)
        shown = ranked[:how_many]
        cuts = {i: saving(products.loc[i], reference) for i in shown}
        st.markdown('<div class="grid">' + ''.join(
            card(products.loc[i], float(scores[i]), reference,
                 money_sticker(cuts[i][1] if cuts[i] else None, reference[1])) for i in shown)
            + '</div>', unsafe_allow_html=True)

    with cheaper:
        options = cheap
        if reference[0] is None:
            st.markdown('<div class="verdict neutral">This product has no price per kilo, so '
                        'there is nothing to compare against. Pick one with a price, or look at '
                        'the closest matches.</div>', unsafe_allow_html=True)
        elif not options:
            st.markdown('<div class="verdict neutral">None of the closest matches is cheaper '
                        'per kilo. This one is already a good buy.</div>', unsafe_allow_html=True)
        else:
            # The verdict is about the closest cheaper match, not the biggest
            # saving: a big saving on a different product is no saving.
            first, (gap, cut) = options[0]
            name = esc(products.loc[first]['product_name'], 60)
            st.markdown(f'<div class="verdict">Closest cheaper match: {name}, '
                        f'<b>{euros(gap)}/{reference[1]} less</b> ({cut:.0%}). '
                        f'{len(options)} of the {len(ranked)} closest matches '
                        f'{"costs" if len(options) == 1 else "cost"} less.</div>',
                        unsafe_allow_html=True)
            shown = options[:how_many]  # still closest first
            st.markdown('<div class="grid">' + ''.join(
                card(products.loc[i], float(scores[i]), reference, money_sticker(s[1], reference[1]))
                for i, s in shown) + '</div>', unsafe_allow_html=True)

    with greener:
        st.markdown('<div class="tabnote">The close matches that are at least as good for the '
                    'planet as yours, by Eco-Score (A+ best, F worst), the environmental grade '
                    'Open Food Facts computes from how a product is made, packed and shipped. '
                    'Greenest first, then closest.</div>', unsafe_allow_html=True)
        mine = eco_rank(query.get('environmental_score_grade'))
        options = [i for i in ranked
                   if eco_rank(products.loc[i].get('environmental_score_grade')) is not None
                   and (mine is None
                        or eco_rank(products.loc[i]['environmental_score_grade']) <= mine)]
        options.sort(key=lambda i: (eco_rank(products.loc[i]['environmental_score_grade']),
                                    -scores[i]))
        if not options:
            st.markdown('<div class="verdict neutral">None of the closest matches has an '
                        'Eco-Score as good as this one.</div>', unsafe_allow_html=True)
        else:
            better = [i for i in options if mine is not None
                      and eco_rank(products.loc[i]['environmental_score_grade']) < mine]
            grade = lambda g: 'A+' if g == 'a-plus' else str(g).upper()  # noqa: E731
            if mine is None:
                line = f'Your product has no Eco-Score. These {len(options)} close matches do.'
            elif better:
                line = (f'<b>{len(better)} close match{"es" if len(better) > 1 else ""}</b> '
                        f'score{"" if len(better) > 1 else "s"} better than your '
                        f'{grade(query["environmental_score_grade"])}.')
            else:
                line = (f'Yours is already {grade(query["environmental_score_grade"])}. '
                        f'<b>{len(options)} close matches</b> are just as green.')
            st.markdown(f'<div class="verdict">{line}</div>', unsafe_allow_html=True)

            def eco_sticker(i):
                g = products.loc[i]['environmental_score_grade']
                if mine is not None and eco_rank(g) < mine:
                    return f'<div class="sticker eco">{grade(g)}<small>Eco-Score</small></div>'
                return ''
            st.markdown('<div class="grid">' + ''.join(
                card(products.loc[i], float(scores[i]), reference, eco_sticker(i))
                for i in options[:how_many]) + '</div>', unsafe_allow_html=True)

    render_list(products)
    render_chains(products)

    st.markdown(
        '<div class="note">The match figure compares names and ingredient lists, not taste: a high '
        'figure means close, not identical. Mercadona prices are Madrid\'s, from the day before. A '
        'saving is shown only when both prices are per kilo, or both per litre, and both passed our '
        'cross-check against the pack size. The Eco-Score is computed by Open Food Facts, not by us.'
        '</div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
