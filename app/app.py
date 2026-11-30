"""The demo: pick any product, see what else is the same thing and what it costs.

Run it from the project root:
    streamlit run app/app.py

The yogurt-only version of this page is still in app/yogurts.py.

The page is laid out like a supermarket shelf label, because that is the
comparison a shopper already knows how to read: the product, the price, and
underneath in small print the price per kilo, the only figure that lets you
compare a 125 g pot with a four-pack.

What it refuses to fake, because its value is that someone would act on it
standing in a shop:

  It never invents a price. Products without one say so, and a saving is
  only shown when both prices are per kilo (or both per litre) and both
  passed the cross-check in supermarkets.py.
  It never calls two products identical. It says how close they are.
  It says where every product and every price came from.
"""
import html
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
sys.path.insert(0, str(PROJECT_ROOT / 'app'))

from build_index import INDEX, app_catalogue, fingerprint  # noqa: E402
from style import CSS, euros                               # noqa: E402
from textprep import clean                                 # noqa: E402

st.set_page_config(page_title='Same thing, for less', page_icon='🛒', layout='wide')
st.markdown(CSS, unsafe_allow_html=True)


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


def esc(value, limit=None):
    text = '' if value is None or (isinstance(value, float) and value != value) else str(value).strip()
    # Open Food Facts marks allergens as _leche_; on a label that is noise.
    text = text.replace('_', '')
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + '…'
    return html.escape(text)


def has(value):
    return value is not None and not (isinstance(value, float) and np.isnan(value)) and value != ''


GRADES = {'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D', 'e': 'E', 'a-plus': 'A+'}


def badges(row):
    """Nutri-Score and Eco-Score, which Open Food Facts already computes."""
    parts = []
    nutri = GRADES.get(str(row.get('nutriscore_grade') or '').lower())
    eco = GRADES.get(str(row.get('environmental_score_grade') or '').lower())
    if nutri:
        parts.append(f'<span class="own">Nutri-Score {nutri}</span>')
    if eco:
        parts.append(f'<span class="own">Eco-Score {eco}</span>')
    return ''.join(parts)


def per_unit(row):
    value, unit = row.get('price_per_kilo'), row.get('price_unit')
    if has(value) and unit in ('kg', 'L'):
        return float(value), unit
    return None, None


def price_block(row, reference):
    price = row.get('price_eur')
    if not has(price):
        return '<div class="price"><div class="nil">no price</div></div>'
    store = row.get('price_store') or row.get('price_source') or ''
    value, unit = per_unit(row)
    lines = [f'<div class="big">{euros(float(price))}</div>']
    lines.append(f'<div class="kg">{euros(value)}/{unit}</div>' if value else
                 '<div class="kg">size unknown</div>')
    lines.append(f'<div class="kg">{esc(store, 28)}</div>')
    ref_value, ref_unit = reference
    if value and ref_value and unit == ref_unit:
        gap = value - ref_value
        if gap < -0.01:
            share = -gap / ref_value
            lines.append(f'<div class="save">{euros(-gap)}/{unit} less ({share:.0%})</div>')
        elif gap > 0.01:
            lines.append(f'<div class="more">{euros(gap)}/{unit} more</div>')
    return '<div class="price">' + ''.join(lines) + '</div>'


def describe(row):
    bits = [esc(row.get('brands')) or 'unknown brand', esc(row.get('aisle')) or '']
    if row.get('data_source') and row['data_source'] != 'Open Food Facts':
        bits.append('from Mercadona\'s website')
    return ' · '.join(b for b in bits if b)


def suggestion(row, score, reference):
    percent = max(0, min(100, round(score * 100)))
    own = '<span class="own">own brand</span>' if row.get('is_private_label') else ''
    ingredients = esc(row.get('ingredients_text'), 170) or '<i>no ingredient list</i>'
    return f"""
<div class="tag">
  <div class="score"><div class="n">{percent}<span>%</span></div>
    <div class="bar"><i style="width:{percent}%"></i></div></div>
  <div>
    <div class="name">{esc(row['product_name']) or '(no name)'}{own}{badges(row)}</div>
    <div class="meta">{describe(row)}</div>
    <div class="ing">{ingredients}</div>
  </div>
  {price_block(row, reference)}
</div>"""


def history_line(row):
    if not has(row.get('price_first')) or not has(row.get('price_eur')):
        return ''
    change = row.get('change_pct')
    if not has(change) or abs(change) < 0.5:
        return 'Same price since late August.'
    return f"{'Up' if change > 0 else 'Down'} {abs(change):.0f}% since late August."


def main():
    products = get_catalogue()
    priced = products['price_eur'].notna()

    with st.sidebar:
        st.markdown('**Settings**')
        how_many = st.slider('Suggestions', 1, 10, 4)
        priced_only = st.toggle('Only products with a price', value=True,
                                help='Mercadona sells about 3,500 of them, priced yesterday.')
        same_aisle = st.toggle('Only from the same aisle', value=False)
        own_only = st.toggle('Only own brands', value=False)
        st.markdown(
            f'<div class="note">{len(products):,} products sold in Spain: every one in '
            f'Open Food Facts with an ingredient list, plus everything Mercadona sells. '
            f'{int(priced.sum()):,} have a price.<br><br>Products and ingredients: Open Food '
            f'Facts (ODbL). Prices: Mercadona via OpenCesta (ODbL), and Open Prices.</div>',
            unsafe_allow_html=True)

    st.markdown('<h1 class="masthead">Same thing, for less</h1>'
                '<p class="standfirst">Find what you usually buy. We compare names and '
                'ingredient lists, in any language, and show what the closest '
                'alternatives cost per kilo.</p>', unsafe_allow_html=True)

    aisles = ['All aisles'] + sorted(products['aisle'].dropna().unique())
    left, right = st.columns([1, 2])
    aisle = left.selectbox('Aisle', aisles, index=aisles.index('Postres y yogures')
                           if 'Postres y yogures' in aisles else 0)
    search = right.text_input('Search', value='yogur griego',
                              placeholder='e.g. yogur griego, aceite de oliva, Hacendado')

    pool = products if aisle == 'All aisles' else products[products['aisle'] == aisle]
    if search.strip():
        words = fold(search).split()
        haystack = (pool['product_name'].map(fold) + ' ' + pool['brands'].map(fold))
        pool = pool[[all(w in h for w in words) for h in haystack]]
    # Priced products first: the case where the tool does its whole job.
    pool = pool.assign(_p=pool['price_eur'].isna()).sort_values(['_p', 'product_name']).head(300)
    if pool.empty:
        st.info('Nothing matches. Try fewer words, or another aisle.')
        return

    def label(i):
        row = products.loc[i]
        price = f" · {euros(float(row['price_eur']))}" if has(row['price_eur']) else ''
        return f"{row['product_name']} · {row['brands'] or 'unknown brand'}{price}"

    choice = st.selectbox(f'Your product ({len(pool)} shown)', pool.index, format_func=label)
    query = products.loc[choice]
    reference = per_unit(query)

    price_line = 'no price'
    if has(query['price_eur']):
        price_line = euros(float(query['price_eur']))
        if reference[0]:
            price_line += f' · {euros(reference[0])}/{reference[1]}'
        price_line += f" at {esc(query.get('price_store') or '')}"
    st.markdown(f"""
<div class="yours">
  <div class="name">{esc(query['product_name'])}{badges(query)}</div>
  <div class="meta">{describe(query)} · {esc(query.get('quantity')) or 'size not recorded'}
    · {price_line}</div>
  <div class="meta">{esc(history_line(query))}</div>
  <div class="ing">{esc(query.get('ingredients_text'), 320) or '<i>no ingredient list</i>'}</div>
</div>""", unsafe_allow_html=True)

    vectors = get_vectors(tuple(products['text']))
    if isinstance(vectors, Exception):
        st.error('No suggestions: the model did not load.')
        st.caption(str(vectors))
        return

    # Half the finetuned model, half TF-IDF on pieces of words. The model
    # knows what kind of product something is (68% on our benchmark against
    # 59% for TF-IDF); TF-IDF catches the one word that changes the product,
    # "integral", "griego", "de orujo", which the model tends to blur (0.77
    # against 0.59 on the OpenCesta pairs). The mix keeps most of both.
    pieces = get_pieces(tuple(products['text']))
    scores = 0.5 * (vectors @ vectors[choice]) \
        + 0.5 * np.asarray((pieces @ pieces[choice].T).todense()).ravel()
    mask = np.ones(len(products), dtype=bool)
    mask[choice] = False
    # The same product in another size is not an alternative.
    mask &= products['product_name'].map(fold).to_numpy() != fold(query['product_name'])
    if priced_only:
        mask &= priced.to_numpy()
    if same_aisle and has(query.get('aisle')):
        mask &= (products['aisle'] == query['aisle']).to_numpy()
    if own_only:
        mask &= products['is_private_label'].fillna(False).to_numpy()
    scores = np.where(mask, scores, -np.inf)
    top = np.argsort(-scores)[:how_many]
    top = [i for i in top if np.isfinite(scores[i])]

    st.markdown('<div class="sectionhead">Closest alternatives</div>', unsafe_allow_html=True)
    if not top:
        st.info('Nothing left after the filters. Turn one off in the sidebar.')
    else:
        st.markdown(''.join(suggestion(products.loc[i], float(scores[i]), reference)
                            for i in top), unsafe_allow_html=True)

    st.markdown(
        '<div class="note">Similarity compares names and ingredient lists, not taste. '
        'A high figure means the products are close, not that they are the same. '
        'Mercadona prices are Madrid\'s, from the day before; a saving is shown only '
        'when both prices are per kilo or both per litre.</div>', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
