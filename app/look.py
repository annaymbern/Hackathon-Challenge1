"""How the supermarket page looks.

The references are the things a Spanish shopper already reads without
thinking, and the scanner apps that people already trust:

  The shelf label. Product on the left, and on the right a yellow tag with the
  price in big condensed figures and the price per kilo in small print under
  it. Your product gets that tag.

  The offer sticker. A round stamp, slightly crooked, that says how much less
  you pay. It is the one loud thing on each suggestion, and it only appears
  when the saving is real (both prices per kilo, both checked).

  The Nutri-Score strip. Five letters, A to E, from dark green to red, with
  the product's own letter raised. The colours are the official ones, so the
  strip reads the same as on the pack. The Eco-Score, Open Food Facts'
  environmental grade, uses the same scale with a leaf.

  The scanner. A phone screen with a yellow reticle over the barcode, and the
  result under it: the product, its grade, and the switch. This is the demo's
  first picture, and it shows the real product, not a stock photo.

  Scanner apps like Yuka, which put the alternative's photo first: you
  recognise a product by its pack before you read its name. Photos are the
  full-size Open Food Facts front photos, uploaded by people who hold the
  pack. When there is none, the aisle's icon shows instead.

What it does not borrow: stock photos of generic products, supermarket logos
(their trademarks are not ours to reuse), and prices the data does not have.
Each store is a colour and a name, and the counts are the real ones.

One typeface, Archivo, in two widths: condensed and heavy for prices and
headlines, like the figures on a shelf tag, normal for everything else.
"""

FONT = ('https://fonts.googleapis.com/css2?'
        'family=Archivo:wdth,wght@62..125,400..900&display=swap')

NUTRI = {'a': '#038141', 'b': '#85BB2F', 'c': '#FECB02', 'd': '#EE8100', 'e': '#E63E11'}
ECO = {'a-plus': '#1E8F4E', 'a': '#2E9E5B', 'b': '#60AC0E', 'c': '#EEAE0E',
       'd': '#FF6F1E', 'e': '#DF1F1F', 'f': '#B0161C'}

# Brand colours only: a dot and a name, never a copy of a logo.
STORE_COLOURS = {'Mercadona': '#00843D', 'Lidl': '#0050AA', 'Dia': '#E30613',
                 'Carrefour': '#004E9F'}

CSS = f"""
<style>
@import url('{FONT}');

:root {{
  --paper: #F3F5F0;    /* milk white, a touch cool */
  --card:  #FFFFFF;
  --ink:   #13201A;
  --muted: #65706A;
  --line:  #DFE4DC;
  --tag:   #FFD43B;    /* shelf-label yellow */
  --save:  #0F7A3D;    /* the offer sticker */
  --save-soft: #E6F3EA;
}}

html, body, .stApp, .stApp p, .stApp label, .stApp div, .stApp span,
.stApp button, .stApp input, .stApp h1, .stApp h2, .stApp h3 {{
  font-family: 'Archivo', system-ui, -apple-system, sans-serif;
}}
.stApp [data-testid="stIconMaterial"], .stApp .material-icons,
.stApp .material-icons-outlined, .stApp span[class*="material"] {{
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}}
.stApp {{ background: var(--paper); color: var(--ink); }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1120px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Masthead */
.brandrow {{ display: flex; align-items: center; gap: .55rem; margin-bottom: 1.4rem; }}
.brandmark {{ width: 30px; height: 30px; border-radius: 50%; background: var(--tag);
             display: grid; place-items: center; font-weight: 900; font-size: .95rem;
             font-stretch: 75%; color: var(--ink); transform: rotate(-8deg); }}
.brandname {{ font-weight: 700; letter-spacing: -.01em; }}
.brandname span {{ color: var(--muted); font-weight: 500; }}
h1.masthead {{
  font-size: clamp(2.4rem, 6vw, 4.4rem); font-weight: 900; font-stretch: 72%;
  letter-spacing: -.02em; line-height: .95; margin: 0 0 .9rem 0; color: var(--ink);
}}
h1.masthead em {{ font-style: normal; background: var(--tag); padding: 0 .12em;
                  box-decoration-break: clone; -webkit-box-decoration-break: clone; }}
p.standfirst {{ color: var(--muted); font-size: 1.05rem; max-width: 58ch;
               line-height: 1.5; margin: 0 0 .5rem 0; }}
p.facts {{ color: var(--muted); font-size: .8rem; margin: 0 0 1.2rem 0; line-height: 1.5; }}
p.facts b {{ color: var(--ink); font-weight: 600; }}

h2.sect {{ font-weight: 900; font-stretch: 78%; font-size: 1.75rem; letter-spacing: -.01em;
           color: var(--ink); margin: 2.4rem 0 .2rem 0; }}
p.sectnote {{ color: var(--muted); font-size: .9rem; margin: 0 0 1rem 0; max-width: 70ch; }}

/* The scanner: a phone with a reticle over the barcode and the result under it */
.phone {{ background: var(--ink); border-radius: 34px; padding: 11px; max-width: 290px;
         margin: .6rem auto 0 auto; transform: rotate(-2.5deg);
         box-shadow: 0 24px 48px rgba(19,32,26,.24); }}
.screen {{ background: var(--card); border-radius: 25px; overflow: hidden; }}
.cam-view {{ position: relative; }}
.cam-view .shot {{ height: 210px; border-radius: 0; }}
.reticle {{ position: absolute; inset: 17% 12%; pointer-events: none; }}
.reticle i {{ position: absolute; width: 22px; height: 22px; border: 0 solid var(--tag); }}
.reticle .tl {{ top: 0; left: 0; border-top-width: 4px; border-left-width: 4px; border-radius: 5px 0 0 0; }}
.reticle .tr {{ top: 0; right: 0; border-top-width: 4px; border-right-width: 4px; border-radius: 0 5px 0 0; }}
.reticle .bl {{ bottom: 0; left: 0; border-bottom-width: 4px; border-left-width: 4px; border-radius: 0 0 0 5px; }}
.reticle .br {{ bottom: 0; right: 0; border-bottom-width: 4px; border-right-width: 4px; border-radius: 0 0 5px 0; }}
.reticle .beam {{ position: absolute; left: 4%; right: 4%; top: 50%; width: auto; height: 2px;
                 border: 0; background: var(--tag); box-shadow: 0 0 10px var(--tag); }}
.scan-res {{ padding: .75rem .85rem 1rem .85rem; }}
.scan-res .top {{ display: flex; gap: .6rem; align-items: center; }}
.gbadge {{ width: 38px; height: 38px; flex: none; border-radius: 10px; display: grid; place-items: center;
          color: #FFFFFF; font-weight: 900; font-stretch: 70%; font-size: 1.25rem; }}
.scan-res .nm {{ font-weight: 800; font-size: .92rem; line-height: 1.2; }}
.scan-res .sm {{ color: var(--muted); font-size: .72rem; margin-top: .1rem; }}
.swap {{ margin-top: .7rem; border: 2px solid var(--save); background: var(--save-soft);
        border-radius: 12px; padding: .55rem .65rem; }}
.swap .lbl {{ font-size: .68rem; font-weight: 700; color: var(--save); }}
.swap .nm {{ font-weight: 800; font-size: .86rem; line-height: 1.2; margin-top: .15rem; }}
.swap .save {{ margin-top: .3rem; font-weight: 900; font-stretch: 70%; font-size: 1.05rem; color: var(--save); }}
.swap.none {{ border-color: var(--line); background: #F4F5F2; }}
.swap.none .lbl {{ color: var(--muted); }}
.swap.none .save {{ color: var(--muted); font-size: .8rem; font-weight: 600; font-stretch: 100%; }}

/* The three things the page does, in order */
.steps {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem;
         margin: 1.6rem 0 .2rem 0; }}
.step {{ background: var(--card); border: 1px solid var(--line); border-top: 4px solid var(--tag);
        border-radius: 12px; padding: .85rem 1rem; }}
.step b {{ display: block; font-weight: 800; font-stretch: 85%; font-size: 1.02rem; }}
.step span {{ color: var(--muted); font-size: .82rem; line-height: 1.4; }}

/* Your product: a shelf label */
.yours {{
  display: grid; grid-template-columns: 120px minmax(0, 1fr) 190px; gap: 1.4rem;
  align-items: center; background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; padding: 1.2rem; margin: .6rem 0 .6rem 0;
}}
.yours .shot {{ width: 120px; height: 120px; }}
.yours .name {{ font-size: 1.45rem; font-weight: 800; font-stretch: 88%;
               letter-spacing: -.015em; line-height: 1.1; }}
.yours .meta {{ color: var(--muted); font-size: .86rem; margin-top: .3rem; }}
.yours .ing  {{ color: var(--muted); font-size: .78rem; line-height: 1.45; margin-top: .6rem;
               max-width: 80ch; }}
.pricetag {{
  background: var(--tag); border-radius: 6px; padding: .8rem 1rem .75rem 1rem;
  text-align: right; box-shadow: 0 1px 0 rgba(19,32,26,.08);
}}
.pricetag .big {{ font-size: 2.6rem; font-weight: 900; font-stretch: 68%; line-height: .9;
                 font-variant-numeric: tabular-nums; letter-spacing: -.01em; }}
.pricetag .kg  {{ font-size: .82rem; font-weight: 600; margin-top: .35rem;
                 font-variant-numeric: tabular-nums; }}
.pricetag .src {{ font-size: .7rem; margin-top: .15rem; opacity: .75; }}
.pricetag.none {{ background: #EEF0EB; color: var(--muted); }}
.pricetag.none .big {{ font-size: 1.2rem; font-stretch: 85%; }}

/* Product photo. Drawn as layered backgrounds: the photo on top, the aisle's
   icon under it. If the photo loads it covers the icon; if it does not (no
   connection, a removed image) the icon shows, and never a broken-image box. */
.shot {{ position: relative; border-radius: 10px; overflow: hidden;
         background-color: #F7F8F5; background-repeat: no-repeat, no-repeat;
         background-position: center, center; background-size: contain, 44px;
         background-origin: content-box; padding: 10px; }}
.card .shot {{ background-color: #FFFFFF; }}

/* The verdict line */
.verdict {{ display: flex; gap: .8rem; align-items: baseline; flex-wrap: wrap;
           background: var(--save-soft); border-radius: 10px; padding: .85rem 1.1rem;
           margin: 0 0 1.2rem 0; color: var(--save); font-size: .95rem; }}
.verdict b {{ font-size: 1.35rem; font-weight: 900; font-stretch: 72%; }}
.verdict.neutral {{ background: #EEF0EB; color: var(--muted); }}

/* Tabs, styled as aisle signs: dark plate for the aisle you are in */
.stTabs [role="tablist"] {{ gap: .4rem; border-bottom: 2px solid var(--ink); }}
.stTabs [data-testid="stTab"] {{ padding: .6rem 1.2rem !important; border-radius: 8px 8px 0 0;
                                 background: #E9ECE6; }}
.stTabs [data-testid="stTab"] p {{ font-weight: 800; font-size: 1.02rem; font-stretch: 85%; }}
.stTabs [data-testid="stTab"][aria-selected="true"] {{ background: var(--ink); }}
.stTabs [data-testid="stTab"][aria-selected="true"] p {{ color: #FFFFFF !important; }}
.stTabs .react-aria-SelectionIndicator {{ display: none; }}
.tabnote {{ color: var(--muted); font-size: .85rem; margin: .8rem 0 1rem 0; max-width: 75ch; }}

/* Suggestions: a grid of product cards */
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
        gap: 1rem; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px;
        overflow: hidden; display: flex; flex-direction: column; }}
.card .shot {{ height: 170px; border-radius: 0; border-bottom: 1px solid var(--line); }}
.sticker {{
  position: absolute; top: 10px; right: 10px; z-index: 2; width: 66px; height: 66px;
  border-radius: 50%; background: var(--save); color: #FFFFFF; display: flex;
  flex-direction: column; align-items: center; justify-content: center;
  text-align: center; transform: rotate(-12deg);
  font-weight: 900; font-stretch: 68%; font-size: 1.12rem; line-height: .95;
  box-shadow: 0 2px 6px rgba(15,122,61,.35);
}}
.sticker small {{ display: block; font-size: .55rem; font-weight: 700; font-stretch: 90%;
                 letter-spacing: .02em; }}
.sticker.eco {{ background: #1E8F4E; font-size: 1.6rem; }}
.card .body {{ padding: .85rem 1rem 1rem 1rem; display: flex; flex-direction: column;
              gap: .45rem; flex: 1; }}
.match {{ display: flex; align-items: center; gap: .5rem; font-size: .75rem; color: var(--muted); }}
.match b {{ color: var(--ink); font-size: .95rem; font-weight: 800; font-stretch: 80%; }}
.match .bar {{ flex: 1; height: 4px; background: var(--line); border-radius: 2px; overflow: hidden; }}
.match .bar i {{ display: block; height: 4px; background: var(--ink); }}
.card .name {{ font-weight: 700; font-size: 1rem; line-height: 1.25; letter-spacing: -.01em; }}
.card .meta {{ color: var(--muted); font-size: .78rem; }}
.own {{ display: inline-block; font-size: .66rem; font-weight: 700; border-radius: 999px;
       padding: .08rem .45rem; background: #F1F2EE; color: var(--ink); margin-left: .3rem;
       vertical-align: 1px; }}
.card .foot {{ margin-top: auto; display: flex; justify-content: space-between;
              align-items: flex-end; gap: .5rem; padding-top: .4rem;
              border-top: 1px dashed var(--line); }}
.card .price .big {{ font-size: 1.7rem; font-weight: 900; font-stretch: 70%; line-height: 1;
                    font-variant-numeric: tabular-nums; }}
.card .price .kg {{ font-size: .75rem; color: var(--muted); font-variant-numeric: tabular-nums; }}
.card .price .nil {{ font-size: .85rem; color: var(--muted); }}
.card .where {{ font-size: .7rem; color: var(--muted); text-align: right; }}

/* Score strips */
.scores {{ display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; }}
.nutri {{ display: inline-flex; align-items: center; gap: 1px; }}
.nutri .lab {{ font-size: .6rem; font-weight: 700; color: var(--muted); margin-right: .25rem; }}
.nutri i {{ font-style: normal; width: 15px; height: 17px; display: grid; place-items: center;
           font-size: .62rem; font-weight: 800; color: rgba(255,255,255,.9); opacity: .38; }}
.nutri i:first-of-type {{ border-radius: 4px 0 0 4px; }}
.nutri i:last-of-type {{ border-radius: 0 4px 4px 0; }}
.nutri i.on {{ opacity: 1; width: 21px; height: 23px; font-size: .8rem; border-radius: 5px;
              color: #FFFFFF; box-shadow: 0 0 0 2px #FFFFFF; z-index: 1; }}
.eco {{ display: inline-flex; align-items: center; gap: .3rem; font-size: .68rem; font-weight: 800;
       color: #FFFFFF; border-radius: 999px; padding: .18rem .55rem .18rem .45rem; }}
/* An estimated grade: our model's guess, never dressed as the official one */
.eco.est {{ background: #FFFFFF !important; border: 2px dashed currentColor;
           padding: .08rem .5rem .08rem .4rem; }}
.eco.est small {{ font-weight: 600; opacity: .85; }}

/* Your list: real shelf prices, one pack each */
.listing {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px;
           padding: .2rem 1rem; }}
.listing .li {{ display: flex; justify-content: space-between; gap: 1rem; padding: .6rem 0;
               border-bottom: 1px dashed var(--line); font-size: .92rem; }}
.listing .li:last-child {{ border-bottom: 0; }}
.listing .li .p {{ font-weight: 800; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.listing .li .p.nil {{ color: var(--muted); font-weight: 600; }}
.listing .sum {{ display: flex; justify-content: space-between; gap: 1rem; padding: .7rem 0 .5rem 0;
                font-weight: 800; border-top: 2px solid var(--ink); margin-top: .2rem; }}
.listing .sum small {{ color: var(--muted); font-weight: 500; }}
.listing .li .what {{ display: flex; flex-direction: column; gap: .15rem; }}
.listing .li .swapline {{ font-size: .82rem; color: var(--save); font-weight: 700; }}
.listing .li .swapline.none {{ color: var(--muted); font-weight: 500; }}
.listing .li .p s {{ color: var(--muted); font-weight: 500; margin-right: .35rem; }}
.listing .sum.save {{ border-top: 0; margin-top: 0; padding-top: .1rem; color: var(--save); }}

/* Where the prices come from */
.chains {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: .7rem; }}
.chain {{ background: var(--card); border: 1px solid var(--line); border-radius: 12px;
         padding: .85rem 1rem; display: flex; flex-direction: column; gap: .15rem; }}
.chain .wm {{ display: flex; align-items: center; gap: .45rem; font-weight: 900;
             font-stretch: 72%; font-size: 1.05rem; }}
.chain .dot {{ width: 11px; height: 11px; border-radius: 50%; flex: none; }}
.chain .n {{ font-size: 1.55rem; font-weight: 900; font-stretch: 70%;
            font-variant-numeric: tabular-nums; line-height: 1.1; margin-top: .3rem; }}
.chain .t {{ font-size: .74rem; color: var(--muted); line-height: 1.35; }}
.chain.pending {{ border-style: dashed; background: transparent; }}
.chain.pending .n {{ font-size: .95rem; font-weight: 700; font-stretch: 100%; color: var(--muted); }}

.note {{ color: var(--muted); font-size: .78rem; line-height: 1.55;
        border-top: 1px solid var(--line); padding-top: 1rem; margin-top: 2.4rem; max-width: 80ch; }}

section[data-testid="stSidebar"] {{ background: var(--card); border-right: 1px solid var(--line); }}

@media (max-width: 760px) {{
  .yours {{ grid-template-columns: 84px minmax(0, 1fr); }}
  .yours .shot {{ width: 84px; height: 84px; }}
  .pricetag {{ grid-column: 1 / -1; }}
  .steps {{ grid-template-columns: 1fr; }}
  .chains {{ grid-template-columns: 1fr 1fr; }}
}}
@media (prefers-reduced-motion: reduce) {{
  * {{ animation: none !important; transition: none !important; }}
}}
</style>
"""


def icon_layer(emoji):
    """An emoji as an image layer, so it can sit under the photo."""
    from urllib.parse import quote
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
           f"<text x='32' y='46' font-size='40' text-anchor='middle' opacity='.5'>{emoji}</text></svg>")
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


def hi_res(url):
    """The full-size photo, for the big views. Open Food Facts: the full front
    photo instead of the 400 px one. Mercadona: its image server resizes on
    request, so ask for 1200 px instead of the 300 px thumbnail."""
    url = str(url or '')
    if '.400.jpg' in url:
        return url.replace('.400.jpg', '.full.jpg')
    if 'imgix.net' in url:
        return url.replace('h=300&w=300', 'h=1200&w=1200')
    return url


def grid_res(url):
    """The photo for a card in a grid: Mercadona's at 600 px, sharp on any screen."""
    url = str(url or '')
    return url.replace('h=300&w=300', 'h=600&w=600') if 'imgix.net' in url else url


def euros(value):
    """1.79 -> '1,79 €', the way a Spanish shelf label writes it."""
    return f'{value:,.2f} €'.replace(',', '~').replace('.', ',').replace('~', '.')


def nutri_strip(grade):
    grade = str(grade or '').lower()
    if grade not in NUTRI:
        return ''
    cells = ''.join(f'<i class="{"on" if g == grade else ""}" style="background:{c}">'
                    f'{g.upper()}</i>' for g, c in NUTRI.items())
    return f'<span class="nutri" title="Nutri-Score {grade.upper()}"><span class="lab">NUTRI</span>{cells}</span>'


def grade_badge(grade):
    """The single letter a scanner shows, in the Nutri-Score colour."""
    grade = str(grade or '').lower()
    if grade in NUTRI:
        return f'<span class="gbadge" style="background:{NUTRI[grade]}">{grade.upper()}</span>'
    return '<span class="gbadge" style="background:#B9C0B9">&ndash;</span>'


ECO_ORDER = ['a-plus', 'a', 'b', 'c', 'd', 'e', 'f']


def eco_chip(grade, confidence=None):
    """Open Food Facts' Eco-Score, or, with a confidence, our model's estimate.

    An estimate is drawn hollow and says "est." and how sure the model is, so it
    can never be mistaken for the official grade.
    """
    grade = str(grade or '').lower()
    if grade not in ECO:
        return ''
    label = 'A+' if grade == 'a-plus' else grade.upper()
    if confidence is not None:
        return (f'<span class="eco est" style="color:{ECO[grade]}" '
                f'title="Estimated by our model, {confidence:.0%} sure. Not an official Eco-Score.">'
                f'&#127807; Eco {label} <small>est. {confidence:.0%}</small></span>')
    return (f'<span class="eco" style="background:{ECO[grade]}" title="Eco-Score {label}">'
            f'&#127807; Eco {label}</span>')


AISLE_ICONS = {
    'Postres y yogures': '🥛', 'Huevos, leche y mantequilla': '🥚', 'Charcutería y quesos': '🧀',
    'Panadería y pastelería': '🥖', 'Cereales y galletas': '🥣', 'Azúcar, caramelos y chocolate': '🍫',
    'Aceite, especias y salsas': '🫒', 'Arroz, legumbres y pasta': '🍝',
    'Conservas, caldos y cremas': '🥫', 'Congelados': '🧊', 'Agua y refrescos': '🥤',
    'Zumos': '🧃', 'Cacao, café e infusiones': '☕', 'Aperitivos': '🥨', 'Bodega': '🍷',
    'Carne': '🥩', 'Marisco y pescado': '🐟', 'Fruta y verdura': '🥦',
    'Pizzas y platos preparados': '🍕', 'Bebé': '🍼',
}
