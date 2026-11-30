"""How the supermarket page looks.

The references are the things a Spanish shopper already reads without
thinking:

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

  Scanner apps like Yuka, which put the alternative's photo first: you
  recognise a product by its pack before you read its name.

One typeface, Archivo, in two widths: condensed and heavy for prices and
headlines, like the figures on a shelf tag, normal for everything else.
"""

FONT = ('https://fonts.googleapis.com/css2?'
        'family=Archivo:wdth,wght@62..125,400..900&display=swap')

NUTRI = {'a': '#038141', 'b': '#85BB2F', 'c': '#FECB02', 'd': '#EE8100', 'e': '#E63E11'}
ECO = {'a-plus': '#1E8F4E', 'a': '#2E9E5B', 'b': '#60AC0E', 'c': '#EEAE0E',
       'd': '#FF6F1E', 'e': '#DF1F1F', 'f': '#B0161C'}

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
p.facts {{ color: var(--muted); font-size: .8rem; margin: 0 0 1.6rem 0; }}
p.facts b {{ color: var(--ink); font-weight: 600; }}

/* Your product: a shelf label */
.yours {{
  display: grid; grid-template-columns: 120px minmax(0, 1fr) 190px; gap: 1.4rem;
  align-items: center; background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; padding: 1.2rem 1.2rem 1.2rem 1.2rem; margin: .6rem 0 1.4rem 0;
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
.card .more {{ font-size: .75rem; color: var(--muted); }}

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

.note {{ color: var(--muted); font-size: .78rem; line-height: 1.55;
        border-top: 1px solid var(--line); padding-top: 1rem; margin-top: 2.4rem; max-width: 80ch; }}

section[data-testid="stSidebar"] {{ background: var(--card); border-right: 1px solid var(--line); }}

@media (max-width: 760px) {{
  .yours {{ grid-template-columns: 84px minmax(0, 1fr); }}
  .yours .shot {{ width: 84px; height: 84px; }}
  .pricetag {{ grid-column: 1 / -1; }}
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


ECO_ORDER = ['a-plus', 'a', 'b', 'c', 'd', 'e', 'f']


def eco_chip(grade):
    grade = str(grade or '').lower()
    if grade not in ECO:
        return ''
    label = 'A+' if grade == 'a-plus' else grade.upper()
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
