"""Butterfly Atlas - Image Classification Studio (Streamlit).
Run:  pip install -r requirements.txt  &&  streamlit run app.py
Works with real data (data/splits.csv + data/raw/train/*.jpg) or in showcase mode."""
import io, math, random, hashlib, sys, base64
from urllib.parse import quote
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

st.set_page_config(page_title="Butterfly Atlas", page_icon="🦋", layout="wide", initial_sidebar_state="expanded")

PALETTES = {
    "Aurora":           dict(a="#ff4fd8", b="#29e7ff", c="#ffd166", bg=("#12052e", "#2a0a5e", "#0b3a5e", "#4a0e5c")),
    "Sunset Garden":    dict(a="#ff7b54", b="#ffb26b", c="#ffe66d", bg=("#2b0a1f", "#5a1233", "#7a2a10", "#3d0f3d")),
    "Deep Ocean":       dict(a="#00e5ff", b="#7c4dff", c="#64ffda", bg=("#021b3a", "#05386b", "#0a1f5c", "#04364a")),
    "Enchanted Forest": dict(a="#7dffb2", b="#e0ff6b", c="#ff9de6", bg=("#041f1a", "#0b3d2e", "#16301f", "#26104a")),
}
SNAP = dict(total=6499, classes=75, train=4549, val=974, test=976)
TOP5 = {"MOURNING CLOAK": 131, "SLEEPY ORANGE": 107, "ATALA": 100, "BROWN SIPROETA": 99, "BANDED ORANGE HELICONIAN": 97}
BOT5 = {"AMERICAN SNOOT": 74, "MALACHITE": 73, "GOLD BANDED": 73, "CRIMSON PATCH": 72, "WOOD SATYR": 71}
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
SPLITS = ["train", "val", "test"]
st.session_state.setdefault("burst", 1)  # first visit = surprise swarm


def auto_root():
    here = Path(__file__).resolve().parent
    for c in [Path.cwd(), here, *here.parents[:3]]:
        if (c / "data" / "splits.csv").exists() or (c / "data" / "raw" / "train").is_dir() or (c / "data" / "raw" / "Training_set.csv").exists(): return c
    return here

# ───────────────────────── sidebar (controls) ─────────────────────────
with st.sidebar:
    st.markdown("## 🦋 Control Room")
    theme = st.selectbox("Colour theme", list(PALETTES))
    n_bf = st.slider("Flying butterflies", 0, 30, 18)
    sparks = st.toggle("Sparkles & glow orbs", True)
    calm = st.toggle("Reduce motion", False)
    swarm = st.slider("Swarm size", 20, 120, 60)
    if st.button("🦋 Release the swarm!"): st.session_state.burst += 1
    st.divider()
    st.markdown("### Data source")
    root = Path(st.text_input("Project folder", value=str(auto_root()))).expanduser()
    up = st.file_uploader("…or upload splits.csv", type="csv")
P = PALETTES[theme]
with st.sidebar:
    img_override = st.text_input("Images folder (optional: the folder that contains train/)", value="")


def find_raw(r):
    for c in (r / "data" / "raw", r / "raw", r / "data", r):
        if (c / "train").is_dir(): return c
    return r / "data" / "raw"


RAW = Path(img_override).expanduser() if img_override.strip() else find_raw(root)


@st.cache_data(show_spinner=False)
def _read(src, key):
    d = pd.read_csv(io.BytesIO(src) if isinstance(src, bytes) else src)
    return d if {"path", "label", "split"} <= set(d.columns) else None


def load_df():
    if up is not None:
        return _read(up.getvalue(), up.name)
    for f in (root / "data" / "splits.csv", root / "splits.csv"):
        if f.exists(): return _read(str(f), f.stat().st_mtime)
    for f in (root / "data" / "raw" / "Training_set.csv", root / "Training_set.csv", root / "data" / "Training_set.csv"):
        if f.exists():
            d = pd.read_csv(f); d["path"] = "train/" + d["filename"]; d["split"] = "train"
            return d[["path", "label", "split"]]
    return None


df = load_df()
live = df is not None
have_imgs = (RAW / "train").is_dir()
real = live and have_imgs
with st.sidebar:
    st.markdown(f"<div class='pill {'ok' if live else 'warn'}'>{'● Live data · ' + format(len(df), ',') + ' rows' if live else '◌ Showcase mode · notebook snapshot'}</div>", unsafe_allow_html=True)
    if live and not have_imgs:
        st.caption("splits.csv loaded, but data/raw/train was not found, so image previews use demo art.")
    st.caption("Tip: point to the Butterfly project folder to unlock all 75 species, the gallery and the live integrity scan.")

# ───────────────────────── styling + animation ─────────────────────────
STY = {  # name: (light, deep, edge, vein width)
    "monarch": ("#ff9a1f", "#e2520b", "#1a0d08", 2.6), "morpho": ("#59c6ff", "#1c5bff", "#06122e", 1.6),
    "swallow": ("#ffe566", "#f0b400", "#1a1405", 2.8), "orchid": ("#ff9be6", "#8a5cff", "#210a36", 1.6),
    "emerald": ("#9dffc0", "#1fb36a", "#052a1a", 1.8), "pearl": ("#ffffff", "#bcd3ff", "#1d2744", 1.4)}
FW = "M118,52C100,20 62,2 16,8C6,10 3,19 9,29C22,52 40,66 62,72C86,77 108,71 118,64Z"
HW = "M118,66C104,70 84,78 66,90C46,104 40,124 56,132C74,140 100,128 114,104C118,94 120,80 118,66Z"


def wing_svg(c1, c2, edge, vw):
    fwv = "".join(f"M116,58L{x},{y}" for x, y in ((22, 12), (12, 26), (28, 48), (50, 64)))
    hwv = "".join(f"M116,74L{x},{y}" for x, y in ((60, 128), (78, 112), (52, 102)))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="1.9" fill="#fff" fill-opacity=".9"/>' for x, y in ((20, 12), (11, 22), (10, 31), (17, 43), (30, 56), (52, 130), (70, 134), (88, 124), (103, 109)))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 140"><defs><radialGradient id="g" cx="1" cy=".4" r="1.05"><stop offset="0" stop-color="{c2}"/><stop offset=".6" stop-color="{c1}"/><stop offset="1" stop-color="{c1}"/></radialGradient></defs>'
            f'<path d="{HW}" fill="url(#g)" stroke="{edge}" stroke-width="4" stroke-linejoin="round"/><path d="{FW}" fill="url(#g)" stroke="{edge}" stroke-width="4" stroke-linejoin="round"/>'
            f'<path d="{fwv}{hwv}" stroke="{edge}" stroke-width="{vw}" fill="none" stroke-linecap="round" opacity=".8"/>{dots}'
            '<path d="M108,50C90,26 62,12 30,14" stroke="#fff" stroke-opacity=".35" stroke-width="3" fill="none" stroke-linecap="round"/></svg>')


BODY_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 90"><defs><linearGradient id="b" x1="0" x2="1"><stop offset="0" stop-color="#2a2530"/><stop offset=".5" stop-color="#6b5b6e"/><stop offset="1" stop-color="#1a1520"/></linearGradient></defs>'
            '<path d="M9,10C7,6 4,3 2,0M11,10C13,6 16,3 18,0" stroke="#1a1520" stroke-width=".9" fill="none"/><circle cx="2" cy="0.8" r="1.1" fill="#1a1520"/><circle cx="18" cy="0.8" r="1.1" fill="#1a1520"/>'
            '<circle cx="10" cy="13" r="4.2" fill="url(#b)"/><ellipse cx="10" cy="28" rx="5.4" ry="10" fill="url(#b)"/><ellipse cx="10" cy="58" rx="3.8" ry="29" fill="url(#b)"/></svg>')


def _uri(svg): return 'url("data:image/svg+xml;utf8,' + quote(svg) + '")'


WING_CSS = "<style>" + "".join(f".wg.{k}{{background-image:{_uri(wing_svg(*v))}}}" for k, v in STY.items()) + f".bdy{{background-image:{_uri(BODY_SVG)}}}" + "</style>"
BURST_CSS = "<style>" + "".join(
    f"@keyframes {n}{{0%{{transform:translate(calc(var(--x0)*1vw),calc(var(--y0)*1vh)) rotate(var(--h1)) scale(.1);opacity:0}}7%{{opacity:1}}"
    f"32%{{transform:translate(calc(var(--x1)*1vw),calc(var(--y1)*1vh)) rotate(var(--h1)) scale(1)}}"
    f"66%{{transform:translate(calc(var(--x2)*1vw),calc(var(--y2)*1vh)) rotate(var(--h2)) scale(1)}}"
    f"100%{{transform:translate(calc(var(--x3)*1vw),calc(var(--y3)*1vh)) rotate(var(--h3)) scale(1);opacity:0}}}}" for n in ("burstA", "burstB")) + "</style>"

STYLE = """<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&family=Playfair+Display:wght@700;900&display=swap');
html,body,.stApp{font-family:'Poppins',sans-serif}
.stApp{background:linear-gradient(125deg,var(--bg1),var(--bg2),var(--bg3),var(--bg4));background-size:400% 400%;animation:bgshift 26s ease infinite;color:#f6edff}
@keyframes bgshift{0%{background-position:0 50%}50%{background-position:100% 50%}100%{background-position:0 50%}}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:rgba(255,255,255,.06)!important;backdrop-filter:blur(18px);border-right:1px solid rgba(255,255,255,.15)}
.block-container{padding-top:1.2rem;max-width:1400px;position:relative;z-index:2}
h1,h2,h3{font-family:'Playfair Display',serif!important;letter-spacing:.4px}
h3{background:linear-gradient(90deg,var(--a),var(--b));-webkit-background-clip:text;background-clip:text;color:transparent!important;display:inline-block}
.glass{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.18);border-radius:22px;padding:1.1rem 1.4rem;backdrop-filter:blur(14px);box-shadow:0 8px 40px rgba(0,0,0,.35);transition:.35s;margin-bottom:.8rem}
.glass:hover{border-color:var(--a);box-shadow:0 0 28px color-mix(in srgb,var(--a) 45%,transparent)}
.hero{display:flex;align-items:center;gap:2rem;padding:1.6rem 2rem}
.hbf{width:170px;height:130px;display:flex;align-items:center;justify-content:center;flex:none}
.title{font-family:'Playfair Display',serif;font-size:3.6rem;font-weight:900;line-height:1.1;background:linear-gradient(90deg,var(--a),var(--b),var(--c),var(--a));background-size:300% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 7s linear infinite}
@keyframes shine{to{background-position:300% 0}}
.sub{font-size:1.1rem;opacity:.9;margin:.3rem 0 .8rem;animation:fadein 1.4s both}
@keyframes fadein{from{opacity:0;transform:translateY(10px)}to{opacity:.9;transform:none}}
.chip{display:inline-block;margin:3px 6px 3px 0;padding:4px 14px;border-radius:99px;border:1px solid var(--b);color:var(--b);font-size:.82rem;background:rgba(255,255,255,.05)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:.4rem 0 1rem}
.kpi{text-align:center;animation:pop .9s cubic-bezier(.2,1.4,.4,1) both}
.kpi .n{font-size:2.3rem;font-weight:800;color:var(--a);text-shadow:0 0 18px var(--a)}
.kpi .l{opacity:.8;font-size:.82rem}
@keyframes pop{from{opacity:0;transform:scale(.6) translateY(20px)}to{opacity:1;transform:none}}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.step{text-align:center;position:relative}.step .ic{font-size:2rem;display:block;animation:bob 3s ease-in-out infinite alternate}
.step b{color:var(--c)}.step small{opacity:.8}
.pill{display:inline-block;padding:4px 14px;border-radius:99px;font-size:.8rem;margin:4px 0}
.pill.ok{background:rgba(80,255,170,.14);border:1px solid #5dffb0;color:#5dffb0;animation:pulse 2.4s infinite}
.pill.warn{background:rgba(255,209,102,.14);border:1px solid #ffd166;color:#ffd166}
@keyframes pulse{50%{box-shadow:0 0 14px #5dffb0}}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:rgba(255,255,255,.06);padding:6px;border-radius:99px;flex-wrap:wrap}
.stTabs button[role="tab"]{border-radius:99px;padding:8px 18px;color:#fff;transition:.3s}
.stTabs button[role="tab"][aria-selected="true"]{background:linear-gradient(90deg,var(--a),var(--b));color:#10042a!important;font-weight:700;box-shadow:0 0 18px var(--a)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stButton>button,.stDownloadButton>button{border-radius:99px;background:linear-gradient(90deg,var(--a),var(--b));color:#10042a;font-weight:700;border:0;padding:.5rem 1.4rem;transition:.3s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:scale(1.06);box-shadow:0 0 22px var(--a);color:#10042a}
[data-testid="stImage"] img{border-radius:16px;box-shadow:0 6px 24px rgba(0,0,0,.5);transition:.35s}
[data-testid="stImage"] img:hover{transform:scale(1.07) rotate(-1deg);box-shadow:0 0 26px var(--b)}
[data-testid="stMetricValue"]{color:var(--a)}
/* butterflies */
.bf{position:fixed;left:0;top:0;pointer-events:none;z-index:9999;animation-iteration-count:infinite;animation-timing-function:ease-in-out}
.bf2{position:fixed;left:0;top:0;pointer-events:none;z-index:10000;animation-iteration-count:1;animation-fill-mode:both;animation-timing-function:cubic-bezier(.25,.6,.35,1)}
.bt2{position:relative;width:0;height:62px;perspective:260px;animation:bob2 2.2s ease-in-out infinite alternate}
.wl,.wr{position:absolute;top:0;width:54px;height:63px;animation:flapl var(--fd) ease-in-out infinite}
.wl{right:2px;transform-origin:100% 40%}
.wr{left:2px;transform-origin:0 40%;animation-name:flapr}
.wg{display:block;width:100%;height:100%;background-size:100% 100%;background-repeat:no-repeat}
.wg.m{transform:scaleX(-1)}
.bdy{position:absolute;left:-5px;top:10px;width:10px;height:45px;background-size:100% 100%;background-repeat:no-repeat}
@keyframes flapl{0%{transform:rotateY(0deg)}7%{transform:rotateY(66deg)}14%{transform:rotateY(0deg)}21%{transform:rotateY(66deg)}28%{transform:rotateY(0deg)}35%{transform:rotateY(62deg)}42%{transform:rotateY(8deg)}55%{transform:rotateY(22deg)}85%{transform:rotateY(16deg)}100%{transform:rotateY(0deg)}}
@keyframes flapr{0%{transform:rotateY(-0deg)}7%{transform:rotateY(-66deg)}14%{transform:rotateY(-0deg)}21%{transform:rotateY(-66deg)}28%{transform:rotateY(-0deg)}35%{transform:rotateY(-62deg)}42%{transform:rotateY(-8deg)}55%{transform:rotateY(-22deg)}85%{transform:rotateY(-16deg)}100%{transform:rotateY(-0deg)}}
@keyframes bob2{from{transform:translate(0,-5px) rotate(-5deg)}to{transform:translate(0,5px) rotate(5deg)}}
@keyframes p1{0%{transform:translate(-8vw,75vh) rotate(70deg)}25%{transform:translate(28vw,28vh) rotate(110deg)}50%{transform:translate(52vw,65vh) rotate(60deg)}75%{transform:translate(80vw,22vh) rotate(100deg)}100%{transform:translate(112vw,55vh) rotate(80deg)}}
@keyframes p2{0%{transform:translate(112vw,20vh) rotate(-80deg)}30%{transform:translate(70vw,60vh) rotate(-110deg)}60%{transform:translate(35vw,25vh) rotate(-60deg)}100%{transform:translate(-10vw,70vh) rotate(-95deg)}}
@keyframes p3{0%{transform:translate(10vw,112vh) rotate(5deg)}30%{transform:translate(30vw,60vh) rotate(25deg)}55%{transform:translate(15vw,30vh) rotate(-15deg)}80%{transform:translate(55vw,8vh) rotate(30deg)}100%{transform:translate(70vw,-14vh) rotate(10deg)}}
@keyframes p4{0%{transform:translate(90vw,-12vh) rotate(175deg)}30%{transform:translate(75vw,35vh) rotate(150deg)}60%{transform:translate(88vw,70vh) rotate(190deg)}100%{transform:translate(60vw,114vh) rotate(170deg)}}
.hbf{width:230px!important;height:170px!important}
.marq{overflow:hidden;border-radius:22px;margin:.2rem 0 1rem;padding:10px 0;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.12)}
.track{display:flex;gap:18px;width:max-content;animation:scrollx 70s linear infinite}
.marq:hover .track{animation-play-state:paused}
@keyframes scrollx{to{transform:translateX(-50%)}}
.pol{background:#fff;padding:7px 7px 3px;border-radius:5px;transform:rotate(var(--r));box-shadow:0 8px 22px rgba(0,0,0,.5);transition:.35s;flex:none}
.pol:hover{transform:rotate(0) scale(1.14);z-index:5}
.pol img{width:128px;height:128px;object-fit:cover;display:block;border-radius:3px}
.pol span{display:block;color:#241633;font-size:.66rem;text-align:center;font-weight:600;padding:4px 0 2px}
.ring{width:120px;height:120px;border-radius:50%;flex:none;background:conic-gradient(var(--a) calc(var(--p)*1%),rgba(255,255,255,.13) 0);display:grid;place-items:center;position:relative;box-shadow:0 0 28px color-mix(in srgb,var(--a) 50%,transparent)}
.ring:before{content:'';position:absolute;inset:11px;border-radius:50%;background:#1a0b3d}
.ring b{position:relative;font-size:1.6rem}
.sp{position:fixed;bottom:-20px;border-radius:50%;pointer-events:none;z-index:1;background:var(--c);box-shadow:0 0 10px var(--c);opacity:0;animation:sparkup linear infinite}
@keyframes sparkup{0%{transform:translateY(0) scale(.5);opacity:0}10%{opacity:.9}100%{transform:translateY(-110vh) translateX(50px) scale(1.3);opacity:0}}
.orb{position:fixed;border-radius:50%;filter:blur(70px);opacity:.33;pointer-events:none;z-index:0;animation:drift 22s ease-in-out infinite alternate}
@keyframes drift{from{transform:translate(0,0) scale(1)}to{transform:translate(12vw,-10vh) scale(1.4)}}
@media (prefers-reduced-motion:reduce){.bf,.sp,.orb{display:none}}
@media (max-width:760px){.hero{flex-direction:column}.title{font-size:2.4rem}}
</style>"""
st.markdown(STYLE + WING_CSS + BURST_CSS + f"<style>:root{{--a:{P['a']};--b:{P['b']};--c:{P['c']};--bg1:{P['bg'][0]};--bg2:{P['bg'][1]};--bg3:{P['bg'][2]};--bg4:{P['bg'][3]}}}</style>", unsafe_allow_html=True)


def bfly(sty, fd=2.2):
    return f'<div class="bt2" style="--fd:{fd:.2f}s"><div class="wl"><i class="wg {sty}"></i></div><div class="wr"><i class="wg {sty} m"></i></div><i class="bdy"></i></div>'


rnd = random.Random(11)
if not calm:
    h = []
    for i in range(n_bf):
        dur = rnd.uniform(26, 56)
        h.append(f'<div class="bf" style="animation-name:p{rnd.randint(1, 4)};animation-duration:{dur:.1f}s;animation-delay:-{rnd.uniform(0, dur):.1f}s"><div style="transform:scale({rnd.uniform(.55, 1.2):.2f})">{bfly(rnd.choice(list(STY)), rnd.uniform(1.6, 3.2))}</div></div>')
    if sparks:
        for _ in range(26):
            s_ = rnd.uniform(3, 8)
            h.append(f'<i class="sp" style="left:{rnd.uniform(0, 100):.0f}vw;width:{s_:.1f}px;height:{s_:.1f}px;animation-duration:{rnd.uniform(9, 22):.1f}s;animation-delay:-{rnd.uniform(0, 20):.1f}s"></i>')
        for k, c in enumerate((P["a"], P["b"], P["c"])):
            h.append(f'<i class="orb" style="left:{[5, 60, 30][k]}vw;top:{[10, 50, 75][k]}vh;width:{[340, 420, 300][k]}px;height:{[340, 420, 300][k]}px;background:{c};animation-delay:-{k * 6}s"></i>')
    st.markdown("".join(h), unsafe_allow_html=True)
swarm_slot = st.empty()  # filled at the very end so a button press shows the burst immediately


def swarm_html(n, count):
    r = random.Random(n * 7919); out = []
    for _ in range(count):
        a = r.uniform(0, 2 * math.pi); x, y = 50 + r.uniform(-4, 4), 62 + r.uniform(-4, 4)
        pts = [(x, y)]
        for rad in (r.uniform(14, 26), r.uniform(34, 50), r.uniform(70, 100)):
            a += r.uniform(-.7, .7); pts.append((x + rad * math.cos(a), y + rad * math.sin(a) * .9 - rad * .18))
        hs, prev = [], 0.0
        for k in range(3):
            hd = math.degrees(math.atan2(pts[k + 1][0] - pts[k][0], -(pts[k + 1][1] - pts[k][1])))
            while hd - prev > 180: hd -= 360
            while hd - prev < -180: hd += 360
            hs.append(hd); prev = hd
        v = "".join(f"--x{k}:{pts[k][0]:.1f};--y{k}:{pts[k][1]:.1f};" for k in range(4)) + "".join(f"--h{k + 1}:{hs[k]:.0f}deg;" for k in range(3))
        nm = "burstA" if n % 2 else "burstB"
        out.append(f'<div class="bf2" style="{v}animation-name:{nm};animation-duration:{r.uniform(8, 14):.1f}s;animation-delay:{r.uniform(0, .8):.2f}s"><div style="transform:scale({r.uniform(.7, 1.5):.2f})">{bfly(r.choice(list(STY)), r.uniform(1.2, 2.2))}</div></div>')
    return "".join(out)


# ───────────────────────── helpers ─────────────────────────
def show(fig):
    try: st.plotly_chart(fig, width="stretch")
    except TypeError: st.plotly_chart(fig, use_container_width=True)


def style(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.03)", height=h,
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(family="Poppins", color="#f6edff"),
                      colorway=[P["a"], P["b"], P["c"], "#ff9de6", "#6bffb8"])
    return fig


def kpis(items):
    st.markdown('<div class="kpis">' + "".join(f'<div class="glass kpi" style="animation-delay:{i * .12:.2f}s"><div class="n">{v}</div><div class="l">{l}</div></div>' for i, (v, l) in enumerate(items)) + "</div>", unsafe_allow_html=True)


def glass(html): st.markdown(f'<div class="glass">{html}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def thumb_b64(path_s):
    im = Image.open(path_s).convert("RGB"); im.thumbnail((150, 150)); b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    return base64.b64encode(b.getvalue()).decode()


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(root_s, ck_s, mtime):
    try:
        if root_s not in sys.path: sys.path.insert(0, root_s)
        from src.inference import Predictor
        return Predictor(ck_s), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def gradcam(pred, img):
    import torch, torch.nn.functional as F
    store = {}

    def fwd(m, i, o):
        store["a"] = o.detach(); o.register_hook(lambda g: store.__setitem__("g", g.detach()))
    hk = pred.target_layer.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            pred.model.zero_grad(); out = pred.model(pred.preprocess(img)); out[0, int(out.argmax(1))].backward()
    finally:
        hk.remove()
    a, g = store["a"][0], store["g"][0]
    cam = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0)); cam = cam / (cam.max() + 1e-8)
    v = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    heat = np.stack([np.clip(1.5 - abs(4 * v - 3), 0, 1), np.clip(1.5 - abs(4 * v - 2), 0, 1), np.clip(1.5 - abs(4 * v - 1), 0, 1)], -1)
    base = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255
    return Image.fromarray((heat * 255).astype(np.uint8)), Image.fromarray(((.55 * base + .45 * heat) * 255).astype(np.uint8))


def load_img(rel): return Image.open(RAW / rel).convert("RGB")


def train_aug(img, c, rng):
    img = img.resize((224, 224))
    if rng.random() < c["flip"]: img = ImageOps.mirror(img)
    img = img.rotate(rng.uniform(-c["rot"], c["rot"]), resample=Image.BICUBIC)
    for E, k in ((ImageEnhance.Brightness, "bri"), (ImageEnhance.Contrast, "con"), (ImageEnhance.Color, "sat")):
        img = E(img).enhance(rng.uniform(1 - c[k], 1 + c[k]))
    return img


def sheet(tiles, cols=3):
    w = 224; rows = math.ceil(len(tiles) / cols)
    im = Image.new("RGB", (cols * w, rows * (w + 28)), (18, 8, 40)); d = ImageDraw.Draw(im)
    for i, (n, t) in enumerate(tiles):
        r, c = divmod(i, cols); im.paste(t.resize((w, w)), (c * w, r * (w + 28) + 28)); d.text((c * w + 8, r * (w + 28) + 8), n, fill=(255, 255, 255))
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


# ───────────────────────── hero ─────────────────────────
total = len(df) if live else SNAP["total"]; ncls = df.label.nunique() if live else SNAP["classes"]
sp = {s: int((df.split == s).sum()) if live else SNAP[s] for s in SPLITS}
st.markdown(f'<div class="glass hero"><div class="hbf"><div style="transform:scale(2.3)">{bfly("monarch", 2.0)}</div></div><div><div class="title">Butterfly Atlas</div>'
            f'<div class="sub">Explore, clean, augment and understand a {ncls}-species butterfly image dataset.</div>'
            f'<span class="chip">{total:,} photographs</span><span class="chip">{ncls} species</span><span class="chip">224 × 224 RGB</span><span class="chip">Stratified 70 / 15 / 15</span><span class="chip">PyTorch ready</span></div></div>', unsafe_allow_html=True)

if real:
    items = []
    for i, r_ in enumerate(df.sample(min(18, len(df)), random_state=5).itertuples()):
        p_ = RAW / r_.path
        if p_.exists(): items.append(f'<div class="pol" style="--r:{(-1) ** i * (2 + i % 4)}deg"><img src="data:image/jpeg;base64,{thumb_b64(str(p_))}"><span>{r_.label.title()}</span></div>')
    if items: st.markdown(f'<div class="marq"><div class="track">{"".join(items * 2)}</div></div>', unsafe_allow_html=True)
else:
    st.error(f"🔌 Real dataset not connected. Looked for photos in: {RAW / 'train'}. Paste your Butterfly project folder (the one containing data/raw/train) in the sidebar.")

T = st.tabs(["🏠 Overview", "📊 Data Explorer", "🖼️ Gallery", "🔮 Predict", "🧪 Augmentation Lab", "🛡️ Data Quality", "⚙️ Pipeline & Code"])

# ───────────────────────── 1 Overview ─────────────────────────
with T[0]:
    kpis([(f"{total:,}", "Images"), (ncls, "Species"), (f"{sp['train']:,}", "Train"), (f"{sp['val']:,}", "Validation"), (f"{sp['test']:,}", "Test"), ("224²", "Pixels per image")])
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.markdown("### Dataset split")
        f = go.Figure(go.Pie(labels=["Train", "Validation", "Test"], values=[sp[s] for s in SPLITS], hole=.6, pull=[.04, .04, .04],
                             marker=dict(colors=[P["a"], P["b"], P["c"]], line=dict(color="#12052e", width=3)), textinfo="label+percent"))
        f.add_annotation(text=f"<b>{total:,}</b><br>images", showarrow=False, font=dict(size=20))
        show(style(f, 380))
    with c2:
        st.markdown("### From raw photos to model-ready tensors")
        steps = [("📥", "Load", "Kaggle butterfly images + labels"), ("🛡️", "Validate", "Missing, corrupted, size and mode checks"),
                 ("🧬", "Deduplicate", "SHA-256 hashing, no cross-split leakage"), ("✂️", "Split", "Stratified train / val / test"),
                 ("🎨", "Augment", "Flip, rotate, colour jitter"), ("🚚", "Load batches", "Seeded PyTorch DataLoaders")]
        st.markdown('<div class="steps">' + "".join(f'<div class="glass step"><span class="ic" style="animation-delay:{i * .3}s">{ic}</span><b>{t}</b><br><small>{d}</small></div>' for i, (ic, t, d) in enumerate(steps)) + "</div>", unsafe_allow_html=True)
        glass("<b>Why it matters:</b> every species has between 71 and 131 photos (imbalance ratio 1.85×), no corrupted files were found, and identical images never cross a split boundary, so validation and test scores can be trusted.")

    if real:
        st.markdown("### 🔦 Species spotlight")
        spp = sorted(df.label.unique()); st.session_state.setdefault("spot", random.choice(spp))
        if st.button("🎲 Another species"): st.session_state.spot = random.choice(spp)
        sub = df[df.label == st.session_state.spot]; st.caption(f"{st.session_state.spot.title()} · {len(sub)} real photos in the dataset")
        cs = st.columns(6)
        for i, r_ in enumerate(sub.sample(min(6, len(sub)), random_state=len(st.session_state.spot)).itertuples()):
            if (RAW / r_.path).exists(): cs[i].image(load_img(r_.path), caption=Path(r_.path).stem)

# ───────────────────────── 2 Explorer ─────────────────────────
with T[1]:
    st.markdown("### Species distribution")
    if live:
        counts = df.label.value_counts()
        m = st.columns(5)
        for col, (l, v) in zip(m, [("Species", len(counts)), ("Mean / species", f"{counts.mean():.1f}"), ("Smallest", counts.min()), ("Largest", counts.max()), ("Imbalance", f"{counts.max() / counts.min():.2f}×")]): col.metric(l, v)
        k1, k2, k3 = st.columns([1.2, 1, 1.4])
        order = k1.radio("Sort", ["Largest first", "Smallest first", "A → Z"], horizontal=True)
        topn = k2.slider("Species shown", 5, len(counts), min(30, len(counts)))
        q = k3.text_input("Search species", placeholder="e.g. MONARCH")
        s = counts[counts.index.str.contains(q, case=False)] if q else counts
        s = s.sort_index() if order == "A → Z" else s.sort_values(ascending=(order == "Smallest first"))
        s = s.head(topn)
        fig = px.bar(x=s.index, y=s.values, color=s.values, color_continuous_scale=[P["b"], P["a"], P["c"]], labels=dict(x="Species", y="Images", color="Images"))
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-60); show(style(fig, 470))
        a, b = st.columns(2)
        with a:
            st.markdown("### Species treemap")
            t = counts.reset_index(); t.columns = ["species", "images"]
            fig = px.treemap(t, path=[px.Constant("Butterflies"), "species"], values="images", color="images", color_continuous_scale=[P["b"], P["a"], P["c"]])
            fig.update_layout(coloraxis_showscale=False); show(style(fig, 460))
        tab = df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
        tab["total"] = tab.sum(axis=1); tab["train share"] = tab["train"] / tab["total"]
        with b:
            st.markdown("### Stratification check")
            fig = px.box(tab[SPLITS].div(tab["total"], axis=0).melt(var_name="split", value_name="share of species"), x="split", y="share of species", color="split", points="all",
                         color_discrete_sequence=[P["a"], P["b"], P["c"]], category_orders={"split": SPLITS})
            fig.update_layout(showlegend=False); show(style(fig, 460))
        st.markdown("### Per-species split table")
        st.dataframe(tab, column_config={"train share": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})
    else:
        st.info("Showcase mode: showing the numbers recorded in the EDA notebook. Set the project folder or upload splits.csv in the sidebar to unlock all 75 species.")
        m = st.columns(5)
        for col, (l, v) in zip(m, [("Species", 75), ("Mean / species", "86.65"), ("Smallest", 71), ("Largest", 131), ("Imbalance", "1.85×")]): col.metric(l, v)
        s = pd.Series({**TOP5, **BOT5}).sort_values(ascending=False)
        fig = px.bar(x=s.index, y=s.values, color=s.values, color_continuous_scale=[P["b"], P["a"], P["c"]], labels=dict(x="Five largest and five smallest species", y="Images"))
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-40); show(style(fig, 450))
        st.markdown("### Per-species share in each split (target 0.70 / 0.15 / 0.15)")
        st.dataframe(pd.DataFrame({"train": [.690, .700, .713], "val": [.138, .150, .158], "test": [.141, .150, .167]}, index=["min", "mean", "max"]))
        st.caption("Smallest species still keep at least 50 train, 11 validation and 10 test images.")

# ───────────────────────── 3 Gallery ─────────────────────────
with T[2]:
    st.markdown("### Butterfly gallery")
    if live and have_imgs:
        g1, g2, g3, g4 = st.columns([1.4, 1.2, 1, .8])
        cls = g1.selectbox("Species", sorted(df.label.unique())); sel = g2.multiselect("Splits", SPLITS, default=["train"])
        n = g3.slider("Photos", 3, 24, 12)
        if g4.button("🎲 Shuffle"): st.session_state.gseed = random.randint(0, 10 ** 6)
        sub = df[(df.label == cls) & df.split.isin(sel or SPLITS)]
        sub = sub.sample(min(n, len(sub)), random_state=st.session_state.get("gseed", 1))
        st.caption(f"{cls.title()} · {(df.label == cls).sum()} photos in the dataset")
        cs = st.columns(6)
        for i, (_, r) in enumerate(sub.iterrows()):
            if (RAW / r.path).exists(): cs[i % 6].image(load_img(r.path), caption=f"{Path(r.path).stem} · {r.split}")
    else:
        st.info(f"No real photos found yet. The app looked for: {RAW / 'train'}\n\nFix: paste the path of your Butterfly project folder (the one that contains data/raw/train) in the sidebar, or use the box below to browse your own butterfly photos right now.")
        ups = st.file_uploader("Drop butterfly photos here", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="gal_up")
        if ups:
            cs = st.columns(6)
            for i, f in enumerate(ups): cs[i % 6].image(Image.open(f).convert("RGB"), caption=Path(f.name).stem)

# ───────────────────────── 3b Predict ─────────────────────────
with T[3]:
    st.markdown("### 🔮 Species predictor")
    mdir = root / "models"; cks = sorted(mdir.glob("*.pt")) if mdir.is_dir() else []
    q1, q2 = st.columns([3, 1])
    ck = q1.text_input("Model checkpoint (.pt)", value=str(cks[0] if cks else mdir / "simple_cnn_best.pt")); topk = q2.slider("Top-K", 1, 10, 5)
    cp = Path(ck).expanduser()
    pred, err = get_predictor(str(root), str(cp), cp.stat().st_mtime if cp.is_file() else 0)
    if pred is None:
        st.error(f"Model not loaded → {err}")
        st.markdown("**Checklist:** `pip install torch torchvision` · save your file as `src/inference.py` (not `inference.py.py`) · keep `src/models/model_factory.py` and an empty `src/__init__.py` · check the checkpoint path above.")
    else:
        for col, (l, v) in zip(st.columns(4), [("Architecture", pred.arch), ("Species", len(pred.class_names)), ("Input size", f"{pred.transform.transforms[0].size[0]}px"), ("Device", str(pred.device))]): col.metric(l, v)
        celebrate = st.toggle("🎉 Butterfly burst on confident predictions", True)
        mode = st.radio("Image source", (["Real dataset photo", "Random real photo"] if real else []) + ["Upload a photo"], horizontal=True)
        img = truth = None
        if mode == "Real dataset photo":
            a1, a2, a3 = st.columns(3)
            sp_ = a1.selectbox("Species", sorted(df.label.unique()), key="pp_sp")
            ss = a2.selectbox("Split", sorted(df.split.unique(), key=lambda x: ["test", "val", "train"].index(x) if x in SPLITS else 9))
            pool = df[(df.label == sp_) & (df.split == ss)]
            if len(pool) == 0: st.warning("No photos for that species in this split.")
            else:
                k = min(a3.slider("Photo #", 1, max(len(pool), 2), 1), len(pool)); r_ = pool.iloc[k - 1]; img, truth = load_img(r_.path), r_.label
        elif mode == "Random real photo":
            if st.button("🎲 Pick a random real photo") or "rp" not in st.session_state:
                d0 = df[df.split == "test"] if (df.split == "test").any() else df; st.session_state.rp = d0.sample(1).iloc[0].to_dict()
            img, truth = load_img(st.session_state.rp["path"]), st.session_state.rp["label"]
        else:
            f = st.file_uploader("Upload a butterfly photo", type=["jpg", "jpeg", "png", "webp"], key="pred_up")
            if f: img = Image.open(f).convert("RGB")
        if img is not None:
            res = pred.predict(img, top_k=topk); top = res[0]; pct = top["probability"] * 100
            ok = None if truth is None else top["label"].upper() == str(truth).upper()
            key = (mode, str(truth), top["label"], round(pct, 1))
            if celebrate and pct >= 60 and st.session_state.get("lastcel") != key: st.session_state.burst += 1; st.session_state.lastcel = key
            L, R = st.columns([1, 1.6])
            L.image(img, caption="Input photo" + (f" · true species: {truth}" if truth else ""))
            badge = "" if ok is None else ('<span class="pill ok">✔ Correct</span>' if ok else f'<span class="pill warn">✘ True species: {truth}</span>')
            low = '<span class="pill warn">Low confidence</span>' if pct < 50 else ""
            R.markdown(f'<div class="glass" style="display:flex;gap:1.4rem;align-items:center"><div class="ring" style="--p:{pct:.0f}"><b>{pct:.0f}%</b></div><div><div style="opacity:.7;font-size:.8rem;letter-spacing:2px">PREDICTED SPECIES</div><div style="font-family:Playfair Display,serif;font-size:2rem;font-weight:900;color:var(--c)">{top["label"].title()}</div>{badge} {low}</div></div>', unsafe_allow_html=True)
            xs = [r_["probability"] * 100 for r_ in res]; ys = [r_["label"].title() for r_ in res]
            fig = px.bar(x=xs[::-1], y=ys[::-1], orientation="h", color=xs[::-1], color_continuous_scale=[P["b"], P["a"], P["c"]], labels=dict(x="Confidence (%)", y=""))
            fig.update_layout(coloraxis_showscale=False, title=f"Top-{len(res)} predictions")
            with R: show(style(fig, 300))
            if real:
                ref = df[df.label.str.upper() == top["label"].upper()]
                if len(ref):
                    st.markdown(f"#### Real photos of {top['label'].title()}"); rc = st.columns(6)
                    for i, r_ in enumerate(ref.sample(min(6, len(ref)), random_state=2).itertuples()):
                        if (RAW / r_.path).exists(): rc[i].image(load_img(r_.path))
            if st.toggle("🔥 Grad-CAM: where did the model look?", True):
                try:
                    heat, over = gradcam(pred, img); g1, g2, g3 = st.columns(3)
                    g1.image(img.resize((224, 224)), caption="Input"); g2.image(heat, caption="Grad-CAM heat-map"); g3.image(over, caption="Overlay")
                except Exception as e: st.warning(f"Grad-CAM unavailable: {e}")
        else:
            st.info("Choose or upload a butterfly photo to get a prediction.")

# ───────────────────────── 4 Augmentation lab ─────────────────────────
with T[4]:
    st.markdown("### Augmentation lab")
    L, R = st.columns([1, 2.6])
    with L:
        src = st.radio("Image source", (["Dataset image"] if real else []) + ["Upload my photo"])
        base = None
        if src == "Upload my photo":
            f = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"], key="aug_up")
            base = Image.open(f).convert("RGB") if f else None
        else:
            ac = st.selectbox("Species ", sorted(df.label.unique())); pool = df[df.label == ac].path.tolist()
            base = load_img(pool[min(st.slider("Image #", 1, max(len(pool), 2), 1), len(pool)) - 1])
        st.markdown("**Training transform settings**")
        cfg = dict(flip=st.slider("Horizontal flip probability", 0.0, 1.0, .5, .05), rot=st.slider("Max rotation (degrees)", 0, 45, 15),
                   bri=st.slider("Brightness jitter", 0.0, .8, .2, .05), con=st.slider("Contrast jitter", 0.0, .8, .2, .05), sat=st.slider("Saturation jitter", 0.0, .8, .2, .05))
        seed = st.number_input("Random seed", 0, 99999, 42); nS = st.slider("Random samples", 4, 16, 8, 2)
    with R:
        if base is None: st.info("Upload a photo or connect the dataset to use the lab."); base = Image.new("RGB", (224, 224), (40, 20, 80))
        base = base.resize((224, 224)); rng = np.random.default_rng(int(seed))
        tiles = [("Original", base), ("Horizontal flip", ImageOps.mirror(base)), (f"Rotation +{cfg['rot']}°", base.rotate(cfg["rot"], resample=Image.BICUBIC)),
                 (f"Brightness ×{1 + cfg['bri']:.2f}", ImageEnhance.Brightness(base).enhance(1 + cfg["bri"])), (f"Contrast ×{1 + cfg['con']:.2f}", ImageEnhance.Contrast(base).enhance(1 + cfg["con"])),
                 ("Colour jitter", train_aug(base, dict(cfg, flip=0, rot=0), rng))]
        st.markdown("#### Each transform on its own")
        for row in (tiles[:3], tiles[3:]):
            for col, (n_, t) in zip(st.columns(3), row): col.image(t, caption=n_)
        st.download_button("⬇️ Download this grid (PNG)", sheet(tiles), "augmentation_grid.png", "image/png")
        st.markdown("#### Random training samples (full pipeline)")
        samples = [train_aug(base, cfg, rng) for _ in range(nS)]
        for i, col in enumerate(st.columns(4) * math.ceil(nS / 4)):
            if i < nS: col.image(samples[i], caption=f"Sample {i + 1}")
    st.markdown("### Normalisation (ImageNet mean / std)")
    a = np.asarray(base, dtype=np.float32) / 255; z = (a - MEAN) / STD
    n1, n2 = st.columns([1, 1.6])
    with n1:
        st.dataframe(pd.DataFrame({"mean (raw)": a.mean((0, 1)), "std (raw)": a.std((0, 1)), "mean (norm)": z.mean((0, 1)), "std (norm)": z.std((0, 1))}, index=list("RGB")).round(3))
        st.caption("Tensor shape (3, 224, 224), float32. Normalised values are centred near 0 so training converges faster.")
    with n2:
        fig = make_subplots(1, 2, subplot_titles=("Raw pixels [0, 1]", "Normalised"))
        for k, (nm, colr) in enumerate((("R", "#ff5470"), ("G", "#5dffb0"), ("B", "#4da3ff"))):
            fig.add_trace(go.Histogram(x=a[..., k].ravel(), nbinsx=48, name=nm, marker_color=colr, opacity=.6), 1, 1)
            fig.add_trace(go.Histogram(x=z[..., k].ravel(), nbinsx=48, name=nm, marker_color=colr, opacity=.6, showlegend=False), 1, 2)
        fig.update_layout(barmode="overlay"); show(style(fig, 330))

# ───────────────────────── 5 Data quality ─────────────────────────
with T[5]:
    st.markdown("### Integrity report")
    kpis([("0", "Missing files"), ("0", "Corrupted images"), ("6,499", "RGB JPEGs"), ("224×224", "Every image"), ("3", "Duplicate groups"), ("0", "Cross-split leaks")])
    q1, q2 = st.columns(2)
    with q1:
        st.markdown("#### Exact duplicates found (SHA-256)")
        st.dataframe(pd.DataFrame({"group": [1, 2, 3], "images": ["Image_3955, Image_6335", "Image_1041, Image_2729, Image_5482", "Image_5333, Image_6078"], "split": ["train", "test", "train"], "verdict": ["harmless", "harmless", "harmless"]}), hide_index=True)
        glass("Each duplicate group lives entirely inside one split, so nothing leaks between training, validation and test. The original Kaggle test set is never used.")
    with q2:
        st.markdown("#### Known limits")
        glass("• SHA-256 only finds byte-identical files; resized or re-encoded copies are not detected.<br>• All images are already 224×224 RGB, so resizing changes nothing.<br>• Classes are mildly imbalanced, so report macro-F1 next to accuracy.")
    st.markdown("### Live integrity scan")
    if live and have_imgs:
        if st.button("🔍 Scan every image now"):
            prog = st.progress(0, "Scanning…"); rows, hs = [], {}
            for i, r in enumerate(df.itertuples()):
                p = RAW / r.path; ok, w, h_, md, fm = p.is_file(), 0, 0, "", ""
                if ok:
                    try:
                        with Image.open(p) as im: w, h_, md, fm = *im.size, im.mode, im.format; im.verify()
                        hs.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append((r.path, r.split))
                    except Exception: ok = False
                rows.append((r.path, ok, w, h_, md, fm))
                if i % 100 == 0: prog.progress(i / len(df), f"Scanning… {i:,}/{len(df):,}")
            prog.empty(); sc = pd.DataFrame(rows, columns=["path", "ok", "w", "h", "mode", "fmt"])
            dups = [g for g in hs.values() if len(g) > 1]; cross = [g for g in dups if len({s for _, s in g}) > 1]
            kpis([(f"{(~sc.ok).sum()}", "Missing / corrupted"), (f"{sc[sc.ok].groupby(['w', 'h']).ngroups}", "Distinct sizes"), (f"{len(dups)}", "Duplicate groups"), (f"{len(cross)}", "Cross-split leaks")])
            if dups: st.dataframe(pd.DataFrame([{"images": ", ".join(Path(p).stem for p, _ in g), "splits": ", ".join(sorted({s for _, s in g}))} for g in dups]), hide_index=True)
            (st.success if not cross and not (~sc.ok).any() else st.error)("Dataset is clean: no leakage, no corrupted files." if not cross and not (~sc.ok).any() else "Problems found, review the tables above.")
    else:
        st.info("Connect the project folder with data/raw/train to run a live scan of all images.")

# ───────────────────────── 6 Pipeline & code ─────────────────────────
with T[6]:
    st.markdown("### Configuration")
    c1, c2 = st.columns(2)
    with c1: glass("<b>Training transforms</b><br>Resize 224×224 → RandomHorizontalFlip(0.5) → RandomRotation(15°) → ColorJitter(brightness 0.2, contrast 0.2, saturation 0.2) → ToTensor → Normalize(ImageNet)")
    with c2: glass("<b>Evaluation transforms</b><br>Resize 224×224 → ToTensor → Normalize(ImageNet)<br><b>DataLoader</b> · batch size 32 · seed 42 · workers 0 · train shuffled")
    cA, cB, cC = st.tabs(["transforms.py", "dataset.py", "Run the app"])
    cA.code('''from torchvision import transforms
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def get_train_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)])

def get_eval_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)])''', language="python")
    cB.code('''class ButterflyDataset(Dataset):
    def __init__(self, dataframe, raw_dir, class_to_idx, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.raw_dir = Path(raw_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image = Image.open(self.raw_dir / row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_to_idx[row["label"]]''', language="python")
    cC.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.markdown("### Project deliverables")
    st.markdown("".join(f'<span class="pill ok">✔ {f}</span> ' for f in ["src/inference.py", "models/simple_cnn_best.pt", "src/data/dataset.py", "src/data/transforms.py", "data/splits.csv", "reports/augmentation_grid.png", "reports/data_issues.md", "reports/dataset_card.md"]), unsafe_allow_html=True)
    card = f"""# Butterfly Dataset Card
- Images: {total:,} across {ncls} species (224x224 RGB JPEG)
- Split: train {sp['train']:,} / val {sp['val']:,} / test {sp['test']:,} (stratified, seed 42)
- Images per species: min 71, mean 86.65, max 131 (imbalance 1.85x)
- Integrity: 0 missing, 0 corrupted, 3 duplicate groups inside a single split, 0 cross-split leaks
- Training augmentation: flip 0.5, rotation 15 deg, colour jitter 0.2; ImageNet normalisation
- Metrics: report accuracy and macro-F1
"""
    st.download_button("⬇️ Export dataset card (Markdown)", card, "dataset_card.md", "text/markdown")

if not calm and st.session_state.burst > 0: swarm_slot.markdown(swarm_html(st.session_state.burst, swarm), unsafe_allow_html=True)
st.markdown("<p style='text-align:center;opacity:.6;margin-top:2rem'>Made with 🦋 and Streamlit</p>", unsafe_allow_html=True)
