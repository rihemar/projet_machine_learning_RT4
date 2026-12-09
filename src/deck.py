"""Briques de la présentation HTML : style des graphiques, gabarit des diapositives, navigation.

Utilisé par src/presentation.py. Le fichier produit est autonome (images intégrées, aucun accès réseau).
"""
from __future__ import annotations

import base64
import html
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- palette
INK, INK2, MUTED = "#16202e", "#4a5565", "#8a94a3"
ACCENT, ACCENT_SOFT = "#2563eb", "#dbe7fd"      # bleu : ce qu'on veut faire voir
WARM = "#e8590c"                                # orange : « viral », alerte, point à retenir
NEUTRAL, NEUTRAL_DK = "#c3cad5", "#7c8797"      # gris : le reste
GRID, PANEL, BG_DARK = "#e6e9ef", "#f3f5f9", "#101a2c"
FAMILY = {"Ensembles": ACCENT, "Linéaires": "#1e3a5f", "Noyau, voisins, réseau": NEUTRAL_DK,
          "Arbres et boosting": NEUTRAL, "Référence": WARM}


def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 220, "font.size": 10.5,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "axes.labelsize": 10,
        "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "text.color": INK, "legend.frameon": False,
        "legend.fontsize": 9.5, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def img(fig, width: str = "100%", alt: str = "") -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return (f'<img class="fig" style="width:{width}" alt="{html.escape(alt)}" '
            f'src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">')


# --------------------------------------------------------------------------- formats français
def n(x, d: int = 0) -> str:
    """12 345,6 (espace insécable fine, virgule décimale)."""
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s


def pct(x, d: int = 0) -> str:
    return f"{x * 100:.{d}f}".replace(".", ",") + " %"


def f(x, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def sgn(x, d: int = 3) -> str:
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}".replace(".", ",")


# --------------------------------------------------------------------------- composants HTML
PHASES = ["Compréhension du besoin", "Compréhension des données", "Préparation des données", "Modélisation",
          "Évaluation", "Déploiement"]


def kpi(value: str, label: str, tone: str = "") -> str:
    return f'<div class="kpi {tone}"><div class="v">{value}</div><div class="l">{label}</div></div>'


def card(title: str, body: str, tone: str = "", sub: str = "") -> str:
    s = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="card {tone}"><h3>{title}</h3>{s}<div class="b">{body}</div></div>'


def bullets(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def table(head: list[str], rows: list[list], align: str = "", cls: str = "") -> str:
    al = [{"r": "num", "l": ""}.get(a, "") for a in (align or "l" * len(head))]
    th = "".join(f'<th class="{a}">{h}</th>' for h, a in zip(head, al))
    trs = "".join("<tr>" + "".join(f'<td class="{a}">{c}</td>' for c, a in zip(r, al)) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


def slide(phase: int, title: str, body: str, note: str = "", layout: str = "") -> str:
    """phase : 1 à 6 (phase CRISP-DM), 0 = sans bandeau de phase."""
    if phase:
        steps = "".join(f'<i class="{"on" if i + 1 == phase else "done" if i + 1 < phase else ""}"></i>' for i in range(6))
        head = (f'<div class="phase"><span class="num">{phase}</span><span class="name">{PHASES[phase - 1]}</span>'
                f'<span class="steps">{steps}</span></div>')
    else:
        head = '<div class="phase"><span class="name">Démarche</span></div>'
    foot = f'<div class="note">{note}</div>' if note else ""
    title = title.replace(" :", "\u00a0:").replace(" %", "\u00a0%").replace("« ", "«\u00a0").replace(" »", "\u00a0»")
    return (f'<section class="slide"><div class="pad">{head}<h2>{title}</h2>'
            f'<div class="body {layout}">{body}</div>{foot}</div></section>')


def dark_slide(inner: str) -> str:
    return f'<section class="slide dark"><div class="pad">{inner}</div></section>'


CSS = """
:root{--ink:#16202e;--ink2:#4a5565;--muted:#8a94a3;--accent:#2563eb;--accent-soft:#dbe7fd;--warm:#e8590c;
--panel:#f3f5f9;--line:#e1e5ec;--dark:#101a2c}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:#0b111c;font-family:"Segoe UI",system-ui,-apple-system,Roboto,sans-serif;color:var(--ink)}
#stage{position:fixed;inset:0;overflow:hidden}
.slide{position:absolute;left:50%;top:50%;width:1280px;height:720px;margin:-360px 0 0 -640px;background:#fff;display:none;
transform:scale(var(--k,1));transform-origin:center;box-shadow:0 20px 60px rgba(0,0,0,.45);overflow:hidden}
.slide.cur{display:block}
.pad{position:absolute;inset:0;padding:38px 58px 44px;display:flex;flex-direction:column}
.phase{display:flex;align-items:center;gap:12px;height:30px;flex:none}
.phase .num{width:30px;height:30px;border-radius:8px;background:var(--accent);color:#fff;font-weight:700;display:grid;place-items:center;font-size:15px}
.phase .name{font-size:12.5px;letter-spacing:.14em;text-transform:uppercase;font-weight:700;color:var(--accent)}
.phase .steps{margin-left:auto;display:flex;gap:5px}
.phase .steps i{width:26px;height:5px;border-radius:3px;background:#dfe4ec}
.phase .steps i.done{background:#9db4dd}.phase .steps i.on{background:var(--accent)}
h2{font-size:31px;line-height:1.18;margin:14px 0 0;font-weight:700;letter-spacing:-.012em;flex:none;text-wrap:balance}
.body{flex:1;min-height:0;margin-top:22px;display:flex;gap:30px;align-items:stretch}
.body.col{flex-direction:column;gap:16px}
.body>.main{flex:1.75;min-width:0;display:flex;flex-direction:column;justify-content:center;gap:12px}
.body>.side{flex:1;min-width:0;display:flex;flex-direction:column;justify-content:center;gap:16px}
.body.half>.main,.body.half>.side{flex:1}
.body.wide>.main{flex:2.5}
.row{display:flex;gap:16px;align-items:stretch}.row>*{flex:1;min-width:0}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;flex:1;min-height:0}
.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}
.fig{display:block;max-width:100%;max-height:100%;object-fit:contain;margin:0 auto}
.figbox{flex:1;min-height:0;display:flex;align-items:center;justify-content:center}
.figbox .fig{width:auto!important;height:auto;max-height:100%;max-width:100%}
.card{background:var(--panel);border-radius:12px;padding:16px 20px}
.card h3{margin:0 0 4px;font-size:17px;font-weight:700}
.card .sub{font-size:12.5px;color:var(--accent);font-weight:600;margin-bottom:6px}
.card .b{font-size:14.5px;line-height:1.42;color:var(--ink2)}
.card.accent{background:var(--accent);}.card.accent h3,.card.accent .b{color:#fff}
.card.warm{background:#fff3ea}.card.warm h3{color:var(--warm)}
.card.line{background:#fff;border:1.5px solid var(--line)}
.step{display:flex;gap:12px;align-items:flex-start}.step .n{flex:none;width:30px;height:30px;border-radius:8px;background:var(--accent);color:#fff;font-weight:700;display:grid;place-items:center}
.kpi .v{font-size:38px;font-weight:700;line-height:1.05;color:var(--accent);letter-spacing:-.02em;white-space:nowrap}
.kpi.warm .v{color:var(--warm)}.kpi.ink .v{color:var(--ink)}
.kpi .l{font-size:14px;color:var(--ink2);line-height:1.35;margin-top:4px}
.kpis{display:flex;gap:16px}.kpis .kpi{flex:1;background:var(--panel);border-radius:12px;padding:14px 18px}
.kpis .kpi .v{font-size:32px}
ul{margin:0;padding-left:20px}li{font-size:16px;line-height:1.42;margin:0 0 9px;color:var(--ink2)}li b,p b{color:var(--ink)}
li::marker{color:var(--accent)}
.small li{font-size:14.5px;margin-bottom:6px}
p{margin:0;font-size:15.5px;line-height:1.45;color:var(--ink2)}
h4{margin:0 0 8px;font-size:14px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
h4.warm{color:var(--warm)}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th{background:var(--ink);color:#fff;text-align:left;padding:7px 10px;font-weight:600;font-size:12.5px}
td{padding:6px 10px;border-bottom:1px solid var(--line);color:var(--ink2)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.hl td{background:var(--accent-soft);color:var(--ink);font-weight:600}
tr.tot td{font-weight:700;color:var(--ink);border-top:2px solid var(--ink)}
table.tight td{padding:4px 10px;font-size:13px}
.note{flex:none;margin-top:10px;font-size:11.5px;color:var(--muted);line-height:1.35}
.flow{display:flex;align-items:stretch;gap:10px}.flow>.card{flex:1}.flow>.arrow{flex:none;align-self:center;color:var(--muted);font-size:24px}
.tag{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:20px;background:var(--accent-soft);color:var(--accent);margin-right:5px}
.tag.warm{background:#ffe8d9;color:var(--warm)}.tag.grey{background:#e6e9ef;color:var(--ink2)}
.pageno{position:absolute;right:58px;bottom:16px;font-size:11.5px;color:var(--muted)}
.srcline{position:absolute;left:58px;bottom:16px;font-size:11.5px;color:var(--muted)}
.slide.dark{background:var(--dark);color:#fff}
.slide.dark .pad{padding:70px 76px}
.slide.dark h1{font-size:50px;line-height:1.1;margin:0;font-weight:700;letter-spacing:-.02em;max-width:1000px;text-wrap:balance}
.slide.dark .kicker{font-size:14px;letter-spacing:.18em;text-transform:uppercase;color:#7ea6ff;font-weight:700}
.slide.dark .lead{font-size:20px;color:#b7c3d6;margin-top:18px}
.slide.dark .who{margin-top:auto;font-size:17px;font-weight:600}.slide.dark .where{font-size:14px;color:#8e9bb1;margin-top:6px}
.slide.dark h2{color:#fff;margin:0}.slide.dark h4{color:#7ea6ff}.slide.dark h4.warm{color:#ffa56b}
.slide.dark li{color:#d5dcea;font-size:17px}.slide.dark li b{color:#fff}.slide.dark li::marker{color:#7ea6ff}
.bar{height:6px;width:86px;border-radius:3px;background:var(--accent);margin-bottom:26px}
#hud{position:fixed;left:0;right:0;bottom:0;height:3px;background:rgba(255,255,255,.08)}#hud i{display:block;height:100%;background:var(--accent);width:0}
#help{position:fixed;left:50%;transform:translateX(-50%);bottom:14px;font-size:12px;color:#fff;background:rgba(16,26,44,.82);padding:6px 14px;border-radius:20px;transition:opacity .8s;pointer-events:none}#help.off{opacity:0}
.grid3.big .card{padding:20px 22px}.grid3.big .card h3{font-size:20px}.grid3.big .card .b{font-size:16.5px;line-height:1.45}.grid3.big .card .sub{font-size:14px}
.grid3.big .step .n{width:36px;height:36px;font-size:18px}
@media print{@page{size:1280px 720px;margin:0}html,body{background:#fff;height:auto}#stage{position:static}
.slide{display:block!important;position:relative;left:0;top:0;margin:0;transform:none;box-shadow:none;page-break-after:always;break-after:page}
#hud,#help{display:none}}
"""

JS = """
const S=[...document.querySelectorAll('.slide')];let i=0;
function fit(){const k=Math.min(innerWidth/1280,innerHeight/720);document.documentElement.style.setProperty('--k',k)}
function go(n){i=Math.max(0,Math.min(S.length-1,n));S.forEach((s,j)=>s.classList.toggle('cur',j===i));
document.querySelector('#hud i').style.width=((i+1)/S.length*100)+'%';history.replaceState(null,'','#'+(i+1))}
addEventListener('resize',fit);
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' ','Enter'].includes(e.key)){go(i+1);e.preventDefault()}
else if(['ArrowLeft','PageUp','Backspace'].includes(e.key)){go(i-1);e.preventDefault()}
else if(e.key==='Home')go(0);else if(e.key==='End')go(S.length-1);
else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});
addEventListener('click',e=>{if(e.target.closest('a'))return;go(i+(e.clientX<innerWidth*0.3?-1:1))});
let tx=null;addEventListener('touchstart',e=>tx=e.touches[0].clientX);
addEventListener('touchend',e=>{if(tx===null)return;const d=e.changedTouches[0].clientX-tx;if(Math.abs(d)>40)go(i+(d<0?1:-1));tx=null});
fit();go((parseInt(location.hash.slice(1))||1)-1);setTimeout(()=>document.getElementById('help').classList.add('off'),5000);
"""


def document(title: str, slides: list[str], source: str) -> str:
    out = []
    for k, s in enumerate(slides):
        s = s.replace(" %", " %").replace(" :", " :").replace(" ;", " ;")     # espaces insécables
        if 'class="slide dark"' not in s:
            s = s.replace("</div></section>", f'<div class="srcline">{source}</div><div class="pageno">{k + 1} / {len(slides)}</div></div></section>')
        out.append(s)
    return (f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><div id=\"stage\">{''.join(out)}</div>"
            f'<div id="hud"><i></i></div><div id="help">← → pour naviguer · F plein écran · Ctrl+P pour exporter en PDF</div>'
            f"<script>{JS}</script></body></html>")
