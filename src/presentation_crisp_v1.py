"""Présentation animée du projet, organisée selon les 6 phases CRISP-DM.

    python -m src.benchmark            # calcule les chiffres (si reports/benchmark.json n'existe pas)
    python -m src.presentation_crisp_v1   # -> reports/presentation_crisp_v1.html (fichier autonome)

Style : cartes translucides, entrées échelonnées, révélations pas à pas, compteurs et barres animés,
deux animations sur canvas (cycle CRISP-DM, validation temporelle).
Navigation : flèches / espace / clic (chaque appui révèle l'étape suivante), F = plein écran, Ctrl+P = PDF.
Les figures et les chiffres viennent de src/presentation.py (même source : reports/benchmark.json).
"""
from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.presentation as P  # noqa: E402
from src.deck import f, n, pct, sgn, style  # noqa: E402

AUTHORS = P.AUTHORS            # <- réglez vos noms en haut de src/presentation.py
SUPERVISOR = ""                # <- nom de l'encadrant(e), laissé vide = chip masqué
OUT = ROOT / "reports" / "presentation_crisp_v1.html"
SCREEN = ROOT / "reports" / "figures" / "guide" / "23_live_app.png"

D, d, E, C, M, T = P.D, P.d, P.E, P.C, P.M, P.T
AUC, R2, BASE, best, vm = P.AUC, P.R2, P.BASE, P.best, P.vm

# couleur par phase CRISP-DM
INTRO, BIZ, DATA, PREP, MODEL, EVAL, DEPLOY = "#6250d6", "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948", "#0e9aa7"


# ============================================================================ briques HTML
def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1, dpi=170)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def file_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def sl(accent: str, inner: str) -> str:
    return f'<section class="slide" style="--accent:{accent}">{inner}</section>'


def head(kicker: str, title: str, sub: str = "") -> str:
    h = f'<div class="kicker pop" style="--i:0">{kicker}</div><h2 class="t pop" style="--i:1">{title}</h2>'
    return h + (f'<p class="sub pop" style="--i:2">{sub}</p>' if sub else "")


def body(inner: str) -> str:
    return f'<div class="cbody">{inner}</div>'


def section(num: str, title: str, text: str, accent: str) -> str:
    return sl(accent, f'<div class="section"><div class="num pop" style="--i:0">{num}</div>'
                      f'<div class="phase pop" style="--i:1">Phase {int(num)} / 6 · CRISP-DM</div>'
                      f'<h1 class="pop" style="--i:2">{title}</h1><p class="pop" style="--i:3">{text}</p></div>')


def statement(q: str, s: str, accent: str) -> str:
    return sl(accent, f'<div class="state"><div class="q pop" style="--i:0">{q}</div><div class="s pop" style="--i:1">{s}</div></div>')


def bub(i, text: str, step: int, tag: str = "") -> str:
    return f'<div class="bub" data-step="{step}"><b class="n">{tag or i}</b><div>{text}</div></div>'


def bubs(items: list[str], start: int = 1, cls: str = "bubbles") -> str:
    return f'<div class="{cls}">' + "".join(bub(i + 1, t, start + i) for i, t in enumerate(items)) + "</div>"


def fig_wide(kicker, title, uri, items, accent, sub="", note="", h=470):
    """Figure pleine largeur, bulles révélées pas à pas en dessous."""
    cols = len(items)
    inner = (head(kicker, title, sub) + body(
        f'<div class="card figwide pop" style="--i:2"><img src="{uri}" style="max-height:{h}px"></div>'
        f'<div class="bubrow" style="grid-template-columns:repeat({cols},1fr)">'
        + "".join(bub(i + 1, t, i + 1) for i, t in enumerate(items)) + "</div>"
        + (f'<p class="note pop" style="--i:3">{note}</p>' if note else "")))
    return sl(accent, inner)


def fig_side(kicker, title, uri, items, accent, width=760, sub="", marks=None):
    """Figure à gauche, bulles à droite ; marks = [(x%, y%)] pastilles numérotées sur la figure."""
    mk = "".join(f'<div class="mk" data-step="{i + 1}" style="left:{x}%;top:{y}%">{i + 1}</div>' for i, (x, y) in enumerate(marks or []))
    inner = head(kicker, title, sub) + body(
        f'<div class="figrow"><div class="card figcard pop" style="--i:2;width:{width}px"><img src="{uri}">{mk}</div>'
        + bubs(items) + "</div>")
    return sl(accent, inner)


def recap(kicker, title, items, accent):
    lis = "".join(f'<li data-step="{i + 1}"><div>{t}</div></li>' for i, t in enumerate(items))
    return sl(accent, head(kicker, title) + body(f'<ul class="recap">{lis}</ul>'))


def tiles(items, cols=3, step=True, cls="tile"):
    out = []
    for i, (ico, h3, p, acc) in enumerate(items):
        attr = f'data-step="{i + 1}"' if step else f'class-pop style="--i:{i + 2}"'
        style_acc = f' style="--accent:{acc}"' if acc else ""
        out.append(f'<div class="card {cls}" {attr}{style_acc}><div class="ico">{ico}</div><h3>{h3}</h3><p>{p}</p></div>')
    return f'<div class="tgrid" style="grid-template-columns:repeat({cols},1fr)">' + "".join(out) + "</div>"


def counter(value: float, label: str, dec: int = 0, pre: str = "", suf: str = "", i: int = 2, acc: str = "") -> str:
    st = f";--accent:{acc}" if acc else ""
    return (f'<div class="card bign pop" style="--i:{i}{st}"><div class="v"><span class="pre">{pre}</span>'
            f'<span class="count" data-to="{value}" data-dec="{dec}">0</span><span class="suf">{suf}</span></div>'
            f'<div class="l">{label}</div></div>')


def bars(rows, lo=0.0, hi=1.0, fmt=lambda v: f(v, 3), auto=True, label_w=440, grow=False):
    """rows = [(label, value, color|None)] ; largeur ∝ (v - lo) / (hi - lo)."""
    out = []
    for k, (lab, v, col) in enumerate(rows):
        w = max(2, min(100, (v - lo) / (hi - lo) * 100))
        c = f";--c:{col}" if col else ""
        step = "" if (auto or grow) else f' data-step="{k + 1}"'
        out.append(f'<div class="brow"{step}><div>{lab}</div><div class="btrack"><i style="--w:{w:.1f}%{c}"></i></div>'
                   f'<div class="val">{fmt(v)}</div></div>')
    cls = "bars grow" if grow else ("bars auto" if auto else "bars")
    return f'<div class="{cls}" style="--lw:{label_w}px">' + "".join(out) + "</div>"


# ============================================================================ diapositives
def build() -> list[str]:
    style()
    S: list[str] = []
    raw, dm, pe = d["dist"]["raw"], d["dist"]["metrics"], d["page_effect"]
    nb_models = len(D["models"]) - 1
    tr = D["trace"]
    reg = sorted([m for m in D["models"] if m["name"] != BASE], key=lambda m: -m[AUC]["mean"])
    close = sum(m[AUC]["mean"] >= reg[0][AUC]["mean"] - 0.03 for m in reg)
    V = E["viral"]
    hp = {r["var"]: r for r in d["binary"]}
    W = {r["label"]: r for r in d["by_words"]}
    long_ = [r for r in d["by_words"] if r["label"] in ("40-69", "70-119", "120+")]
    long_rate = sum(r["viral"] * r["n"] for r in long_) / sum(r["n"] for r in long_)
    slot = {r["label"]: r for r in d["by_slot"]}
    Hh = [r for r in d["by_hour"] if r["n"] >= 30]
    hb = sorted(Hh, key=lambda r: -r["median_pct"])
    busiest = sorted(d["by_hour"], key=lambda r: -r["n"])[:2]
    share_busy = sum(r["n"] for r in busiest) / d["n_model"]
    ty = {r["label"]: r for r in d["by_typical"]}
    small, big = ty["< 50"], ty["1 000 +"]
    U = sorted([u for u in d["univariate"] if u["rho"] is not None], key=lambda u: -abs(u["rho"]))
    tb = T[best]
    cb = sorted([r for r in C["binary"] if "majoritaire" not in r["name"]], key=lambda r: -r["auc"]["mean"])
    cmu = sorted(C["multi"], key=lambda r: -r["f1"]["mean"])
    maj = next(r for r in C["multi"] if "majoritaire" in r["name"])
    I = D["importance"]
    ab = sorted(D["ablation"]["rows"], key=lambda r: -r["d_auc"])

    # ---------------------------------------------------------------- ouverture
    sup = f'<div class="chip"><b>Encadrant(e)</b>{SUPERVISOR}</div>' if SUPERVISOR else ""
    S.append(sl(INTRO,
        f'<div class="hero"><div class="inst pop" style="--i:0">{P.SCHOOL} · {P.COURSE}</div>'
        '<h1 class="pop" style="--i:1">Prédire <span>l\'engagement</span><br>d\'un post <span>avant</span> de le publier</h1>'
        '<div class="sub pop" style="--i:2;margin:0">Sujet 5 · Predicting Trends and Engagement on Social Networks · Facebook, Tunisie</div>'
        f'<div class="who pop" style="--i:3"><div class="chip"><b>Réalisé par</b>{html.escape(AUTHORS)}</div>{sup}'
        '<div class="chip"><b>Démarche</b>CRISP-DM</div></div></div>'))

    S.append(sl(INTRO, head("Le projet en chiffres", "Des <em>données réelles</em>, scrapées sur Facebook")
                + body('<div class="big3">'
                       + counter(d["n_raw"], "publications collectées", i=2)
                       + counter(d["n_sources"], "pages et groupes tunisiens", i=3)
                       + counter(nb_models, "modèles de régression comparés", i=4) + "</div>")))

    phases = [
        f"<strong>Métier</strong> : savoir avant de publier si un post va marcher",
        f"<strong>Données</strong> : {n(d['n_raw'])} posts scrapés, engagement très asymétrique",
        f"<strong>Préparation</strong> : nettoyage tracé, cible = écart à l'habitude de la page",
        f"<strong>Modélisation</strong> : {nb_models} modèles + 6 classifieurs, validation temporelle",
        f"<strong>Évaluation</strong> : ROC AUC {f(E['auc'], 2)} contre {f(D['eval_baseline_auc'], 2)} pour la référence",
        "<strong>Déploiement</strong> : interface web, prédiction à chaque frappe",
    ]
    S.append(sl(INTRO, head("Plan", "Six phases, <em>un cycle</em>")
                + body('<div class="figrow" style="align-items:center"><div class="simcard card pop" style="--i:2">'
                       '<canvas class="sim" data-sim="crisp" data-w="640" data-h="620"></canvas></div>'
                       + bubs(phases) + "</div>")))

    # ---------------------------------------------------------------- 1. métier
    S.append(section("01", "Compréhension du métier", "Quel problème une page tunisienne veut-elle résoudre ?", BIZ))
    S.append(statement("Une marque ne connaît le succès d'un post <mark>qu'après</mark> l'avoir publié.",
                       "Délice, Ooredoo, Tunisie Telecom, les radios… publient chaque jour sans savoir quelle heure, quelle longueur "
                       "ou quels mots feront réagir leur audience.", BIZ))
    S.append(sl(BIZ, head("Le sujet", "Ce qu'on nous demande") + body(
        '<div class="card qcard pop" style="--i:2"><div class="qbadge">Sujet 5 · Énoncé</div>'
        '<div class="qtext">Prédire <mark>l\'engagement d\'une publication</mark> (réactions, commentaires, partages) '
        '<mark>avant sa mise en ligne</mark>, en tenant compte des rythmes tunisiens, pour aider une campagne à choisir '
        'l\'heure, la longueur du texte, le ton et les mots-clés.</div>'
        '<div class="focus"><span class="lbl">Rythmes</span><span class="fc">nuits du Ramadan</span><span class="fc">Aïd</span>'
        '<span class="fc">soldes</span><span class="fc">rentrée</span><span class="fc">été</span><span class="fc">heures de pointe</span></div></div>')))
    S.append(sl(BIZ, head("Objectifs", "Trois façons de <em>formuler</em> le problème") + body(tiles([
        ("1", "Binaire", f"Le post sera-t-il <b>viral</b> ? Viral = au moins {vm}× les interactions habituelles de la page. Mesure : ROC AUC.", BIZ),
        ("3", "Trois classes", "Engagement <b>faible, moyen ou élevé</b> par rapport à l'habitude de la page. Mesure : F1 macro.", DATA),
        ("#", "Nombre", "Combien de <b>réactions, commentaires et partages</b> ? Mesures : R² et écart médian estimation / réel.", PREP)]))))
    S.append(sl(BIZ, head("Critères", "Comment saura-t-on que <em>ça marche</em> ?") + body(
        '<div class="grid2">'
        '<div class="card tile" data-step="1"><div class="ico">✓</div><h3>Critère de succès</h3><p>Faire mieux, <b>sur des posts futurs</b>, '
        'que la règle « ce post fera comme d\'habitude » (le post typique de la page).</p></div>'
        f'<div class="card tile" data-step="2" style="--accent:{EVAL}"><div class="ico">!</div><h3>Règle d\'or</h3><p>Le modèle ne voit que ce qui est '
        'connu <b>avant</b> la publication : le texte, la date et le niveau habituel de la page. Jamais les compteurs du post.</p></div></div>'
        f'<p class="note" data-step="3" style="font-size:23px;text-align:center;margin-top:28px">Contraintes : peu de données, pages de tailles très '
        'différentes (×' + n(pe["ratio_pages"]) + ' entre les extrêmes), textes en arabe, français et darija.</p>')))

    # ---------------------------------------------------------------- 2. données
    S.append(section("02", "Compréhension des données", "Que contiennent les publications collectées ?", DATA))
    types = []
    for t in ("page_media", "page_brand", "group"):
        ss = [s for s in d["sources"] if s["type"] == t]
        types.append((f"{P.TYPE_FR[t]} <small>({len(ss)})</small>", sum(s["n"] for s in ss), None))
    tmax = max(v for _, v, _ in types)
    S.append(sl(DATA, head("Collecte", "Un scraper qui lit le <em>GraphQL</em> de Facebook") + body(
        '<div class="flow">'
        '<div class="st" data-step="1">Facebook<small>pages et groupes publics</small></div><div class="ar" data-step="2">➜</div>'
        '<div class="st" data-step="2">social_scraper.py<small>Playwright · réponses GraphQL</small></div><div class="ar" data-step="3">➜</div>'
        f'<div class="st" data-step="3">data/raw/*.csv<small>{n(d["n_raw"])} lignes · 13 colonnes</small></div></div>'
        '<div class="card" data-step="4" style="margin-top:40px;padding:30px 38px">'
        + bars(types, 0, tmax * 1.05, fmt=lambda v: n(v), auto=False, grow=True, label_w=360)
        + f'<p class="note">Période couverte : {d["period"][0][:4]} → {d["period"][1][:4]} · {pct(d["empty_text"], 1)} des posts sans texte (photo ou vidéo seule)</p></div>')))

    S.append(fig_wide("Distribution", f"Très asymétrique : la moyenne vaut <em>{f(raw['mean'] / raw['median'], 1)}×</em> la médiane",
                      png(P.fig_distribution()), [
                          f"<strong>{n(raw['median'])}</strong> interactions médianes par post, moyenne {n(raw['mean'])}",
                          f"<strong>{pct(raw['top1_share'])}</strong> des interactions viennent de 1 % des posts",
                          f"Réactions = <strong>{pct(dm['reactions']['share'])}</strong> du total → on modélise en <strong>log</strong>"], DATA))
    S.append(fig_wide("Effet page", f"La page explique <em>{pct(pe['r2_page'])}</em> de l'engagement brut", png(P.fig_pages()), [
        f"L'identité de la page explique <strong>{pct(pe['r2_page'])}</strong> de la variance (log)",
        f"Ramené à l'habitude de la page : plus que <strong>{pct(pe['r2_page_rel'])}</strong>",
        f"→ on prédit l'<strong>écart à l'habitude</strong> ; viral = ≥ {vm}× ({pct(d['viral_rate'])} des posts)"], DATA))
    S.append(fig_wide("Audience", f"Les petites pages deviennent virales <em>{f(small['viral'] / big['viral'], 0)}× plus souvent</em>",
                      png(P.fig_rates([("by_type", "Type de source"), ("by_media", "Type de média"),
                                       ("by_typical", "Interactions habituelles de la page")], 4.2)), [
        f"Pages à moins de 50 interactions : <strong>{pct(small['viral'])}</strong> de posts viraux",
        f"Pages à plus de 1 000 : <strong>{pct(big['viral'])}</strong>",
        "Passer de 30 à 90 est plus facile que de 3 000 à 9 000 → le <strong>niveau habituel</strong> devient une variable"], DATA))
    S.append(fig_wide("Le moment", f"On publie à {busiest[0]['label']}h et {busiest[1]['label']}h, mais <em>{hb[0]['label']}h et {hb[1]['label']}h</em> rapportent plus",
                      png(P.fig_time()), [
        f"<strong>{pct(share_busy)}</strong> des posts sortent aux deux heures les plus chargées",
        f"Fin de journée : <strong>{pct(slot['fin_journee']['viral'])}</strong> de posts viraux, contre {pct(slot['journee_travail']['viral'])} en journée de travail",
        "Heures avec moins de 30 posts en gris : <strong>trop peu</strong> pour conclure"], DATA))
    S.append(fig_wide("Calendrier tunisien", "Ramadan, Aïd, soldes, rentrée : <em>quelles périodes</em> comptent ?", png(P.fig_periods()), [
        f"Rentrée : <strong>{pct(hp['is_rentree']['viral'])}</strong> de posts viraux (moyenne {pct(d['viral_rate'])})",
        f"Seulement <strong>{n(hp['is_ramadan']['n'])}</strong> posts de Ramadan et <strong>{n(hp['is_aid']['n'])}</strong> autour de l'Aïd",
        "Orange : nettement au-dessus de la moyenne ; gris clair : <strong>moins de 30 posts</strong>"], DATA))
    S.append(fig_wide("Le texte", f"Les textes de <em>40 mots et plus</em> sont plus souvent viraux", png(P.fig_text()), [
        f"40 mots et plus : <strong>{pct(long_rate)}</strong> de posts viraux, contre {pct(W['1-9']['viral'])} sous 10 mots",
        "Un seul emoji fait <strong>moins bien</strong> qu'aucun",
        "Attention : ces écarts mêlent l'effet du texte et celui de <strong>la page</strong>"], DATA))
    S.append(fig_wide("Mots-clés et ton", "Concours, promo, urgent… <em>qu'est-ce qui ressort ?</em>", png(P.fig_keywords()), [
        f"Concours : <strong>{pct(hp['kw_concours']['viral'])}</strong> ; promo : <strong>{pct(hp['kw_promo']['viral'])}</strong> de posts viraux",
        "Mots-clés détectés en <strong>français, arabe et arabizi</strong> (concours, مسابقة, kado)",
        "Émotion : lexique <strong>appris à partir des emojis</strong> des posts"], DATA))
    S.append(fig_wide("Corrélations", f"Aucune variable seule ne suffit : la plus liée atteint <em>ρ = {sgn(U[0]['rho'], 2)}</em>",
                      png(P.fig_corr()), [
        f"Variable la plus liée : <strong>{U[0].get('label', U[0].get('var', ''))}</strong>",
        "Barres grises : corrélation <strong>non significative</strong> à 5 %",
        "→ il faut <strong>combiner</strong> les variables dans un modèle"], DATA))
    S.append(recap("Compréhension des données", "Ce qu'il faut <em>retenir</em>", [
        f"<b>{n(d['n_raw'])} posts</b> de {d['n_sources']} sources Facebook tunisiennes, {d['period'][0][:4]} → {d['period'][1][:4]}",
        f"Engagement <b>très asymétrique</b> : 1 % des posts font {pct(raw['top1_share'])} des interactions",
        f"La <b>page</b> domine ({pct(pe['r2_page'])} de la variance) : il faut raisonner en écart à son habitude",
        f"Signaux faibles mais visibles : <b>fin de journée</b>, <b>rentrée</b>, <b>textes longs</b>, petites audiences",
        f"Aucune variable seule ne prédit (|ρ| ≤ {f(abs(U[0]['rho']), 2)}) : il faut un modèle"], DATA))

    # ---------------------------------------------------------------- 3. préparation
    S.append(section("03", "Préparation des données", "Des posts bruts à une cible juste et sans fuite du futur", PREP))
    rows = [(f"− {lab}", v, PREP if k == len(tr) - 1 else ("#9aa5b5" if k else None)) for k, (lab, v) in enumerate(tr)]
    rows[0] = (f"<b>{tr[0][0]}</b>", tr[0][1], "#2a78d6")
    rows[-1] = (f"− {tr[-1][0]} <b style='color:{PREP}'>→ conservés</b>", tr[-1][1], PREP)
    S.append(sl(PREP, head("Nettoyage", f"{n(tr[0][1] - tr[-1][1])} posts écartés, <em>chaque règle tracée</em>",
                           f"{n(tr[-1][1])} posts conservés pour la modélisation ({pct(tr[-1][1] / tr[0][1])})")
                + body('<div class="card" style="padding:34px 40px">'
                       + bars(rows, 0, tr[0][1], fmt=lambda v: n(v), auto=False, label_w=640) + "</div>")))
    S[-1] = S[-1].replace('class="bars"', 'class="bars small"')
    S.append(sl(PREP, head("La cible", "On prédit l'écart à <em>l'habitude de la page</em>") + body(
        '<div class="flow">'
        '<div class="st" data-step="1">Interactions du post<small>réactions, commentaires, partages</small></div><div class="ar" data-step="2">÷</div>'
        '<div class="st" data-step="2">Habitude de la page<small>médiane des 20 posts précédents</small></div><div class="ar" data-step="3">➜</div>'
        '<div class="st" data-step="3">log du rapport<small>une cible par métrique</small></div></div>'
        '<div class="grid3" style="margin-top:44px">'
        + bub("i", "Habitude calculée sur le <strong>passé seulement</strong>, posts publiés depuis plus de 2 jours", 4)
        + bub("i", "La <strong>médiane</strong> résiste aux posts exceptionnels (concours à des dizaines de milliers de commentaires)", 5)
        + bub("i", f"<strong>Viral</strong> = rapport ≥ {vm} : {pct(d['viral_rate'])} des posts", 6) + "</div>")))
    S.append(sl(PREP, head("Ingénierie des variables", f"<em>{n(D['n_features']['lin'])}</em> variables en six groupes") + body(tiles([
        ("📅", "Calendrier", "heure, jour, Ramadan, Aïd, soldes, rentrée, été, créneau horaire", BIZ),
        ("Aa", "Statistiques du texte", "mots, lignes, emojis, hashtags, part d'arabe, darija", DATA),
        ("#", "Mots-clés", "concours, promo, urgent, Ramadan, sport, Aïd (FR, AR, arabizi)", PREP),
        ("♥", "Émotions", "joie, amour, tristesse, colère, peur, surprise (lexique appris)", EVAL),
        ("⌀", "Niveau habituel", "log des interactions habituelles de la page (pas son identité)", MODEL),
        ("abc", "Mots et n-grammes", "TF-IDF de mots (1 500) et de 2 à 5 caractères (3 000)", DEPLOY)]))))
    S.append(sl(PREP, head("Texte multilingue", "Normaliser l'arabe, le français et la darija") + body(
        '<div style="display:grid;grid-template-columns:1.3fr 1fr;gap:30px;align-items:start">'
        '<div class="term pop" style="--i:2"><span class="c"># lettres arabes unifiées, voyelles courtes retirées</span>\n'
        'أُحِبُّ  إأآ  ة  ى      <span class="o">→</span>  احب  ا  ه  ي\n'
        '<span class="c"># lettres stylisées ramenées à la normale</span>\n'
        '𝗣𝗿𝗼𝗺𝗼 𝙘𝙤𝙣𝙘𝙤𝙪𝙧𝙨          <span class="o">→</span>  promo concours\n'
        '<span class="c"># arabizi : chiffres-lettres conservés</span>\n'
        's7abek, 3asslema       <span class="o">→</span>  s7abek, 3asslema\n'
        '<span class="c"># n-grammes de caractères : robustes aux fautes</span>\n'
        '"concours"             <span class="o">→</span>  co, con, conc, onco, …</div>'
        + bubs(["Une même idée s'écrit de <strong>dix façons</strong> : la normalisation les rapproche",
                "Les <strong>n-grammes de caractères</strong> captent la darija sans dictionnaire",
                "TF-IDF et standardisation <strong>réappris à chaque période</strong> d'apprentissage"]) + "</div>")))
    S.append(fig_wide("Pertinence des variables", f"Seul le <em>niveau habituel</em> pèse nettement ({sgn(ab[0]['d_auc'], 2)} d'AUC)",
                      png(P.fig_ablation()), [
        "On <strong>retire un groupe</strong>, on ré-entraîne et on mesure la perte",
        f"Référence : ROC AUC <strong>{f(D['ablation']['ref_auc'], 3)}</strong>",
        "Les autres groupes pèsent moins que l'écart entre deux périodes (<strong>± 0,02</strong>)"], PREP, h=440))
    S.append(recap("Préparation", "Ce qu'il faut <em>retenir</em>", [
        f"<b>{n(tr[-1][1])} posts</b> conservés après 4 règles de nettoyage tracées",
        "Cible = <b>log(interactions / habitude de la page)</b>, séparément pour réactions, commentaires, partages",
        "<b>Aucune fuite du futur</b> : habitude calculée sur le passé, publicités re-diffusées retirées",
        f"<b>{n(D['n_features']['lin'])} variables</b> : calendrier, texte, mots-clés, émotions, niveau habituel, TF-IDF",
        "Texte <b>normalisé</b> pour l'arabe, le français, la darija et l'arabizi"], PREP))

    # ---------------------------------------------------------------- 4. modélisation
    S.append(section("04", "Modélisation", f"{nb_models} modèles de régression et 6 classifieurs, testés dans les mêmes conditions", MODEL))
    S.append(sl(MODEL, head("Algorithmes", "Six <em>familles</em> de modèles") + body(tiles([
        ("L", "Linéaires régularisés", "Ridge, Lasso, ElasticNet, Huber : stables sur 4 500 colonnes TF-IDF", BIZ),
        ("K", "Noyau, voisins, réseau", "SVR (RBF), KNN (20 voisins), MLP (64 neurones)", "#7b8494"),
        ("F", "Forêts d'arbres", "Arbre seul, Random Forest, ExtraTrees", PREP),
        ("B", "Gradient boosting", "HistGB, XGBoost, LightGBM ; texte compressé en 64 dimensions (SVD)", DATA),
        ("Σ", "Ensembles", "Ridge + boosting, stacking aux poids appris sur le passé", MODEL),
        ("C", "Classifieurs", "Régression logistique, Random Forest, XGBoost, LightGBM", EVAL)]))))
    S.append(sl(MODEL, head("Validation", "Chaque page est testée sur <em>son propre futur</em>, quatre fois<span class=\"live\">animation</span>")
                + body('<div style="text-align:center"><div class="simcard card pop" style="--i:2">'
                       '<canvas class="sim" data-sim="folds" data-w="1440" data-h="430"></canvas></div></div>'
                       '<div class="grid3" style="margin-top:22px">'
                       + bub(1, "Un découpage aléatoire mélangerait passé et futur : le modèle <strong>connaîtrait déjà</strong> la campagne testée", 1)
                       + bub(2, "Hyperparamètres réglés sur une <strong>validation interne</strong>, jamais sur la période de test", 2)
                       + bub(3, "Mêmes périodes pour tous ; scores en <strong>moyenne ± écart-type</strong>", 3) + "</div>")))
    pick = [BASE, "KNN (20 voisins)", "Arbre de décision", "SVR (noyau RBF)", "Random Forest", "LightGBM", "XGBoost", "Ridge", best]
    rows = [(("<b>" + nm + "</b>") if nm == best else ("Post typique (référence)" if nm == BASE else nm), M[nm][AUC]["mean"],
             "#9aa5b5" if nm == BASE else (MODEL if nm == best else None)) for nm in pick if nm in M]
    S.append(sl(MODEL, head("Comparaison", f"Tous battent la référence ; <em>Ridge + boosting</em> en tête",
                            f"ROC AUC (viral), moyenne des 4 périodes de test · {close} modèles sur {len(reg)} à moins de 0,03 du premier")
                + body('<div class="card" style="padding:30px 40px">' + bars(rows, 0.5, 0.75, fmt=lambda v: f(v, 3), auto=False, label_w=470) + "</div>")))
    S[-1] = S[-1].replace('class="bars"', 'class="bars small"')
    S.append(sl(MODEL, head("Réglage des hyperparamètres", "Le réglage <em>ne change presque rien</em>") + body(
        '<div class="big3">'
        + counter(tb["before"][AUC]["mean"], "ROC AUC avant réglage", dec=4, i=2, acc="#7b8494")
        + counter(tb[AUC]["mean"], f"ROC AUC après réglage<br><small>{best}</small>", dec=4, i=3)
        + counter(D["tuning"]["n_trials"], "combinaisons essayées par période", i=4, acc=DATA) + "</div>"
        '<p class="sub" data-step="1" style="text-align:center;margin-top:40px">La <b style="color:var(--accent)">définition de la cible</b> '
        "a plus pesé que le choix ou le réglage de l'algorithme.</p>")))
    S.append(fig_wide("Classification directe", f"Classifieurs ou régression : <em>même résultat</em> en binaire", png(P.fig_classif()), [
        f"Binaire : ROC AUC de <strong>{f(cb[-1]['auc']['mean'], 2)}</strong> à <strong>{f(cb[0]['auc']['mean'], 2)}</strong> selon le classifieur",
        f"3 classes : F1 macro <strong>{f(cmu[0]['f1']['mean'], 2)}</strong>, contre {f(maj['f1']['mean'], 2)} sans modèle",
        "« Via la régression » : on prédit le nombre puis on applique les <strong>seuils</strong>"], MODEL))
    S.append(recap("Modélisation", "Ce qu'il faut <em>retenir</em>", [
        f"<b>{nb_models} modèles</b> de régression et <b>6 classifieurs</b>, sur les mêmes 4 périodes de test",
        f"Meilleur : <b>{best}</b>, ROC AUC {f(tb[AUC]['mean'], 3)} (référence {f(M[BASE][AUC]['mean'], 3)})",
        f"<b>{close} modèles sur {len(reg)}</b> à moins de 0,03 : le classement fin n'est pas significatif",
        f"Réglage ({D['tuning']['n_trials']} combinaisons) : <b>gain négligeable</b>",
        "Validation <b>temporelle et glissante par page</b> : aucune information du futur"], MODEL))

    # ---------------------------------------------------------------- 5. évaluation
    S.append(section("05", "Évaluation", f"{n(E['n'])} posts jamais vus, issus des périodes les plus récentes", EVAL))
    S.append(sl(EVAL, head("Résultats", "Le modèle <em>classe bien</em> les posts avant publication") + body(
        '<div class="big3">'
        + counter(E["auc"], f"ROC AUC (viral)<br><small>référence : {f(D['eval_baseline_auc'], 2)}</small>", dec=2, i=2)
        + counter(V["deciles"][0] * 100, f"de vrais viraux dans le 10<sup>e</sup> le mieux noté<br><small>moyenne : {pct(V['rate'])}</small>", suf=" %", i=3, acc=DATA)
        + counter(E["factor_median"], "écart médian estimation / réel", dec=2, pre="× ", i=4, acc="#7b8494") + "</div>")))
    S.append(fig_side("Estimation vs réalité", "Le nombre est bien situé, <em>grâce à la page</em>", png(P.fig_scatter()), [
        f"R² <strong>{f(E['r2_log_abs'], 2)}</strong> sur le log des interactions… mais la référence seule atteint {f(E['r2_log_abs_typ'], 2)}",
        f"Le contenu ajoute peu au nombre : R² <strong>{f(E['r2_rel'], 2)}</strong> sur l'écart à l'habitude",
        f"Il aide à <strong>classer</strong> : corrélation de rang {f(E['spearman'], 2)}",
        f"Fourchette 80 % : estimation × <strong>{f(E['interval80'][0], 2)}</strong> à × <strong>{f(E['interval80'][1], 2)}</strong>"], EVAL, width=640))
    S.append(fig_wide("Verdict viral", f"<em>{pct(V['deciles'][0])}</em> de vrais viraux dans le dixième le mieux noté", png(P.fig_viral()), [
        f"Courbe ROC : AUC <strong>{f(E['auc'], 3)}</strong>",
        f"Précision <strong>{pct(V['precision'])}</strong> · rappel <strong>{pct(V['recall'])}</strong> (seuil {pct(V['threshold'])})",
        "Probabilité tirée des <strong>erreurs passées</strong> : annoncée ≈ observée"], EVAL))
    S.append(fig_wide("Erreurs par segment", "Où le modèle <em>se trompe-t-il</em> le plus ?", png(P.fig_segments()), [
        "Plus d'erreur pour les <strong>pages médias</strong>",
        "Et pour les posts de <strong>texte seul</strong>",
        "Et pour les <strong>petites audiences</strong>, plus volatiles"], EVAL))
    words = I["words"]
    neg, pos = [w for w in words if w["poids"] < 0][:9], [w for w in words if w["poids"] > 0][::-1][:9]
    chips = lambda ws, cl: "".join(f'<span class="wchip {cl}" dir="auto">{html.escape(w["mot"])}</span>' for w in ws)  # noqa: E731
    S.append(sl(EVAL, head("Interprétation", f"Ce que le modèle utilise : <em>{I['groups'][0]['group'].lower()}</em> d'abord")
                + body(f'<div class="card figwide pop" style="--i:2"><img src="{png(P.fig_importance())}" style="max-height:400px"></div>'
                       '<div class="grid2" style="margin-top:20px">'
                       f'<div class="card wbox" data-step="1"><h4 style="color:{PREP}">Mots associés à plus d\'engagement</h4>{chips(pos, "up")}</div>'
                       f'<div class="card wbox" data-step="2"><h4 style="color:{EVAL}">Mots associés à moins d\'engagement</h4>{chips(neg, "dn")}</div></div>')))
    S.append(sl(EVAL, head("Bilan critique", "Forces et <em>limites</em>") + body(
        '<table class="pctab"><tr><th class="pro">Forces</th><th class="con">Limites</th></tr>'
        + "".join(f'<tr data-step="{k + 1}"><td class="p"><div>{a}</div></td><td class="c"><div>{b}</div></td></tr>' for k, (a, b) in enumerate([
            (f"<b>Classe bien</b> : AUC {f(E['auc'], 2)} contre {f(D['eval_baseline_auc'], 2)}", f"<b>Nombre exact</b> peu prévisible : R² {f(E['r2_rel'], 2)} sur l'écart"),
            ("<b>Validation honnête</b> : toujours testé sur le futur", f"<b>Calendrier peu couvert</b> : {n(hp['is_ramadan']['n'])} posts de Ramadan"),
            ("<b>N'importe quelle page</b> : il suffit de son niveau habituel", "<b>Associations, pas causes</b> : ton et langue liés au type de page"),
            ("<b>Multilingue</b> : arabe, français, darija, arabizi", f"<b>{d['n_sources']} sources</b>, pas d'Instagram, images non analysées")]))
        + "</table>")))

    # ---------------------------------------------------------------- 6. déploiement
    S.append(section("06", "Déploiement", "Du modèle à un outil qu'une page peut utiliser", DEPLOY))
    S.append(sl(DEPLOY, head("Architecture", "Un brouillon entre, <em>une recommandation</em> sort") + body(
        '<div class="flow">'
        '<div class="st" data-step="1">Brouillon<small>texte, date, habitude de la page</small></div><div class="ar" data-step="2">➜</div>'
        '<div class="st" data-step="2">Variables<small>calendrier, texte, émotions, TF-IDF</small></div><div class="ar" data-step="3">➜</div>'
        '<div class="st" data-step="3">Modèle<small>engagement.joblib</small></div><div class="ar" data-step="4">➜</div>'
        '<div class="st" data-step="4" style="border:3px solid var(--accent)">Réponse<small>nombres, P(viral), meilleure heure</small></div></div>'
        '<div class="grid3" style="margin-top:46px">'
        + bub("1", "Prédit les <strong>24 heures</strong> du jour en moins de 100 ms", 5)
        + bub("2", "Signale les heures avec <strong>trop peu de données</strong>", 6)
        + bub("3", "Propose les <strong>mots qui aident</strong> à partir des poids du modèle", 7) + "</div>")))
    if SCREEN.exists():
        S.append(fig_side("L'interface en direct", "Une prédiction <em>à chaque frappe</em>", file_uri(SCREEN), [
            "Le <strong>brouillon</strong> : arabe, français, darija, emojis",
            "Le curseur : <strong>interactions habituelles</strong> de votre page",
            "Le <strong>verdict</strong> et la probabilité de dépasser 3× l'habitude",
            "La courbe des 24 heures et la <strong>meilleure heure</strong>",
            "Réactions, commentaires, partages <strong>estimés</strong>",
            "Les <strong>mots qui aident</strong>"], DEPLOY, width=880,
            marks=[(14, 11), (14, 40), (50, 11), (50, 31), (50, 63), (50, 84)]))
    try:
        S.append(example_slide())
    except Exception as exc:  # modèle absent : on saute l'exemple
        print("exemple ignoré :", exc)
    S.append(sl(DEPLOY, head("Livrables", "Tout se relance en <em>quatre commandes</em>") + body(
        '<div style="display:grid;grid-template-columns:1.45fr 1fr;gap:30px;align-items:start">'
        '<div class="term pop" style="--i:2"><span class="c"># 1. collecte (session Facebook sauvegardée)</span>\n'
        'python -m scraper.social_scraper scrape --all\n<span class="c"># 2. entraînement + sauvegarde du meilleur modèle</span>\n'
        'python -m src.train\n<span class="c"># 3. interface temps réel</span>\n<span class="o">python -m app.live_server</span>\n'
        '<span class="c"># 4. application Streamlit (4 onglets)</span>\n<span class="o">streamlit run app/streamlit_app.py</span></div>'
        + bubs(["<strong>models/engagement.joblib</strong> : modèle entraîné sur tous les posts",
                "<strong>Notebook CRISP-DM</strong> : les 6 phases, relançable après un nouveau scraping",
                "<strong>Ré-entraîner régulièrement</strong> : les audiences et les modes changent"]) + "</div>")))

    # ---------------------------------------------------------------- conclusion
    S.append(statement("La <mark>définition de la cible</mark> a plus pesé que le choix de l'algorithme.",
                       f"Prédire l'écart à l'habitude de la page, plutôt que le nombre brut, est ce qui rend les posts comparables. "
                       f"Ensuite, {close} modèles sur {len(reg)} se tiennent en 0,03 d'AUC.", INTRO))
    S.append(recap("Conclusion", "Ce que l'on <em>retient</em>", [
        f"L'engagement brut dépend d'abord de <b>la page</b> ({pct(pe['r2_page'])} de la variance)",
        f"Le texte et la date permettent de <b>classer les posts avant publication</b> : AUC {f(E['auc'], 2)} contre {f(D['eval_baseline_auc'], 2)}",
        f"<b>{pct(V['deciles'][0])}</b> de vrais viraux dans le dixième le mieux noté, contre {pct(V['rate'])} en moyenne",
        f"Leviers observés : <b>fin de journée</b> ({pct(slot['fin_journee']['viral'])}), <b>rentrée</b> ({pct(hp['is_rentree']['viral'])}), <b>textes de 40 mots et plus</b> ({pct(long_rate)})",
        "Un outil <b>déployé</b> : prédiction à chaque frappe, meilleure heure, mots qui aident"], INTRO))
    S.append(sl(INTRO, head("Perspectives", "Et <em>ensuite</em> ?") + body(tiles([
        ("☾", "Plus de Ramadans", "Scraper plusieurs années pour mesurer enfin l'effet du calendrier tunisien", BIZ),
        ("AI", "Texte multilingue", "Représentations pré-entraînées (arabe, darija) à la place du TF-IDF", MODEL),
        ("A/B", "Des causes", "Tests A/B avec une page partenaire pour passer de l'association à la cause", DATA)]))))
    S.append(sl(INTRO, '<div class="hero" style="align-items:center;text-align:center;padding:0">'
                       '<h1 class="pop" style="--i:0;font-size:120px">Merci <span>!</span></h1>'
                       '<div class="sub pop" style="--i:1;margin:0;font-size:34px">Questions ?</div>'
                       f'<div class="who pop" style="--i:2;justify-content:center"><div class="chip"><b>Réalisé par</b>{html.escape(AUTHORS)}</div></div></div>'))
    return S


def example_slide() -> str:
    from datetime import datetime
    from src.predictor import Predictor
    Pr = Predictor()
    when, typical = datetime(2026, 12, 18), 500
    ta = "Découvrez notre nouvelle offre internet."
    tb = "🎁 Jeu concours ! Commentez et taguez un ami pour gagner un smartphone 📱 شارك واربح معانا"
    a, b = Pr.predict(ta, typical, when), Pr.predict(tb, typical, when)

    def box(r, title, text, step, acc):
        return (f'<div class="card tile" data-step="{step}" style="--accent:{acc}"><div class="qbadge">{title}</div>'
                f'<p dir="auto" style="margin:18px 0 22px;font-size:25px">« {html.escape(text)} »</p>'
                f'<div class="exv">{n(r["interactions"])}<small> interactions estimées</small></div>'
                f'<div class="exl">{pct(r["ratio"])} de l\'habitude · P(viral) <b>{pct(r["score"])}</b> · meilleure heure <b>{r["best_hour"]} h</b></div></div>')
    return sl(DEPLOY, head("Exemple", "Deux brouillons, <em>deux destins</em>",
                           f"Page à {typical} interactions habituelles · vendredi 18 décembre 2026")
              + body('<div class="grid2">' + box(a, "Brouillon A", ta, 1, "#7b8494") + box(b, "Brouillon B", tb, 2, DATA) + "</div>"))


# ============================================================================ document
CSS = r"""*{box-sizing:border-box;margin:0;padding:0}
:root{--spring:cubic-bezier(.34,1.56,.64,1);--soft:cubic-bezier(.22,1,.36,1);--ink:#22293a;--muted:#6f7889;
 --blue:#2a78d6;--orange:#eb6834;--green:#1baf7a;--violet:#6250d6;--red:#e34948;--teal:#0e9aa7;--accent:var(--blue)}
html,body{height:100%;overflow:hidden;font-family:"Segoe UI Variable","Segoe UI",system-ui,-apple-system,Roboto,"Helvetica Neue",Arial,sans-serif;color:var(--ink);
 background:linear-gradient(135deg,#eef2fc 0%,#f6f3fb 45%,#fbf3ee 100%)}
.blob{position:fixed;border-radius:50%;filter:blur(70px);opacity:.55;z-index:0;animation:float 18s ease-in-out infinite alternate}
.blob.b1{width:520px;height:520px;background:#c9dbff;left:-120px;top:-140px}
.blob.b2{width:460px;height:460px;background:#ffd9c7;right:-120px;bottom:-160px;animation-delay:-6s}
.blob.b3{width:380px;height:380px;background:#cdeedd;right:22%;top:-160px;animation-delay:-11s}
@keyframes float{to{transform:translate(60px,40px) scale(1.12)}}
#stage{position:absolute;left:50%;top:50%;width:1600px;height:900px;transform-origin:center;z-index:1}
.slide{position:absolute;inset:0;padding:52px 72px 66px;display:flex;flex-direction:column;opacity:0;pointer-events:none;transform:scale(1.04) translateY(26px);filter:blur(8px);
 transition:opacity .55s var(--soft),transform .75s var(--spring),filter .55s var(--soft)}
.slide.active{opacity:1;pointer-events:auto;transform:none;filter:none}
.slide.leaving{opacity:0;transform:scale(.94) translateY(-18px);filter:blur(6px)}
.pop{opacity:0;transform:translateY(28px) scale(.92)}
.slide.active .pop{animation:popin .8s var(--spring) forwards;animation-delay:calc(var(--i,0)*110ms + 150ms)}
@keyframes popin{to{opacity:1;transform:none}}
[data-step]{opacity:0;transform:scale(.6) translateY(16px);transition:opacity .45s var(--soft),transform .7s var(--spring)}
[data-step].on{opacity:1;transform:none}
tr[data-step]{transform:translateX(-30px) scale(1)}tr[data-step].on{transform:none}
.kicker{display:inline-flex;align-items:center;gap:10px;font-size:19px;font-weight:600;color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,white);
 padding:7px 18px;border-radius:999px;margin-bottom:14px;align-self:flex-start}
.kicker:before{content:"";width:9px;height:9px;border-radius:50%;background:var(--accent)}
h2.t{font-size:46px;font-weight:750;letter-spacing:-.5px;line-height:1.08;margin-bottom:22px}
h2.t em{font-style:normal;color:var(--accent)}
.sub{font-size:24px;color:var(--muted);margin:-10px 0 18px;line-height:1.35}
.cbody{flex:1;display:flex;flex-direction:column;justify-content:center;min-height:0;padding-bottom:22px}
.card{background:rgba(255,255,255,.82);backdrop-filter:blur(10px);border-radius:30px;box-shadow:0 18px 50px -18px rgba(40,50,90,.28),0 2px 6px rgba(40,50,90,.06);padding:26px 30px}
/* figures */
.figwide{padding:14px;border-radius:28px;text-align:center}
.figwide img{max-width:100%;display:inline-block;border-radius:16px;vertical-align:middle}
.bubrow{display:grid;gap:18px;margin-top:20px}
.figrow{display:flex;gap:34px;align-items:flex-start}
.figcard{position:relative;flex-shrink:0;padding:14px;border-radius:30px}
.figcard img{width:100%;display:block;border-radius:18px}
.mk{position:absolute;width:48px;height:48px;margin:-24px 0 0 -24px;border-radius:50%;background:var(--accent);color:#fff;font-weight:800;font-size:22px;
 display:flex;align-items:center;justify-content:center;border:4px solid #fff;box-shadow:0 8px 20px -6px rgba(0,0,0,.35);z-index:2}
.mk:after{content:"";position:absolute;inset:-4px;border-radius:50%;border:3px solid var(--accent);opacity:0}
.mk.now:after{animation:ring 1.6s ease-out infinite}
@keyframes ring{0%{transform:scale(1);opacity:.7}100%{transform:scale(2.2);opacity:0}}
.bubbles{flex:1;display:flex;flex-direction:column;gap:16px;padding-top:6px}
.bub{display:flex;gap:16px;align-items:flex-start;background:rgba(255,255,255,.9);border-radius:24px;padding:16px 22px;font-size:22px;line-height:1.32;
 box-shadow:0 12px 30px -14px rgba(40,50,90,.3);border:2px solid transparent}
.bub b.n{flex-shrink:0;width:38px;height:38px;border-radius:50%;background:var(--accent);color:#fff;display:flex;align-items:center;justify-content:center;font-size:19px}
.bub.on:not(.now){opacity:.62}
.bub.now{border-color:color-mix(in srgb,var(--accent) 45%,white)}
.bub strong{color:var(--accent)}
.note{font-size:18px;color:var(--muted);margin-top:14px}
/* sections */
.section{display:flex;flex-direction:column;justify-content:center;height:100%;padding-left:40px}
.section .num{font-size:200px;font-weight:800;line-height:.9;color:color-mix(in srgb,var(--accent) 16%,transparent);margin-bottom:-36px}
.section .phase{font-size:22px;font-weight:700;color:var(--accent);letter-spacing:2px;text-transform:uppercase;margin-bottom:10px}
.section h1{font-size:84px;font-weight:800;letter-spacing:-1.5px;line-height:1.02}
.section p{font-size:30px;color:var(--muted);margin-top:20px;max-width:1100px}
/* titre */
.hero{display:flex;flex-direction:column;justify-content:center;height:100%;padding-left:30px}
.hero .inst{font-size:21px;color:var(--muted)}
.hero h1{font-size:86px;font-weight:800;letter-spacing:-2px;line-height:1.04;margin:26px 0 22px}
.hero h1 span{background:linear-gradient(90deg,var(--blue),var(--violet) 55%,var(--orange));-webkit-background-clip:text;background-clip:text;color:transparent}
.hero .who{display:flex;gap:18px;margin-top:40px;flex-wrap:wrap}
.chip{background:#fff;border-radius:999px;padding:12px 24px;font-size:21px;box-shadow:0 10px 26px -12px rgba(40,50,90,.3)}
.chip b{color:var(--accent);margin-right:8px}
/* grands chiffres */
.big3{display:grid;grid-template-columns:repeat(3,1fr);gap:30px;margin-top:10px}
.bign{text-align:center;padding:64px 20px}
.bign .v{font-size:112px;font-weight:800;color:var(--accent);line-height:1;font-variant-numeric:tabular-nums}
.bign .v .pre,.bign .v .suf{font-size:.55em}
.bign .l{font-size:26px;color:var(--muted);margin-top:14px;line-height:1.3}
.bign .l small{font-size:20px}
/* statement */
.state{display:flex;flex-direction:column;justify-content:center;height:100%;align-items:center;text-align:center}
.state .q{font-size:62px;font-weight:750;line-height:1.18;max-width:1300px;letter-spacing:-.8px}
.state .q mark{background:linear-gradient(transparent 58%,color-mix(in srgb,var(--accent) 30%,white) 58%);color:inherit;padding:0 6px;border-radius:6px}
.state .s{font-size:28px;color:var(--muted);margin-top:28px;max-width:1150px;line-height:1.4}
/* sims */
.simcard{padding:14px;border-radius:30px;display:inline-block;flex-shrink:0}
canvas.sim{display:block;border-radius:22px;background:#fbfcfe}
.live{display:inline-flex;align-items:center;gap:8px;font-size:16px;font-weight:700;color:var(--red);margin-left:14px;vertical-align:middle}
.live:before{content:"";width:10px;height:10px;border-radius:50%;background:var(--red);animation:blink 1.2s infinite}
@keyframes blink{50%{opacity:.25}}
/* barres */
.bars{display:flex;flex-direction:column;gap:22px}
.brow{display:grid;grid-template-columns:var(--lw,440px) 1fr 140px;align-items:center;gap:18px;font-size:26px}
.brow small{color:var(--muted);font-size:.8em}
.btrack{height:44px;background:#eef1f6;border-radius:999px;overflow:hidden}
.btrack i{display:block;height:100%;width:0;border-radius:999px;background:var(--c,var(--accent));transition:width 1.1s var(--spring)}
.brow.on .btrack i,.slide.active .bars.auto .btrack i,.on .bars.grow .btrack i{width:var(--w)}
.bars.grow .brow:nth-child(2) i{transition-delay:.15s}.bars.grow .brow:nth-child(3) i{transition-delay:.3s}
.brow .val{font-weight:750;font-size:30px;font-variant-numeric:tabular-nums}
.bars.small{gap:14px}.bars.small .brow{font-size:21px}.bars.small .btrack{height:34px}.bars.small .val{font-size:25px}
.bars.grow .brow{opacity:1;transform:none}
/* divers */
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:30px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}
.tgrid{display:grid;gap:26px}
.tile{padding:34px 34px}
.tile h3{font-size:31px;margin-bottom:10px;color:var(--accent)}
.tile p{font-size:23px;line-height:1.4;color:#3c4456}
.ico{width:66px;height:66px;border-radius:22px;display:flex;align-items:center;justify-content:center;font-size:28px;font-weight:800;color:#fff;background:var(--accent);margin-bottom:16px}
.flow{display:flex;align-items:center;gap:14px;justify-content:center;margin-top:10px}
.flow .st{background:#fff;border-radius:24px;padding:26px 26px;font-size:27px;font-weight:650;box-shadow:0 12px 30px -14px rgba(40,50,90,.3);text-align:center}
.flow .st small{display:block;font-size:18px;color:var(--muted);font-weight:500;margin-top:6px}
.flow .ar{font-size:44px;color:var(--accent);font-weight:800}
.term{background:#1e2533;color:#dbe6f5;font-family:Consolas,"Cascadia Mono",monospace;font-size:21px;line-height:1.65;padding:26px 30px;border-radius:24px;white-space:pre}
.term .c{color:#8fd19e}.term .o{color:#ffb38a}
.qcard{padding:44px 54px;border-radius:34px;border-left:12px solid var(--accent)}
.qbadge{display:inline-flex;align-items:center;gap:10px;font-size:21px;font-weight:800;color:#fff;background:var(--accent);border-radius:999px;padding:8px 22px}
.qtext{font-size:31px;line-height:1.5;margin:24px 0 30px;color:#2a3142}
.qtext mark{background:color-mix(in srgb,var(--accent) 17%,white);color:inherit;border-radius:8px;padding:1px 6px}
.focus{display:flex;flex-wrap:wrap;gap:14px;align-items:center}
.focus .lbl{font-weight:800;color:var(--muted);font-size:18px;text-transform:uppercase;letter-spacing:1.5px;margin-right:6px}
.focus .fc{background:#fff;border:2px solid color-mix(in srgb,var(--accent) 35%,white);border-radius:999px;padding:9px 22px;font-size:22px;font-weight:650}
.recap{list-style:none;display:flex;flex-direction:column;gap:16px}
.recap li{display:flex;gap:18px;align-items:flex-start;background:rgba(255,255,255,.92);border-radius:22px;padding:18px 26px;font-size:26px;line-height:1.36;box-shadow:0 12px 30px -16px rgba(40,50,90,.3)}
.recap li:before{content:"✓";flex-shrink:0;width:38px;height:38px;border-radius:50%;background:var(--accent);color:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;font-size:20px;margin-top:-1px}
.recap li b{color:var(--accent)}
.pctab{width:100%;border-collapse:separate;border-spacing:0 14px;font-size:24px}
.pctab th{font-size:26px;padding:14px 22px;color:#fff;text-align:left}
.pctab th.pro{background:#1baf7a;border-radius:20px 0 0 20px}.pctab th.con{background:#e34948;border-radius:0 20px 20px 0}
.pctab td{vertical-align:top;padding:0 8px;width:50%}
.pctab td>div{background:rgba(255,255,255,.92);border-radius:18px;padding:16px 22px;line-height:1.35;box-shadow:0 10px 24px -16px rgba(40,50,90,.35)}
.pctab td.p>div{border-left:6px solid #1baf7a}.pctab td.c>div{border-left:6px solid #e34948}
.wbox h4{font-size:22px;margin-bottom:12px}
.wchip{display:inline-block;margin:5px 6px 5px 0;padding:6px 16px;border-radius:999px;font-size:21px;font-weight:650}
.wchip.up{background:#dcf5ea;color:#0f7a4f}.wchip.dn{background:#fde4e4;color:#b42d2a}
.exv{font-size:64px;font-weight:800;color:var(--accent);line-height:1}.exv small{font-size:22px;color:var(--muted);font-weight:600}
.exl{font-size:21px;color:#3c4456;margin-top:12px}
/* UI */
#prog{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);width:min(560px,60vw);height:8px;background:rgba(255,255,255,.7);border-radius:99px;z-index:5;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.06)}
#prog i{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--violet),var(--orange));transition:width .6s var(--spring)}
#cnt{position:fixed;right:22px;bottom:12px;background:#fff;border-radius:99px;padding:6px 16px;font-size:15px;font-weight:700;color:var(--muted);z-index:5;box-shadow:0 6px 16px -8px rgba(0,0,0,.3)}
#crisp{position:fixed;left:22px;top:16px;display:flex;gap:6px;z-index:5}
#crisp span{width:34px;height:8px;border-radius:99px;background:rgba(0,0,0,.08);transition:background .4s,width .4s var(--spring)}
#crisp span.on{width:56px}
#nav{position:fixed;left:22px;bottom:10px;display:flex;gap:10px;z-index:5;opacity:0;transition:opacity .4s}
body.ui #nav{opacity:1}
#nav button{width:46px;height:46px;border-radius:50%;border:0;background:#fff;box-shadow:0 8px 20px -8px rgba(0,0,0,.35);font-size:18px;cursor:pointer;color:var(--ink);transition:transform .3s var(--spring)}
#nav button:hover{transform:scale(1.12)}
#help{position:fixed;left:50%;top:16px;transform:translateX(-50%);background:#fff;border-radius:99px;padding:8px 20px;font-size:14px;color:var(--muted);z-index:5;opacity:0;transition:opacity .5s;box-shadow:0 6px 16px -8px rgba(0,0,0,.3)}
body.ui #help{opacity:1}
@media print{
 @page{size:1600px 900px;margin:0}
 html,body{overflow:visible;height:auto;background:#f4f5fb}
 .blob,#prog,#cnt,#nav,#help,#crisp{display:none}
 #stage{position:static;transform:none!important}
 .slide{position:relative;opacity:1;transform:none;filter:none;width:1600px;height:900px;page-break-after:always;break-after:page}
 .pop,[data-step]{opacity:1!important;transform:none!important;animation:none!important}
 .btrack i{width:var(--w)!important}
}"""

JS = r"""
const COL={ink:'#22293a',muted:'#6f7889',blue:'#2a78d6',orange:'#eb6834',green:'#1baf7a',violet:'#6250d6',red:'#e34948',teal:'#0e9aa7'};
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),ease=u=>1-Math.pow(1-u,3);
const spring=u=>{u=clamp(u,0,1);return 1-Math.cos(u*Math.PI*2.5)*Math.exp(-u*5)};
function rr(c,x,y,w,h,r){c.beginPath();c.moveTo(x+r,y);c.arcTo(x+w,y,x+w,y+h,r);c.arcTo(x+w,y+h,x,y+h,r);c.arcTo(x,y+h,x,y,r);c.arcTo(x,y,x+w,y,r);c.closePath()}
function txt(c,s,x,y,o={}){c.font=`${o.w||600} ${o.s||18}px "Segoe UI",system-ui,sans-serif`;c.fillStyle=o.c||COL.ink;c.textAlign=o.a||'center';c.textBaseline='middle';c.fillText(s,x,y)}
function dot(c,x,y,r,col){c.beginPath();c.arc(x,y,r,0,7);c.fillStyle=col;c.fill()}
function makeSim(cv,factory){const W=+cv.dataset.w,H=+cv.dataset.h,dpr=Math.max(2,devicePixelRatio||1);cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+'px';cv.style.height=H+'px';
 const c=cv.getContext('2d');let sim=factory(),raf=0,t=0,last=0;
 function frame(ts){const dt=last?Math.min(.05,(ts-last)/1000):0;last=ts;t+=dt;c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,H);sim.draw(c,t,dt,W,H);raf=requestAnimationFrame(frame)}
 return{start(){if(!raf){last=0;raf=requestAnimationFrame(frame)}},stop(){cancelAnimationFrame(raf);raf=0}}}
const SIMS={};
/* ---------- cycle CRISP-DM ---------- */
SIMS.crisp=()=>{const P=[['Compréhension','du métier',COL.blue],['Compréhension','des données',COL.orange],['Préparation','des données',COL.green],
  ['Modélisation','',COL.violet],['Évaluation','',COL.red],['Déploiement','',COL.teal]];
 return{draw(c,t,dt,W,H){const cx=W/2,cy=H/2,R=Math.min(W,H)/2-92,per=2.4,k=Math.floor(t/per)%6,u=(t%per)/per;
  const ang=i=>-Math.PI/2+i*Math.PI/3,pos=i=>[cx+R*Math.cos(ang(i)),cy+R*Math.sin(ang(i))];
  c.save();c.beginPath();c.arc(cx,cy,R,0,7);c.strokeStyle='#dfe4ec';c.lineWidth=5;c.setLineDash([3,13]);c.lineDashOffset=-t*30;c.stroke();c.restore();
  const a0=ang(k),a1=a0+ease(u)*Math.PI/3;c.beginPath();c.arc(cx,cy,R,a0,a1);c.strokeStyle=P[k][2];c.lineWidth=7;c.lineCap='round';c.stroke();
  // retours (fleches internes)
  const chord=(i,j,col,off)=>{const[a,b]=pos(i),[e,f]=pos(j);const mx=(a+e)/2*.62+cx*.38,my=(b+f)/2*.62+cy*.38;
   c.save();c.setLineDash([8,8]);c.lineDashOffset=-t*off;c.beginPath();c.moveTo(a,b);c.quadraticCurveTo(mx,my,e,f);c.strokeStyle=col;c.lineWidth=2.5;c.globalAlpha=.55;c.stroke();c.restore()};
  chord(1,0,COL.orange,20);chord(3,2,COL.violet,20);chord(4,0,COL.red,30);
  rr(c,cx-86,cy-46,172,92,28);c.fillStyle='#fff';c.fill();c.strokeStyle='#e3e7ee';c.lineWidth=2;c.stroke();
  txt(c,'Données',cx,cy-12,{s:22,w:800});txt(c,'posts Facebook',cx,cy+18,{s:15,c:COL.muted});
  dot(c,cx+R*Math.cos(a1),cy+R*Math.sin(a1),9,P[k][2]);
  for(let i=0;i<6;i++){const[x,y]=pos(i),act=i===k,s=act?1+.1*spring(u*2.5):1,r=70*s;
   if(act){const pr=(t*1.2)%1;c.beginPath();c.arc(x,y,r+pr*26,0,7);c.strokeStyle=P[i][2];c.globalAlpha=1-pr;c.lineWidth=3;c.stroke();c.globalAlpha=1}
   c.save();c.shadowColor='rgba(40,50,90,.22)';c.shadowBlur=18;c.shadowOffsetY=6;c.beginPath();c.arc(x,y,r,0,7);c.fillStyle=act?P[i][2]:'#fff';c.fill();c.restore();
   c.beginPath();c.arc(x,y,r,0,7);c.strokeStyle=P[i][2];c.lineWidth=3;c.stroke();
   const fg=act?'#fff':COL.ink;txt(c,String(i+1),x,y-(P[i][1]?30:20),{s:20,w:800,c:act?'#fff':P[i][2]});
   txt(c,P[i][0],x,y+(P[i][1]?0:8),{s:15.5,w:750,c:fg});if(P[i][1])txt(c,P[i][1],x,y+22,{s:15.5,w:650,c:fg})}
 }}};
/* ---------- validation temporelle glissante ---------- */
SIMS.folds=()=>({draw(c,t,dt,W,H){const X0=210,X1=W-60,per=3,k=Math.floor(t/per)%4,u=(t%per)/per,X=v=>X0+v*(X1-X0);
  txt(c,'historique de chaque page →',X0,26,{a:'left',s:17,w:700,c:COL.muted});
  for(let v=0;v<=10;v++){txt(c,v*10+' %',X(v/10),56,{s:14,c:COL.muted});c.fillStyle='#e8ecf2';c.fillRect(X(v/10)-1,68,2,H-120)}
  for(let i=0;i<4;i++){const y=96+i*72,s=.6+.1*i,act=i===k;c.globalAlpha=act?1:.32;
   txt(c,'Période '+(i+1),30,y+22,{a:'left',s:22,w:800,c:act?COL.ink:COL.muted});
   rr(c,X(0),y,X1-X0,44,22);c.fillStyle='#eef1f6';c.fill();
   const g=act?ease(clamp(u/.45,0,1)):1;c.save();rr(c,X(0),y,X1-X0,44,22);c.clip();
   c.fillStyle=COL.blue;c.fillRect(X(0),y,(X(s)-X(0))*g,44);
   if(g>=1){c.fillStyle='#8fbaf0';c.fillRect(X(s*.8),y,X(s)-X(s*.8),44);
     const p=act?clamp((u-.45)/.2,0,1):1;c.fillStyle=COL.orange;c.fillRect(X(s),y,(X(s+.1)-X(s))*p,44)}
   c.restore();
   if(g>.5)txt(c,'apprentissage',X(s*.4),y+22,{s:17,w:750,c:'#fff'});
   if(g>=1&&(X(s)-X(s*.8))>60)txt(c,'valid.',X(s*.9),y+22,{s:14,w:750,c:'#1b4f94'});
   if(g>=1)txt(c,'test',X(s+.05),y+22,{s:17,w:800,c:'#fff'});c.globalAlpha=1}
  const y=H-30;[[COL.blue,'apprentissage (tout le passé)'],['#8fbaf0','validation interne : réglage des hyperparamètres'],[COL.orange,'test : le futur, jamais vu'],['#eef1f6','non utilisé']]
   .reduce((x,[col,l])=>{rr(c,x,y-9,18,18,6);c.fillStyle=col;c.fill();txt(c,l,x+28,y,{a:'left',s:16,w:650,c:COL.muted});c.font='650 16px Segoe UI';return x+60+c.measureText(l).width},X0);
 }});

const S=[...document.querySelectorAll('.slide')];let cur=0;const running=new Map();
const PH=[...document.querySelectorAll('#crisp span')];
function maxStep(sl){let m=0;sl.querySelectorAll('[data-step]').forEach(e=>m=Math.max(m,+e.dataset.step));return m}
function setStep(sl,n){sl.dataset.at=n;sl.querySelectorAll('[data-step]').forEach(e=>{const k=+e.dataset.step;e.classList.toggle('on',k<=n);e.classList.toggle('now',k===n)})}
function fit(){const s=Math.min(innerWidth/1600,innerHeight/900)*.98;document.getElementById('stage').style.transform=`translate(-50%,-50%) scale(${s})`}
function sims(sl,on){sl.querySelectorAll('canvas.sim').forEach(cv=>{let s=running.get(cv);if(!s){s=makeSim(cv,SIMS[cv.dataset.sim]);running.set(cv,s)}on?setTimeout(()=>{if(S[cur]===sl)s.start()},350):s.stop()})}
function counts(sl){sl.querySelectorAll('.count').forEach(el=>{const to=+el.dataset.to,dec=+el.dataset.dec||0,t0=performance.now(),d=1500;
  (function f(ts){const u=Math.min(1,(ts-t0)/d),e=1-Math.pow(1-u,4);el.textContent=(to*e).toLocaleString('fr-FR',{minimumFractionDigits:dec,maximumFractionDigits:dec});if(u<1&&S[cur]===sl)requestAnimationFrame(f)})(t0)})}
function show(n,atEnd){cur=n;const sl=S[cur];setStep(sl,atEnd?maxStep(sl):0);void sl.offsetWidth;sl.classList.add('active');sims(sl,true);counts(sl);
  document.querySelector('#prog i').style.width=((cur+1)/S.length*100)+'%';document.getElementById('cnt').textContent=(cur+1)+' / '+S.length;
  const acc=getComputedStyle(sl).getPropertyValue('--accent'),ph=+sl.dataset.phase;document.documentElement.style.setProperty('--accent',acc);
  PH.forEach((p,i)=>{p.classList.toggle('on',i+1===ph);p.style.background=i+1<=ph?p.dataset.c:''});history.replaceState(null,'','#'+(cur+1))}
function go(n,atEnd=false){n=Math.max(0,Math.min(S.length-1,n));if(n===cur&&S[cur].classList.contains('active'))return;
  const old=S[cur];old.classList.remove('active');old.classList.add('leaving');sims(old,false);setTimeout(()=>old.classList.remove('leaving'),600);show(n,atEnd)}
function next(){const sl=S[cur],a=+sl.dataset.at||0;if(a<maxStep(sl))setStep(sl,a+1);else go(cur+1)}
function prev(){const sl=S[cur],a=+sl.dataset.at||0;if(a>0)setStep(sl,a-1);else go(cur-1,true)}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' ','Enter','ArrowDown'].includes(e.key)){e.preventDefault();next()}
  else if(['ArrowLeft','PageUp','Backspace','ArrowUp'].includes(e.key)){e.preventDefault();prev()}
  else if(e.key==='Home')go(0);else if(e.key==='End')go(S.length-1,true);
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});
let tx=null;addEventListener('touchstart',e=>tx=e.touches[0].clientX,{passive:true});
addEventListener('touchend',e=>{if(tx===null)return;const d=e.changedTouches[0].clientX-tx;if(Math.abs(d)>50)(d<0?next:prev)();tx=null});
document.getElementById('stage').addEventListener('click',e=>{(e.clientX>innerWidth*0.3?next:prev)()});
document.getElementById('bp').onclick=e=>{e.stopPropagation();prev()};document.getElementById('bn').onclick=e=>{e.stopPropagation();next()};
let ut;function ui(){document.body.classList.add('ui');clearTimeout(ut);ut=setTimeout(()=>document.body.classList.remove('ui'),2600)}
addEventListener('mousemove',ui);addEventListener('resize',fit);fit();ui();
S.forEach(s=>setStep(s,0));show(Math.max(0,Math.min(S.length-1,(parseInt(location.hash.slice(1))||1)-1)),false);
"""

def document(slides: list[str]) -> str:
    # numéro de phase de chaque diapositive (pour la frise en haut à gauche) : suit les séparateurs de section
    out, ph = [], 0
    for s in slides:
        if 'class="section"' in s:
            ph = int(s.split('class="num pop" style="--i:0">')[1][:2])
        if "Merci <span>" in s or "Ce que l'on <em>retient</em>" in s or "Perspectives" in s or ("définition de la cible</mark>" in s):
            ph = 0
        out.append(s.replace('<section class="slide"', f'<section class="slide" data-phase="{ph}"', 1))
    cols = [BIZ, DATA, PREP, MODEL, EVAL, DEPLOY]
    crisp = "".join(f'<span data-c="{c}"></span>' for c in cols)
    return ('<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(P.TITLE)} · CRISP-DM</title><style>{CSS}</style></head><body>'
            '<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>'
            f'<div id="crisp">{crisp}</div><div id="stage">' + "".join(out) + "</div>"
            '<div id="prog"><i></i></div><div id="cnt"></div>'
            '<div id="nav"><button id="bp" aria-label="précédent">◀</button><button id="bn" aria-label="suivant">▶</button></div>'
            '<div id="help">← → ou clic : avancer / reculer · F : plein écran · Ctrl+P : PDF</div>'
            f"<script>{JS}</script></body></html>")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    S = build()
    OUT.write_text(document(S), encoding="utf-8")
    print(f"{len(S)} diapositives -> {OUT}  ({OUT.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
