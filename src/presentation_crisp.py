"""Présentation animée qui suit pas à pas le Guide du projet (reports/Guide_du_projet.pdf), chapitre par chapitre.

    python -m src.presentation_crisp   # -> reports/presentation_crisp.html (fichier autonome)

Chaque chapitre du guide devient une partie de la présentation, avec ses figures (reports/figures/guide_fr/)
et sa phase CRISP-DM (frise de couleurs en haut à gauche).
Style et moteur (cartes, animations, révélations pas à pas) : repris de src/presentation_crisp_v1.py.
Navigation : flèches / espace / clic, F = plein écran, Ctrl+P = PDF.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.presentation_crisp_v1 import (CSS as BASE_CSS, JS, body, bub, bubs, counter, file_uri, head,  # noqa: E402
                                       recap, sl, statement, tiles)

AUTHORS = "Prénom NOM & Prénom NOM"   # <- vos noms
SUPERVISOR = ""                       # <- encadrant(e) ; vide = masqué
OUT = ROOT / "reports" / "presentation_crisp.html"
G = ROOT / "reports" / "figures" / "guide_fr"

# phases CRISP-DM : (numéro, nom, couleur)
BIZ = (1, "Compréhension du métier", "#2a78d6")
DATA = (2, "Compréhension des données", "#eb6834")
PREP = (3, "Préparation des données", "#1baf7a")
MODEL = (4, "Modélisation", "#6250d6")
EVAL = (5, "Évaluation", "#e34948")
DEPLOY = (6, "Déploiement", "#0e9aa7")
NONE = (0, "", "#6250d6")

SLIDES: list[tuple[int, str]] = []
PH = NONE


def add(h: str):
    SLIDES.append((PH[0], h))


def acc() -> str:
    return PH[2]


def img(name: str) -> str:
    return file_uri(G / name)


def aspect(name: str) -> float:
    w, h = Image.open(G / name).size
    return w / h


# ----------------------------------------------------------------------------- gabarits
def chapter(num: int, title: str, text: str, phase):
    global PH
    PH = phase
    tag = f" · CRISP-DM : {phase[1]}" if phase[0] else " · Bilan"
    add(sl(acc(), f'<div class="section"><div class="num pop" style="--i:0">{num:02d}</div>'
                  f'<div class="phase pop" style="--i:1">Chapitre {num}{tag}</div>'
                  f'<h1 class="pop" style="--i:2">{title}</h1><p class="pop" style="--i:3">{text}</p></div>'))


def kick(ch, label: str) -> str:
    return f"{ch} · {label}"


def wide(kicker, title, name, items, sub="", h=440, note=""):
    cols = len(items)
    add(sl(acc(), head(kicker, title, sub) + body(
        f'<div class="card figwide pop" style="--i:2"><img src="{img(name)}" style="max-height:{h}px"></div>'
        f'<div class="bubrow" style="grid-template-columns:repeat({cols},1fr)">'
        + "".join(bub(i + 1, t, i + 1) for i, t in enumerate(items)) + "</div>"
        + (f'<p class="note pop" style="--i:3">{note}</p>' if note else ""))))


def side(kicker, title, name, items, sub="", hmax=600, wmax=900, marks=None, extra=""):
    w = int(min(wmax, hmax * aspect(name)))
    mk = "".join(f'<div class="mk" data-step="{i + 1}" style="left:{x}%;top:{y}%">{i + 1}</div>' for i, (x, y) in enumerate(marks or []))
    add(sl(acc(), head(kicker, title, sub) + body(
        f'<div class="figrow"><div class="card figcard pop" style="--i:2;width:{w}px"><img src="{img(name)}">{mk}</div>'
        f'<div style="flex:1;display:flex;flex-direction:column;gap:16px">{bubs(items)}{extra}</div></div>')))


def table(heads, rows, widths=None, small=False):
    cols = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in heads)
    tr = "".join(f'<tr data-step="{k + 1}">' + "".join(f"<td><div>{c}</div></td>" for c in r) + "</tr>" for k, r in enumerate(rows))
    return f'<table class="gtab{" sm" if small else ""}"><colgroup>{cols}</colgroup><tr>{th}</tr>{tr}</table>'


def flow(steps, start=1, arrow="➜"):
    out = []
    for k, (t, s) in enumerate(steps):
        if k:
            out.append(f'<div class="ar" data-step="{start + k}">{arrow}</div>')
        out.append(f'<div class="st" data-step="{start + k}">{t}<small>{s}</small></div>')
    return '<div class="flow">' + "".join(out) + "</div>"


# ============================================================================= contenu (ordre du guide)
def build():
    global PH
    # ------------------------------------------------------------- couverture
    PH = NONE
    sup = f'<div class="chip"><b>Encadrant(e)</b>{SUPERVISOR}</div>' if SUPERVISOR else ""
    add(sl(acc(), '<div class="hero"><div class="inst pop" style="--i:0">Mini-projet Machine Learning · RT4 · Sujet 5 · CRISP-DM · INSAT 2026/2027</div>'
                  '<h1 class="pop" style="--i:1">Prédire les <span>tendances</span> et<br><span>l\'engagement</span> des pages<br>Facebook tunisiennes</h1>'
                  f'<div class="who pop" style="--i:2"><div class="chip"><b>Réalisé par</b>{html.escape(AUTHORS)}</div>{sup}</div></div>'))
    add(sl(acc(), head("Le projet en chiffres", "Une chaîne complète, <em>sur des données réelles</em>") + body(
        '<div class="big4">'
        + counter(5230, "posts collectés sur 15 sources Facebook", i=2)
        + counter(3870, "posts propres utilisés pour la modélisation", i=3, acc=PREP[2])
        + counter(18, "modèles comparés en validation temporelle", i=4, acc=DATA[2])
        + counter(0.72, "ROC AUC pour « ce post sera-t-il viral ? »", dec=2, i=5, acc=EVAL[2]) + "</div>")))
    chap = [(1, "Le projet en un coup d'œil", BIZ), (2, "Collecte des données (web scraping)", DATA), (3, "Nettoyage des données", PREP),
            (4, "Conception de la cible", PREP), (5, "Ingénierie des variables", PREP), (6, "Analyse exploratoire : les tendances", DATA),
            (7, "Pertinence des variables", DATA), (8, "Construction des modèles", MODEL), (9, "Choix du meilleur modèle", MODEL),
            (10, "Résultats et métriques", EVAL), (11, "Ce qui fait l'engagement", EVAL), (12, "Déploiement : l'application en temps réel", DEPLOY),
            (13, "Limites et perspectives", NONE)]
    items = "".join(f'<div class="som pop" style="--i:{2 + k // 2};--accent:{p[2]}"><b>{n}</b><span>{t}</span><em>{p[1] or "Bilan"}</em></div>'
                    for k, (n, t, p) in enumerate(chap))
    add(sl(acc(), head("Sommaire", "Le plan du <em>guide du projet</em>") + body(
        f'<div class="somgrid">{items}<div class="som pop" style="--i:9;--accent:#7b8494"><b>A</b><span>Tout reproduire</span><em>Annexe</em></div></div>')))

    # ------------------------------------------------------------- 1
    chapter(1, "Le projet en un coup d'œil", "Que veut-on prédire, pour qui, et comment ?", BIZ)
    c = "Ch. 1"
    add(sl(acc(), head(kick(c, "L'objectif"), "Prédire les performances d'un post <em>avant sa mise en ligne</em>") + body(
        '<div class="card qcard pop" style="--i:2"><div class="qbadge">Objectif</div>'
        '<div class="qtext">Prédire les <mark>réactions, commentaires, partages</mark> et la <mark>probabilité de devenir virale</mark> '
        'd\'une publication Facebook, afin que les marques et médias tunisiens (Ooredoo, Tunisie Telecom, Délice…) choisissent '
        'le <mark>meilleur moment, la bonne longueur, le ton et les mots-clés</mark>.</div>'
        '<div class="focus"><span class="lbl">Méthode</span><span class="fc">CRISP-DM</span><span class="fc">web scraping</span>'
        '<span class="fc">validation temporelle</span><span class="fc">application temps réel</span></div></div>')))
    add(sl(acc(), head(kick(c, "Méthodologie"), "CRISP-DM : <em>chaque chapitre</em> a sa place dans le cycle") + body(
        '<div class="figrow" style="align-items:center"><div class="simcard card pop" style="--i:2">'
        '<canvas class="sim" data-sim="crisp" data-w="620" data-h="600"></canvas></div>' + bubs([
            "<strong>Métier</strong> : chapitre 1",
            "<strong>Données</strong> : collecte (2), exploration (6), pertinence (7)",
            "<strong>Préparation</strong> : nettoyage (3), cible (4), variables (5)",
            "<strong>Modélisation</strong> : construction (8), choix du modèle (9)",
            "<strong>Évaluation</strong> : résultats (10), ce qui fait l'engagement (11)",
            "<strong>Déploiement</strong> : application en temps réel (12)"]) + "</div>")))
    add(sl(acc(), head(kick(c, "La chaîne complète"), "Six étapes, <em>du scraping à l'application</em>") + body(
        '<div class="flow f6">' + "".join(
            (f'<div class="ar" data-step="{k + 1}">➜</div>' if k else "")
            + f'<div class="st" data-step="{k + 1}" style="--accent:{p[2]}"><i>ÉTAPE {k + 1}</i>{t}<small>{s}</small></div>'
            for k, (t, s, p) in enumerate([
                ("Scraping", "Playwright intercepte le JSON GraphQL de Facebook", DATA),
                ("Nettoyage", "doublons, compteurs instables, publicités re-publiées", PREP),
                ("Cible", "engagement en % de l'habitude de la page", PREP),
                ("Variables", "calendrier, texte, émotions, mots-clés, n-grammes", PREP),
                ("Modèles", "18 modèles, validation temporelle, optimisation", MODEL),
                ("Déploiement", "application web en direct + Streamlit", DEPLOY)])) + "</div>")))
    add(recap(kick(c, "Les idées clés"), "Les idées clés, <em>en une page</em>", [
        "On prédit l'<b>engagement relatif</b>, pas les nombres bruts : chaque post est comparé à la médiane des 20 posts précédents de sa page",
        "<b>Viral</b> = au moins 3× les interactions habituelles de la page : c'est le cas de <b>19,4 %</b> des posts",
        "Le modèle <b>ne sait jamais quelle page</b> a publié : il voit le texte, la date et le niveau habituel de la page",
        "On teste <b>toujours sur le futur</b> : 4 périodes successives (validation temporelle glissante)",
        "<b>18 modèles</b> comparés : les ensembles Ridge + gradient boosting l'emportent"], acc()))

    # ------------------------------------------------------------- 2
    chapter(2, "Collecte des données", "Aucun jeu de données public n'existe : nous avons construit notre propre scraper", DATA)
    c = "Ch. 2"
    add(sl(acc(), head(kick(c, "Pourquoi ne pas lire le HTML ?"), "Lire le <em>JSON GraphQL</em>, pas le HTML") + body(
        '<div class="grid2">'
        '<div class="card tile" data-step="1" style="--accent:#e34948"><div class="ico">✕</div><h3>Le HTML de Facebook</h3><p>Classes CSS '
        '<b>obfusquées</b> qui changent toutes les quelques semaines, presque rien d\'affiché aux visiteurs non connectés : un scraper HTML casserait sans arrêt.</p></div>'
        '<div class="card tile" data-step="2" style="--accent:#1baf7a"><div class="ico">✓</div><h3>L\'astuce : intercepter GraphQL</h3><p>Pendant le défilement, '
        'Facebook télécharge lui-même les posts en JSON depuis <b>/api/graphql/</b>. Un vrai Chromium piloté par <b>Playwright</b> écoute ces réponses '
        'et lit texte, date, réactions, commentaires, partages, type de média.</p></div></div>')))
    add(sl(acc(), head(kick(c, "Fonctionnement"), "Le scraper en <em>cinq temps</em>") + body(
        '<div style="display:grid;grid-template-columns:1.25fr 1fr;gap:28px;align-items:start">'
        '<div class="term pop" style="--i:2;font-size:17px;line-height:1.55"><span class="c"># scraper/social_scraper.py (simplifié)</span>\n'
        'def on_response(resp):\n    if "/graphql" in resp.url:\n        for payload in iter_json_payloads(resp.text()):\n'
        '            for post in extract_fb_posts(payload):   <span class="c"># __typename == "Story"</span>\n'
        '                collected[post["post_id"]] = post\n\ndef parse_fb_story(story):\n    return {<span class="o">"post_id"</span>, <span class="o">"published_at"</span> (heure de Tunis),\n'
        '            <span class="o">"text"</span>, <span class="o">"reactions"</span>, <span class="o">"comments"</span>,\n'
        '            <span class="o">"shares"</span>, <span class="o">"media_type"</span>, <span class="o">"url"</span>}</div>'
        + bubs(["<strong>Connexion</strong> manuelle une seule fois ; session gardée dans <code>.fb_session/</code>",
                "Défilement avec <strong>pauses aléatoires</strong>, un écouteur capte les réponses réseau",
                "Parcours <strong>récursif</strong> du JSON à la recherche des objets <code>Story</code>",
                "Arrêt après <strong>--max-posts</strong> ou avant une date (<strong>--since</strong>)",
                "Sauvegarde <strong>incrémentale</strong> ; les compteurs récents sont mis à jour"]) + "</div>")))
    side(kick(c, "Les 15 sources"), "<em>5 230 posts</em>, de septembre 2022 à décembre 2026", "01_sources.png", [
        "<strong>Médias</strong> : Mosaïque FM, Shems FM, Nessma, Jawhara FM",
        "<strong>Marques</strong> : Ooredoo, Orange, Tunisie Telecom, Délice, Zen, Tom, Lilas, Maestro, Judy, El Mazraa",
        "<strong>Groupe public</strong> : Mauvais Plan Tunisie",
        "Gris = collectés, bleu = conservés. Jawhara et Mosaïque : <strong>scrapés trop tôt</strong> (chapitre 3)"], hmax=470, wmax=880,
        extra='<div class="card eth" data-step="5"><b>Éthique</b> : contenus publics uniquement, collectés lentement ; aucune donnée personnelle des commentateurs.</div>')

    # ------------------------------------------------------------- 3
    chapter(3, "Nettoyage des données", "Quatre règles ont retiré 26 % des posts, chacune pour une raison précise", PREP)
    c = "Ch. 3"
    wide(kick(c, "L'entonnoir"), "De <em>5 230</em> à <em>3 870</em> posts", "02_funnel.png", [
        "<strong>−140</strong> doublons d'identifiant", "<strong>−613</strong> posts de moins de 3 jours",
        "<strong>−291</strong> publicités re-publiées", "<strong>−316</strong> premiers posts de chaque page"], h=470)
    add(sl(acc(), head(kick(c, "Les règles"), "Pourquoi <em>chaque règle</em> ?") + body(table(["Règle", "Retirés", "Pourquoi"], [
        ["<b>Identifiants en double</b>", "140", "Le même post capturé deux fois pendant le défilement ou un nouveau scraping"],
        ["<b>Posts de moins de 3 jours</b>", "613", "Leurs compteurs augmentaient encore : un post de 2 heures semble raté uniquement parce qu'il est jeune"],
        ["<b>Même texte re-publié</b> (1<sup>re</sup> copie gardée)", "291", "Des copies en apprentissage et en test seraient « reconnues » : scores gonflés (<b>fuite de données</b>)"],
        ["<b>Premiers posts de chaque page</b>", "316", "La cible a besoin des 20 posts précédents : pas encore d'historique"]],
        widths=["30%", "11%", "59%"]))))
    add(sl(acc(), head(kick(c, "Normalisation du texte"), "Arabe, français, darija, arabizi : <em>normalize_text()</em>") + body(
        '<div style="display:grid;grid-template-columns:1.25fr 1fr;gap:30px;align-items:start">'
        '<div class="term pop" style="--i:2"><span class="c"># variantes de lettres arabes unifiées, tashkil supprimé</span>\n'
        '<span class="ar">أ إ آ</span>  →  <span class="ar">ا</span>        <span class="ar">ة</span>  →  <span class="ar">ه</span>        '
        '<span class="ar">ى</span>  →  <span class="ar">ي</span>\n'
        '<span class="ar">أُحِبُّ</span>  →  <span class="ar">احب</span>\n'
        '<span class="c"># caractères stylisés ramenés à la normale (NFKC)</span>\n'
        '𝙁𝙧𝙞𝙙𝙖𝙮  →  friday\n'
        '<span class="c"># latin en minuscules, espaces normalisés</span>\n'
        '"Bonne   CHANCE"  →  "bonne chance"\n'
        '<span class="c"># darija en lettres latines conservée</span>\n'
        '3aychek, s7abek</div>'
        + bubs(["Les posts <strong>mélangent</strong> arabe, français, darija en lettres arabes et en lettres latines",
                "Les marques adorent les <strong>caractères Unicode décoratifs</strong>",
                "Sans normalisation, une même idée devient <strong>dix mots différents</strong> pour le modèle"]) + "</div>")))

    # ------------------------------------------------------------- 4
    chapter(4, "Conception de la cible", "La décision de conception la plus importante : que doit prédire exactement le modèle ?", PREP)
    c = "Ch. 4"
    wide(kick(c, "4.1 Asymétrie"), "Les compteurs bruts sont <em>extrêmement asymétriques</em>", "03_distributions.png", [
        "Post médian : <strong>472</strong> interactions ; moyenne <strong>1 640</strong> ; record <strong>153 592</strong>",
        "1 % des posts concentre <strong>23 %</strong> des interactions (asymétrie 15,7)",
        "Le <strong>log</strong> rend la distribution presque symétrique ; à droite, la cible finale"], h=420)
    wide(kick(c, "Interactions"), "Ce que recouvrent les <em>interactions</em>", "04_split.png", [
        "Interactions = <strong>réactions + commentaires + partages</strong>", "Le total affiché par Facebook",
        "Les <strong>réactions dominent</strong> largement"], h=330)
    add(statement("Judy ≈ <mark>3 040</mark> interactions par post, Shems FM ≈ <mark>45</mark> : un rapport de 141×.",
                  "Dans les données brutes, l'identité de la page explique à elle seule 29 % de la variance. Un modèle naïf apprendrait "
                  "« grosse page → gros chiffres » : rien d'utile pour un gestionnaire qui connaît déjà sa taille.", acc()))
    add(sl(acc(), head(kick(c, "4.3 La solution"), "Comparer chaque post <em>à sa propre page</em>") + body(
        flow([("Niveau habituel", "médiane des 20 posts précédents"), ("Seulement le passé stable", "posts publiés > 2 jours avant"),
              ("Engagement relatif", "une cible par métrique")])
        + '<div class="card formula" data-step="4">engagement relatif = log( (1 + interactions) / (1 + niveau habituel) )</div>'
        '<div class="grid3" style="margin-top:22px">'
        + bub("0", "<strong>0</strong> = comme d'habitude ; <strong>+0,69</strong> = ×2 ; <strong>−0,69</strong> = ÷2", 5, "≈")
        + bub("3", "<strong>3 sorties</strong> de régression : réactions, commentaires, partages", 6, "3")
        + bub("!", "<strong>Viral</strong> = interactions ≥ 3× le niveau habituel : <strong>19,4 %</strong> des posts", 7, "!") + "</div>")))
    wide(kick(c, "Vérification"), "La normalisation fonctionne : <em>29 % → 2 %</em>", "05_normalisation.png", [
        "À gauche : les interactions brutes s'étalent sur <strong>trois ordres de grandeur</strong>",
        "À droite : chaque page est <strong>centrée sur 100 %</strong>",
        "Part de variance due à la page : <strong>29 % → 2 %</strong> ; seuil viral à 300 %"], h=430)
    add(sl(acc(), head(kick(c, "Médiane ou moyenne ?"), "Pourquoi la <em>médiane</em> et pas la moyenne ?") + body(
        '<div class="grid2" style="max-width:1100px;margin:0 auto;width:100%">'
        + counter(0.73, "ROC AUC (viral) avec la <b>médiane</b>", dec=2, i=2)
        + counter(0.58, "ROC AUC (viral) avec la <b>moyenne</b>", dec=2, i=3, acc="#7b8494") + "</div>"
        '<p class="sub" data-step="1" style="text-align:center;margin-top:36px">Un seul concours à <b style="color:var(--accent)">65 000 commentaires</b> '
        "tire la moyenne d'une page très haut et fausse toutes les comparaisons qui suivent.</p>")))

    # ------------------------------------------------------------- 5
    chapter(5, "Ingénierie des variables", "Uniquement des informations disponibles avant la publication", PREP)
    c = "Ch. 5"
    add(sl(acc(), head(kick(c, "Six groupes"), "Six groupes : <em>4 557</em> entrées (linéaire), <em>121</em> (arbres)") + body(tiles([
        ("18", "Calendrier", "heure (sin/cos), jour, mois, créneau, Ramadan, Aïds, soldes, rentrée, examens, fêtes… (<code>calendar_tn.py</code>)", BIZ[2]),
        ("12", "Statistiques du texte", "caractères, mots, lignes, hashtags, emojis, lien, ?, !, majuscules, part d'arabe, arabizi", DATA[2]),
        ("6", "Mots-clés", "concours, promo, urgent, Ramadan, sport, Aïd, en français, arabe et darija", PREP[2]),
        ("7", "Émotions", "joie, amour, tristesse, colère, peur, surprise + émotion dominante", EVAL[2]),
        ("1", "Niveau habituel", "log(1 + interactions habituelles) : la taille de l'audience, pas l'identité de la page", MODEL[2]),
        ("Aa", "Le texte lui-même", "TF-IDF : 1 500 mots + 3 000 n-grammes de caractères ; SVD en 64 dimensions pour les arbres", DEPLOY[2])]))))
    add(sl(acc(), head(kick(c, "5.1 Lexique d'émotions"), "Un lexique d'émotions <em>appris à partir des emojis</em>") + body(
        '<div style="display:grid;grid-template-columns:1.35fr 1fr;gap:30px;align-items:start"><div class="tl">'
        + "".join(f'<div class="ev" data-step="{k + 1}"><b>{k + 1}</b>{t}</div>' for k, t in enumerate([
            "Emojis de départ : 😢 tristesse, 😡 colère, 😱 peur, 😍 amour, 🎉 joie (🎁 exclu : promotions)",
            "Les posts avec ces emojis reçoivent l'émotion comme <b>étiquette faible</b>",
            "Mots sur-représentés : <b>log-odds ratio</b> à prior de Dirichlet (z ≥ 2)",
            "Gardé seulement s'il apparaît sur <b>au moins 3 pages</b> (pas de nom de marque)",
            "Détecte les émotions <b>même sans emoji</b>, avec des mots de départ FR, AR, darija"]))
        + '</div><div class="card wbox" data-step="6"><h4 style="color:var(--accent)">Mots de « joie » appris</h4>'
        + "".join(f'<span class="wchip up" dir="auto">{w}</span>' for w in
                  ["تربح · tu gagnes", "جديده · nouvelle", "حصريا · en exclusivité", "profitez", "offre", "bravo", "mabrouk", "sa7a"])
        + '<p class="note">Il n\'existe pas de bon lexique d\'émotions pour la darija tunisienne : nous l\'avons appris des données.</p></div></div>')))

    # ------------------------------------------------------------- 6
    chapter(6, "Analyse exploratoire : les tendances", "Quels posts deviennent viraux plus souvent que la moyenne de 19,4 % ?", DATA)
    c = "Ch. 6"
    wide(kick(c, "Heure de publication"), "On publie à 10–11 h, <em>quand la viralité est au plus bas</em>", "06_time.png", [
        "10–11 h : <strong>12–13 %</strong> de viralité, beaucoup de posts se disputent l'attention",
        "18 h : <strong>34 %</strong> des posts deviennent viraux",
        "Le <strong>week-end</strong> (vendredi à dimanche) fait mieux que le mardi"], h=430)
    side(kick(c, "Segments"), "La tendance la plus forte : <em>le niveau habituel</em>", "07_segments.png", [
        "Rose = au-dessus de la moyenne, bleu = en dessous, gris = proche",
        "Petites pages (&lt; 50) : <strong>46 %</strong> de viraux ; 1 000 et plus : <strong>8 %</strong>",
        "Médias <strong>31 %</strong>, groupe 25 %, marques <strong>15 %</strong>"], hmax=560, wmax=960)
    add(sl(acc(), head(kick(c, "Ce que nous avons appris"), "Six <em>tendances</em>, avec leurs preuves") + body(table(["Tendance", "Preuve"], [
        ["<b>Les petites pages sont plus volatiles</b>", "&lt; 50 interactions habituelles : 46 % de viraux ; 1 000 et plus : 8 %"],
        ["<b>Le soir bat le matin</b>", "Fin de journée (17–21 h) : 26 % contre 16 % ; avant l'iftar : 45 % (31 posts seulement)"],
        ["<b>Les textes longs font mieux</b>", "70–119 mots : 30 % de viralité ; 1–9 mots : 15 %"],
        ["<b>Emojis : aucun ou beaucoup</b>", "Aucun : 26 % (actualité) ; un seul : 14 % (style des marques)"],
        ["<b>Les médias battent les marques</b>", "Médias 31 %, groupe 25 %, marques 15 % : l'actualité crée des pics"],
        ["<b>L'arabe aide légèrement</b>", "Surtout arabe : 22 % contre 17 % pour le latin seul"]], widths=["38%", "62%"], small=True))))
    side(kick(c, "Variables oui / non"), "Des effets <em>réels mais faibles</em>", "08_binary.png", [
        "Chaque point : taux de viralité avec son <strong>intervalle de confiance à 95 %</strong>",
        "Au-dessus : <strong>sport, rentrée, heure de pointe, Ramadan</strong>",
        "En dessous : été, examens, fêtes religieuses, Nouvel An",
        "Beaucoup d'intervalles <strong>croisent la moyenne</strong>"], hmax=600)
    wide(kick(c, "Émotions"), "Les émotions rares deviennent <em>un peu plus souvent virales</em>", "11_emotions.png", [
        "La plupart des posts sont <strong>joyeux, affectueux ou neutres</strong> (ton des marques)",
        "Tristesse <strong>27 %</strong>, peur 23 %, colère 24 % de viraux",
        "Intervalles de confiance <strong>larges</strong> : peu de posts"], h=420)

    # ------------------------------------------------------------- 7
    chapter(7, "Pertinence des variables", "Quelles variables portent réellement de l'information ? Lesquelles sont redondantes ?", DATA)
    c = "Ch. 7"
    side(kick(c, "Pertinence univariée"), "Le <em>niveau habituel</em> domine, puis l'heure et la langue", "09_univariate.png", [
        "<strong>Information mutuelle</strong> avec « viral » (0 = indépendante)",
        "<strong>Corrélation de Spearman</strong> avec l'engagement relatif ; barres pleines significatives à 5 %",
        "Niveau habituel corrélé <strong>négativement</strong> : les grandes pages varient moins",
        "Ensuite : heure, part d'arabe, mois, longueur du texte"], hmax=560, wmax=960)
    add(sl(acc(), head(kick(c, "Corrélations"), "Des variables <em>faiblement liées</em> aux cibles") + body(
        f'<div class="figrow"><div class="card figcard pop" style="--i:2;width:{int(600 * aspect("10_corr.png"))}px"><img src="{img("10_corr.png")}"></div>'
        '<div style="flex:1;display:flex;flex-direction:column;gap:18px">'
        + table(["Paire redondante", "ρ"], [["nb caractères ↔ nb mots", "0,98"], ["heure ↔ heure (sin)", "−0,93"], ["nb caractères ↔ nb lignes", "0,77"],
                                            ["nb mots ↔ nb lignes", "0,73"], ["jour de la semaine ↔ week-end", "0,72"]], widths=["78%", "22%"], small=True)
        + '<div class="card eth" data-step="6">Paires <b>gardées volontairement</b> : Ridge gère les entrées corrélées, les arbres en choisissent une. '
          '<b>À retenir</b> : chaque variable seule a un lien faible ; la question est de savoir si elles aident <b>ensemble</b>.</div></div></div>')))

    # ------------------------------------------------------------- 8
    chapter(8, "Construction des modèles", "Deux chaînes de prétraitement, 18 candidats, toujours testés sur le futur", MODEL)
    c = "Ch. 8"
    add(sl(acc(), head(kick(c, "8.1 Prétraitement"), "Deux chaînes de <em>prétraitement</em>") + body(
        '<div class="grid2">'
        '<div class="card tile" data-step="1" style="--accent:#2a78d6"><div class="ico">L</div><h3>Pour les modèles linéaires</h3><p>Numériques standardisées, '
        'catégorielles en one-hot, TF-IDF sur 1 500 mots et paires + 3 000 n-grammes de 2 à 5 caractères.</p><div class="exv">4 557<small> entrées, surtout creuses</small></div></div>'
        '<div class="card tile" data-step="2" style="--accent:#eb6834"><div class="ico">A</div><h3>Pour les modèles à arbres</h3><p>Mêmes variables, mais le TF-IDF des caractères '
        'est compressé en 64 dimensions (<b>TruncatedSVD</b>) pour ne pas mémoriser les mots rares.</p><div class="exv">121<small> entrées</small></div></div></div>')))
    add(sl(acc(), head(kick(c, "8.2 Les candidats"), "<em>18 modèles</em>, en cinq familles") + body(
        table(["Famille", "Modèles"], [
            ["<b>Référence</b>", "Post typique : prédit toujours « comme d'habitude ». Tout modèle utile doit le battre"],
            ["<b>Linéaires</b>", "Ridge, Lasso, ElasticNet, Huber"],
            ["<b>Noyau / voisins / réseau</b>", "SVR (noyau RBF), KNN (20 voisins), MLP (64 neurones)"],
            ["<b>Arbres et boosting</b>", "Arbre de décision, Random Forest, ExtraTrees, HistGradientBoosting, XGBoost, LightGBM"],
            ["<b>Ensembles</b>", "Ridge + HistGB, Ridge + LightGBM, Ridge + LightGBM + XGBoost, Stacking (poids appris sur le passé)"]],
            widths=["28%", "72%"], small=True)
        + '<div class="card eth" data-step="6" style="margin-top:8px"><b>P(viral)</b> = part des résidus passés assez grands pour porter la prédiction '
          'au-dessus de 3× l\'habitude : des probabilités fiables <b>sans classifieur séparé</b>.</div>')))
    add(sl(acc(), head(kick(c, "8.3 Validation"), "Toujours <em>tester sur le futur</em><span class=\"live\">animation</span>") + body(
        '<div style="text-align:center"><div class="simcard card pop" style="--i:2"><canvas class="sim" data-sim="folds" data-w="1440" data-h="430"></canvas></div></div>'
        '<div class="grid3" style="margin-top:22px">'
        + bub(1, "Un découpage aléatoire laisserait voir les posts du mois prochain : <strong>fuite</strong> qui gonfle les scores", 1)
        + bub(2, "Historique de chaque page découpé <strong>chronologiquement</strong> ; test sur les 10 % suivants", 2)
        + bub(3, "Scores en <strong>moyenne ± écart-type</strong> ; modèle final ré-entraîné sur tout", 3) + "</div>")))
    wide(kick(c, "Les 4 plis"), "Fenêtres de test : <em>60–70, 70–80, 80–90, 90–100 %</em>", "12_folds.png", [
        "Apprentissage sur <strong>tout ce qui précède</strong> la date de coupure",
        "Test sur les <strong>10 % suivants</strong> de l'historique de chaque page",
        "Le modèle final est ensuite <strong>ré-entraîné sur toutes les données</strong>"], h=440)
    add(sl(acc(), head(kick(c, "8.4 Métriques"), "Une métrique, <em>une question</em>") + body(table(["Métrique", "Question à laquelle elle répond", "Lecture"], [
        ["<b>ROC AUC (viral)</b>", "Un viral et un non viral au hasard : le viral est-il classé plus haut ?", "0,5 = hasard, 1 = parfait. <b>Sélection</b>"],
        ["<b>R² (relatif)</b>", "Part de la variation de l'engagement relatif expliquée", "0 = pas mieux que « comme d'habitude »"],
        ["<b>ρ de Spearman</b>", "Les posts sont-ils classés dans le bon ordre ?", "0 = aucun lien, 1 = même ordre"],
        ["<b>MAE (log)</b>", "Erreur moyenne en échelle logarithmique", "plus bas = meilleur"],
        ["<b>Précision / rappel / F1</b>", "Qualité du verdict oui/non « viral » au seuil choisi", "plus haut = meilleur"],
        ["<b>Score de Brier</b>", "Exactitude des probabilités de viralité", "plus bas = meilleur"]], widths=["24%", "48%", "28%"], small=True))))

    # ------------------------------------------------------------- 9
    chapter(9, "Choix du meilleur modèle", "Comparaison complète, optimisation, stabilité, décision", MODEL)
    c = "Ch. 9"
    side(kick(c, "La comparaison"), "Tous battent la référence ; <em>les ensembles en tête</em>", "13_models.png", [
        "Référence (gris) : AUC <strong>0,54</strong>",
        "Ensembles (orange) en tête, en classification <strong>comme en régression</strong>",
        "KNN et SVR, gênés par le <strong>texte creux en grande dimension</strong>, sont les plus faibles"], hmax=580, wmax=960)
    rows = [("Post typique (référence)", "0,543", "−0,010", "−0,010", "0,077"), ("Ridge", "0,705", "0,088", "0,113", "0,246"),
            ("Random Forest", "0,692", "0,120", "0,108", "0,256"), ("LightGBM", "0,699", "0,114", "0,114", "0,277"),
            ("XGBoost", "0,702", "0,113", "0,099", "0,267"), ("Ridge + HistGB", "0,713", "0,125", "0,133", "0,279"),
            ("Ridge + LightGBM", "0,716", "0,125", "0,139", "0,279"), ("Ridge + LightGBM + XGBoost", "0,716", "0,127", "0,134", "0,281"),
            ("Stacking", "0,714", "0,110", "0,134", "0,279")]
    trs = "".join(f'<tr class="{"hl" if "Ridge +" in r[0] else ""}"><td>{r[0]}</td>' + "".join(f"<td>{v}</td>" for v in r[1:]) + "</tr>" for r in rows)
    add(sl(acc(), head(kick(c, "Les chiffres"), "Le tableau <em>de la comparaison</em>", "Moyenne des 4 plis temporels") + body(
        '<table class="ntab pop" style="--i:2"><tr><th>Modèle</th><th>ROC AUC</th><th>R² interactions</th><th>R² commentaires</th><th>Spearman</th></tr>'
        + trs + "</table>")))
    add(sl(acc(), head(kick(c, "9.1 Pourquoi les ensembles gagnent"), "Ridge et les arbres <em>ne font pas les mêmes erreurs</em>") + body(
        '<div class="grid2">'
        '<div class="card tile" data-step="1" style="--accent:#2a78d6"><div class="ico">R</div><h3>Ridge</h3><p>Lit <b>chaque mot du texte</b> (des milliers '
        'd\'entrées creuses), mais ne fait qu\'<b>additionner</b> les effets.</p></div>'
        '<div class="card tile" data-step="2" style="--accent:#eb6834"><div class="ico">GB</div><h3>Gradient boosting</h3><p>Capte des <b>combinaisons</b> '
        '(« texte long et soirée et petite page »), mais ne voit qu\'un <b>résumé</b> du texte en 64 dimensions.</p></div></div>'
        '<div class="grid2" style="margin-top:24px">'
        + bub("=", "La <strong>moyenne des deux</strong> annule une partie des erreurs de chacun", 3, "Σ")
        + bub("!", "Le <strong>stacking</strong> ne fait pas mieux : avec si peu de données, les poids appris sur-apprennent", 4, "!") + "</div>")))
    wide(kick(c, "9.2 Optimisation"), "Par défaut ou optimisé : <em>l'AUC ne change pas</em>", "14_tuning.png", [
        "<strong>28 configurations</strong> par modèle, ré-optimisées dans chaque pli sur le passé",
        "Meilleur ensemble : R² <strong>0,127 → 0,132</strong>",
        "La limite vient de l'<strong>information dans les données</strong>, pas des réglages"], h=430)
    wide(kick(c, "Stabilité"), "L'ensemble est le meilleur ou presque <em>à chaque période</em>", "15_folds_auc.png", [
        "Ensemble en tête sur les <strong>4 périodes</strong>",
        "La référence reste <strong>proche de 0,5</strong>",
        "Écart d'un pli à l'autre : <strong>± 0,02</strong> d'AUC"], h=430)
    add(sl(acc(), head(kick(c, "Décision"), "Le modèle déployé : <em>Ridge + Gradient Boosting</em>") + body(
        '<div class="card qcard pop" style="--i:2"><div class="qbadge">Décision</div>'
        '<div class="qtext">Nous déployons <mark>RateModel("ensemble")</mark> (src/modeling.py) : ROC AUC en validation croisée '
        '<mark>0,713 ± 0,025</mark>, R² interactions <mark>0,125 ± 0,058</mark>.</div>'
        '<div class="focus"><span class="lbl">Pourquoi</span><span class="fc">l\'ensemble à 3 n\'a que +0,003 d\'AUC</span>'
        '<span class="fc">bien moins que ± 0,02 entre plis</span><span class="fc">plus simple et plus rapide</span>'
        '<span class="fc">Ridge donne les « mots qui aident »</span></div></div>')))

    # ------------------------------------------------------------- 10
    chapter(10, "Résultats et métriques", "Mesurés sur des périodes de test jamais vues (les 4 plis réunis)", EVAL)
    c = "Ch. 10"
    add(sl(acc(), head(kick(c, "En chiffres"), "Le modèle <em>repère</em> les posts susceptibles de devenir viraux") + body(
        '<div class="big4">'
        + counter(0.72, "ROC AUC viral<br><small>référence 0,54</small>", dec=2, i=2)
        + counter(2.7, "lift : top 10 % viraux à 48 % contre 18 %", dec=1, suf="×", i=3, acc=DATA[2])
        + counter(0.42, "précision et rappel du verdict « viral »<br><small>taux de base 0,18</small>", dec=2, i=4, acc=MODEL[2])
        + counter(0.34, "R² sur le log des interactions<br><small>référence 0,23</small>", dec=2, i=5, acc="#7b8494") + "</div>")))
    wide(kick(c, "Classification"), "Des probabilités <em>à prendre au pied de la lettre</em>", "16_roc_calib_cm.png", [
        "<strong>Courbe ROC</strong> : AUC 0,72",
        "<strong>Calibration</strong> : annoncé « 30–45 % » → 33 % réellement viraux",
        "Au seuil P ≥ 0,33 : <strong>89 des 210</strong> viraux détectés, 42 % des signalés le sont vraiment"], h=430)
    side(kick(c, "Lift par décile"), "Top 10 % : <em>48 %</em> de viraux ; bas 10 % : <em>6 %</em>", "17_deciles.png", [
        "Posts classés par <strong>viralité prédite</strong>",
        "Les 10 % les mieux classés deviennent viraux dans <strong>48 %</strong> des cas",
        "Les 10 % les moins bien classés : <strong>6 %</strong>",
        "C'est ce <strong>classement</strong> qui rend l'outil utile pour choisir entre plusieurs brouillons"], hmax=470, wmax=880)
    a1, a2 = aspect("21_scatter.png"), aspect("22_per_page.png")
    add(sl(acc(), head(kick(c, "Prédit vs réel, par page"), "Un ordre de grandeur, et <em>chaque page</em> fonctionne") + body(
        '<div style="display:flex;gap:26px;align-items:flex-start;justify-content:center">'
        f'<div class="card figcard pop" style="--i:2;width:{int(560 * a1)}px"><img src="{img("21_scatter.png")}"></div>'
        f'<div style="display:flex;flex-direction:column;gap:18px;width:{int(330 * a2)}px"><div class="card figcard pop" style="--i:3;width:100%"><img src="{img("22_per_page.png")}"></div>'
        + bub(1, "La plupart des points restent à un <strong>facteur 3</strong> près, mais la dispersion est grande", 1)
        + bub(2, "AUC de <strong>0,59 à 0,86</strong> selon la page, sans jamais savoir de quelle page il s'agit", 2) + "</div></div>")))
    add(sl(acc(), head(kick(c, "Lecture honnête"), "Lecture <em>honnête</em> des chiffres") + body(table(["Question", "Réponse"], [
        ["<b>Repère-t-il les posts susceptibles de devenir viraux ?</b>", "<b>Oui, modérément.</b> AUC 0,72, probabilités bien calibrées, lift de 2,7× sur le premier décile"],
        ["<b>Prédit-il le nombre exact d'interactions ?</b>", "<b>Seulement un ordre de grandeur.</b> Erreur médiane 78 % (référence 75 %) ; 80 % des réels entre 0,11× et 6× la prédiction"],
        ["<b>Quelle part le contenu explique-t-il ?</b>", "<b>Une petite part.</b> R² 0,13 sur l'engagement relatif ; texte et date seuls : AUC 0,58"],
        ["<b>Est-ce un échec ?</b>", "<b>Non.</b> Sponsorisation, actualité, influenceurs, l'image elle-même : invisibles avant publication. Le modèle extrait la part prévisible"]],
        widths=["36%", "64%"], small=True))))

    # ------------------------------------------------------------- 11
    chapter(11, "Ce qui fait l'engagement", "Ablation et importance par permutation : sur quoi le modèle s'appuie-t-il ?", EVAL)
    c = "Ch. 11"
    wide(kick(c, "Importance des groupes"), "Le <em>niveau habituel</em> d'abord : +0,10 d'AUC", "18_importance_groups.png", [
        "<strong>Ablation</strong> : ré-entraîner sans un groupe ; <strong>permutation</strong> : mélanger une variable",
        "Émotions, texte, mots-clés : gain <strong>faible mais régulier</strong> (3 ou 4 plis sur 4)",
        "Sans le calendrier, l'AUC monte un peu : <strong>trop peu</strong> de Ramadan et d'Aïds"], h=410)
    side(kick(c, "Variables individuelles"), "Après le niveau habituel : <em>longueur, arabe, heure</em>", "19_importance_vars.png", [
        "<strong>Longueur du texte</strong> (mots, caractères)", "<strong>Part d'arabe</strong>",
        "<strong>Heure</strong> de publication", "<strong>Émotion</strong> du texte"], hmax=500, wmax=900)
    side(kick(c, "Les mots"), "Raconter une histoire <em>plutôt qu'annoncer des gagnants</em>", "20_words.png", [
        "<strong>En rouge</strong>, les annonces de gagnants : مبروك للرابحين « félicitations aux gagnants », ربحت « tu as gagné »",
        "Et دليس عالباب « Délice à votre porte »",
        "<strong>En vert</strong>, l'actualité et l'humain : الممثل « l'acteur », المرض « la maladie », الذكرى « le souvenir »",
        "Et الفيديو « la vidéo », « trend »"], hmax=600)
    add(recap(kick(c, "Recommandations"), "Recommandations <em>pratiques</em>", [
        "<b>Éviter la cohue de 10–11 h</b> : publier en fin de journée (17–21 h), surtout à 18 h",
        "<b>Écrire davantage</b> : les posts de 40 à 120 mots font mieux que les légendes très courtes",
        "<b>Raconter une histoire</b> plutôt qu'annoncer des résultats : le contenu émotionnel, humain ou d'actualité surperforme",
        "<b>L'arabe et la darija</b> font légèrement mieux que le texte en lettres latines seules",
        "Le <b>week-end</b> (vendredi à dimanche) est un peu meilleur que le mardi"], acc()))

    # ------------------------------------------------------------- 12
    chapter(12, "Déploiement", "Un modèle n'est utile que si l'on peut s'en servir : une application qui prédit pendant la saisie", DEPLOY)
    c = "Ch. 12"
    side(kick(c, "Viralité en direct"), "<em>FastAPI + HTML/JavaScript</em> : une prédiction à chaque frappe", "23_live_app.png", [
        "Un vrai brouillon de concours : <strong>arabe, darija et français</strong>",
        "Le curseur des <strong>interactions habituelles</strong> (ici 300)",
        "Le <strong>verdict</strong> : 28 % de chances de dépasser 900 (3× l'habitude)",
        "Les 24 heures et la <strong>meilleure heure</strong> : 17 h",
        "Réactions, commentaires, partages et <strong>écart à l'habitude</strong>",
        "Émotions détectées et <strong>mots qui aident</strong>"], hmax=640, wmax=880,
        marks=[(14, 11), (14, 40), (50, 11), (50, 31), (50, 63), (50, 84)])
    side(kick(c, "Carte 7 × 24"), "Le même texte, <em>sur toute la semaine</em>", "24_live_week.png", [
        "Ouverte avec le bouton <strong>▾</strong>",
        "<strong>Bleu</strong> = moins d'interactions, <strong>rouge</strong> = plus",
        "23 h–7 h <strong>grisées</strong> : presque aucune page n'y publie, prédictions peu fiables"], hmax=470, wmax=880)
    add(sl(acc(), head(kick(c, "Sous le capot"), "Comment une prédiction <em>est faite</em>") + body(
        flow([("Normaliser", "mêmes variables, 24 heures d'un coup (≈ 100 ms)"), ("Prédire", "3 cibles relatives, ex. +25 % de réactions"),
              ("Convertir", "× niveau habituel × répartition 96 / 3 / 1 %"), ("Décider", "P(viral) des résidus passés, seuil 0,35")])
        + '<p class="note" data-step="5" style="text-align:center;font-size:22px;margin:34px 0 14px">Tableau de bord Streamlit '
          '(<code>streamlit run app/streamlit_app.py</code>) : quatre onglets</p>'
        + '<div class="tgrid" style="grid-template-columns:repeat(4,1fr)">' + "".join(
            f'<div class="card tile sm" data-step="{6 + k}"><h3>{t}</h3><p>{p}</p></div>' for k, (t, p) in enumerate([
                ("Prédire", "verdict et nombres pour un brouillon"), ("Meilleur moment", "carte de chaleur 7×24 et top 5 des créneaux"),
                ("Optimiser le texte", "effet d'une question, d'emojis, d'un hashtag, du lien…"), ("Performances", "métriques des modèles")]))
        + "</div>")))

    # ------------------------------------------------------------- 13
    chapter(13, "Limites et perspectives", "Ce que le modèle ne peut pas encore faire, et comment l'améliorer", NONE)
    c = "Ch. 13"
    add(sl(acc(), head(kick(c, "Limites"), "Six limites, <em>six pistes</em>") + body(table(["Limite", "Conséquence", "Piste"], [
        ["<b>3 870 posts, 14 pages</b> exploitables", "Petits effets difficiles à mesurer ; ± 0,02 d'AUC entre plis", "Scraper plus de pages et d'historique"],
        ["<b>Moins d'un an</b> par page", "Peu de Ramadan, d'Aïds, de vacances : le calendrier n'aide pas encore", "Scraper avec --since 2025-01-01"],
        ["<b>Facteurs invisibles</b>", "Sponsorisation, actualité, influenceurs changent la portée", "Indicateur « sponsorisé » quand visible"],
        ["<b>Images et vidéos</b> non analysées", "Le visuel, souvent le contenu principal, est ignoré", "Représentations d'images (type CLIP)"],
        ["<b>Émotions rares</b>", "Peu d'emojis tristes ou en colère chez les marques", "Collecter les commentaires"],
        ["<b>Mots inconnus</b>", "« gratuit » et مجاني n'ont aucun lien pour le modèle", "Plongements de phrases multilingues"]],
        widths=["26%", "44%", "30%"], small=True))))
    add(statement("Partant de rien, une <mark>chaîne de machine learning complète</mark> sur des données tunisiennes réelles.",
                  "Scraper GraphQL robuste, nettoyage sans fuite, cible indépendante de la page, variables propres à la Tunisie, 18 modèles en "
                  "validation temporelle et une application en temps réel. AUC 0,72, lift 2,7× : publier le soir, écrire plus long, raconter des histoires.", acc()))

    # ------------------------------------------------------------- annexe
    PH = NONE
    add(sl("#7b8494", head("Annexe A · Tout reproduire", "Toute la chaîne en <em>quelques commandes</em>") + body(
        '<div style="display:grid;grid-template-columns:1.25fr 1fr;gap:26px;align-items:start">'
        '<div class="term pop" style="--i:2;font-size:17px;line-height:1.5"><span class="c"># 1. Installation</span>\npip install -r requirements.txt\nplaywright install chromium\n'
        '<span class="c"># 2. Scraping</span>\npython -m scraper.social_scraper login\npython -m scraper.social_scraper scrape --all --max-posts 300\n'
        '<span class="c"># 3. Entraînement -> models/engagement.joblib</span>\npython -m src.train\n'
        '<span class="c"># 4. Analyses</span>\npython -m src.feature_analysis\npython -m src.benchmark          <span class="c"># ~40 min</span>\n'
        '<span class="c"># 5. Applications</span>\n<span class="o">python -m app.live_server</span>      <span class="c"># http://127.0.0.1:8000</span>\n'
        '<span class="o">streamlit run app/streamlit_app.py</span></div>'
        + table(["Paramètre (config.py)", "Valeur"], [["VIRAL_MULTIPLIER", "3,0"], ["HISTORY_WINDOW", "20"], ["HISTORY_LAG_DAYS", "2"],
                                                     ["MIN_POST_AGE_DAYS", "3"], ["AUDIENCE_STAT", "median"], ["USE_AUDIENCE_FEATURE", "True"]],
                widths=["70%", "30%"], small=True) + "</div>")))
    add(sl(NONE[2], '<div class="hero" style="align-items:center;text-align:center;padding:0">'
                    '<h1 class="pop" style="--i:0;font-size:120px">Merci <span>!</span></h1>'
                    '<div class="sub pop" style="--i:1;margin:0;font-size:34px">Questions ?</div>'
                    f'<div class="who pop" style="--i:2;justify-content:center"><div class="chip"><b>Réalisé par</b>{html.escape(AUTHORS)}</div></div></div>'))


EXTRA_CSS = r"""
.big4{display:grid;grid-template-columns:repeat(4,1fr);gap:24px}
.big4 .bign{padding:56px 16px}.big4 .bign .v{font-size:88px}.big4 .bign .l{font-size:22px}
.somgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px 28px}
.som{display:grid;grid-template-columns:46px 1fr auto;align-items:center;gap:16px;background:rgba(255,255,255,.88);border-radius:18px;padding:10px 20px;
 box-shadow:0 10px 24px -16px rgba(40,50,90,.35);font-size:22px;border-left:6px solid var(--accent)}
.som b{width:40px;height:40px;border-radius:50%;background:var(--accent);color:#fff;display:flex;align-items:center;justify-content:center;font-size:18px}
.som em{font-style:normal;font-size:15px;font-weight:700;color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,white);padding:4px 12px;border-radius:99px}
.flow.f6{gap:6px}.flow.f6 .st{padding:26px 14px;font-size:27px;width:222px;min-height:230px;border-top:7px solid var(--accent)}
.flow.f6 .st i{display:block;font-style:normal;font-size:14px;font-weight:800;color:var(--accent);letter-spacing:1.5px;margin-bottom:6px}
.flow.f6 .st small{font-size:18px;line-height:1.35}.flow.f6 .ar{font-size:30px}
.gtab{width:100%;border-collapse:separate;border-spacing:0 12px;font-size:23px}
.gtab th{font-size:22px;padding:12px 20px;text-align:left;color:#fff;background:var(--accent)}
.gtab th:first-child{border-radius:18px 0 0 18px}.gtab th:last-child{border-radius:0 18px 18px 0}
.gtab td{padding:0 5px;vertical-align:top}.gtab td>div{background:rgba(255,255,255,.92);border-radius:16px;padding:14px 20px;line-height:1.34;
 box-shadow:0 10px 24px -16px rgba(40,50,90,.35)}
.gtab td:first-child>div{border-left:6px solid var(--accent)}
.gtab b{color:var(--ink)}
.gtab.sm{font-size:20px;border-spacing:0 9px}.gtab.sm td>div{padding:11px 18px}.gtab.sm th{font-size:20px;padding:10px 18px}
tr[data-step]{transform:translateX(-30px)}tr[data-step].on{transform:none}
.ntab{width:100%;border-collapse:collapse;font-size:24px;background:rgba(255,255,255,.9);border-radius:24px;overflow:hidden;box-shadow:0 18px 50px -18px rgba(40,50,90,.28)}
.ntab th{background:var(--accent);color:#fff;padding:14px 20px;text-align:right;font-size:21px}.ntab th:first-child,.ntab td:first-child{text-align:left}
.ntab td{padding:11px 20px;text-align:right;border-top:1px solid #edf0f5;font-variant-numeric:tabular-nums}
.ntab tr.hl td{background:color-mix(in srgb,var(--accent) 9%,white);font-weight:700}
.ntab tr:nth-child(2) td{color:var(--muted)}
.formula{margin:34px auto 0;font-family:Cambria,"Cambria Math",Georgia,serif;font-size:34px;text-align:center;padding:26px 36px;border:3px solid color-mix(in srgb,var(--accent) 40%,white)}
.eth{font-size:21px;line-height:1.4;padding:18px 24px;border-left:6px solid var(--accent)}
.tl{position:relative;padding-left:60px}
.tl:before{content:"";position:absolute;left:22px;top:10px;bottom:10px;width:5px;border-radius:5px;background:color-mix(in srgb,var(--accent) 25%,white)}
.tl .ev{position:relative;background:#fff;border-radius:20px;padding:15px 22px;margin-bottom:14px;font-size:22px;line-height:1.35;box-shadow:0 10px 26px -14px rgba(40,50,90,.3)}
.tl .ev:before{content:"";position:absolute;left:-46px;top:20px;width:20px;height:20px;border-radius:50%;background:var(--accent);border:4px solid #fff;box-shadow:0 2px 8px rgba(0,0,0,.2)}
.tl .ev>b:first-child{color:var(--accent);margin-right:12px}
.tile.sm{padding:24px 24px}.tile.sm h3{font-size:25px}.tile.sm p{font-size:20px}
span.ar{direction:rtl;unicode-bidi:isolate;display:inline-block;font-family:'Segoe UI',Tahoma,sans-serif}
code{font-family:Consolas,monospace;font-size:.88em;background:color-mix(in srgb,var(--accent) 10%,white);padding:1px 6px;border-radius:6px}
"""


def document() -> str:
    out = [h.replace('<section class="slide"', f'<section class="slide" data-phase="{p}"', 1) for p, h in SLIDES]
    cols = [BIZ[2], DATA[2], PREP[2], MODEL[2], EVAL[2], DEPLOY[2]]
    crisp = "".join(f'<span data-c="{c}"></span>' for c in cols)
    return ('<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Prédire les tendances et l\'engagement des pages Facebook tunisiennes</title>'
            f'<style>{BASE_CSS}{EXTRA_CSS}</style></head><body>'
            '<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>'
            f'<div id="crisp">{crisp}</div><div id="stage">' + "".join(out) + "</div>"
            '<div id="prog"><i></i></div><div id="cnt"></div>'
            '<div id="nav"><button id="bp" aria-label="précédent">◀</button><button id="bn" aria-label="suivant">▶</button></div>'
            '<div id="help">← → ou clic : avancer / reculer · F : plein écran · Ctrl+P : PDF</div>'
            f"<script>{JS}</script></body></html>")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    build()
    OUT.write_text(document(), encoding="utf-8")
    print(f"{len(SLIDES)} diapositives -> {OUT}  ({OUT.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
