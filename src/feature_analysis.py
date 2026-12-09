"""Analyse de pertinence des variables (partie « data scientist »).

Quelles informations sur un post sont liées à son engagement, et lesquelles n'apportent rien ?

    python -m src.feature_analysis          -> figures dans reports/figures/pertinence/
                                               + tableau reports/pertinence_variables.csv

Trois niveaux de preuve, du plus simple au plus fiable :
1. Descriptif : taux de posts viraux selon chaque variable (avec intervalle de confiance et effectif).
2. Univarié : information mutuelle (viral) et corrélation de Spearman (engagement relatif) de chaque variable.
3. Modèle : importance par permutation sur une période FUTURE (20 % les plus récents de chaque page) :
   on mélange une variable (ou un groupe) et on mesure la perte de ROC AUC. Perte nulle = variable inutile.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.metrics import r2_score, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RANDOM_STATE, USE_AUDIENCE_FEATURE, VIRAL_MULTIPLIER  # noqa: E402
from src.emotion_lexicon import EMOTIONS  # noqa: E402
from src.features import CALENDAR_FEATURES, KEYWORDS, METRICS, TEXT_FEATURE  # noqa: E402
from src.modeling import RateModel, outputs, time_folds  # noqa: E402

OUT = ROOT / "reports" / "figures" / "pertinence"

# --------------------------------------------------------------------------- style
# Palette catégorielle validée (ordre fixe) : une couleur par GROUPE de variables, la même dans toutes les figures.
GROUPS = {
    "Calendrier": "#257de0",
    "Statistiques du texte": "#f47230",
    "Mots-clés": "#00b894",
    "Émotions": "#f2a600",
    "Niveau habituel": "#ee7fac",
    "Mots et n-grammes": "#008a17",
}
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b5b5b5"
BLUE_RAMP = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

TEXT_STATS = ["n_chars", "n_words", "n_lines", "n_hashtags", "n_mentions", "n_emojis", "has_url", "has_question",
              "has_exclamation", "upper_ratio", "arabic_ratio", "has_darija"]
EMO_COLS = [f"emo_{e}" for e in EMOTIONS]
GROUP_COLUMNS = {
    "Calendrier": [*CALENDAR_FEATURES, "time_slot"],
    "Statistiques du texte": TEXT_STATS,
    "Mots-clés": list(KEYWORDS),
    "Émotions": [*EMO_COLS, "emotion"],
    "Niveau habituel": ["log_typical"] if USE_AUDIENCE_FEATURE else [],
    "Mots et n-grammes": [TEXT_FEATURE],
}
LABELS = {
    "hour": "heure", "hour_sin": "heure (sin)", "hour_cos": "heure (cos)", "day_of_week": "jour de la semaine",
    "month": "mois", "is_weekend": "week-end", "is_ramadan": "Ramadan", "is_aid": "Aïd", "is_soldes": "soldes",
    "is_rentree": "rentrée", "is_summer": "été", "is_school_holiday": "vacances scolaires",
    "is_exam_period": "examens (bac)", "is_national_day": "fête nationale", "is_religious_feast": "fête religieuse",
    "is_valentine": "Saint-Valentin", "is_new_year": "nouvel an", "is_peak_hour": "heure de pointe",
    "time_slot": "créneau horaire", "n_chars": "nb caractères", "n_words": "nb mots", "n_lines": "nb lignes",
    "n_hashtags": "nb hashtags", "n_mentions": "nb mentions", "n_emojis": "nb emojis", "has_url": "lien",
    "has_question": "question", "has_exclamation": "exclamation", "upper_ratio": "part de majuscules",
    "arabic_ratio": "part d'arabe", "has_darija": "darija (arabizi)", "kw_concours": "mot-clé concours",
    "kw_promo": "mot-clé promo", "kw_urgent": "mot-clé urgent", "kw_ramadan": "mot-clé Ramadan",
    "kw_sport": "mot-clé sport", "kw_aid": "mot-clé Aïd", "emotion": "émotion dominante",
    "log_typical": "niveau habituel de la page", "text": "mots et n-grammes du texte",
    **{f"emo_{e}": f"émotion : {e}" for e in EMOTIONS},
}
GROUP_OF = {c: g for g, cols in GROUP_COLUMNS.items() for c in cols}
lab = lambda c: LABELS.get(c, c)  # noqa: E731


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 140, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "legend.frameon": False,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    })


def _group_legend(ax, groups=None, loc="lower right"):
    from matplotlib.patches import Patch
    groups = groups or [g for g in GROUPS if GROUP_COLUMNS[g]]
    ax.legend(handles=[Patch(color=GROUPS[g], label=g) for g in groups], loc=loc, fontsize=8.5, title="Groupe",
              title_fontsize=8.5)


def wilson(k, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion (Wilson), robuste aux petits effectifs."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):      # n = 0 -> NaN (heure sans aucun post)
        p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
        d = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


# --------------------------------------------------------------------------- données
def load():
    from src.train import prepare
    pages, X, y, origin = prepare()
    return pages, X, y


# --------------------------------------------------------------------------- 1. cibles
def fig_targets(pages, X, y):
    """Pourquoi normaliser : l'engagement brut dépend surtout de la page, l'engagement relatif non."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    order = pages.assign(v=y["raw_interactions"].to_numpy()).groupby("source")["v"].median().sort_values().index
    raw = [np.log10(1 + y["raw_interactions"][pages["source"] == s]) for s in order]
    rel = [y["rel_interactions"][pages["source"] == s] / np.log(10) for s in order]
    for a, data, title, xl in [(ax[0], raw, "Interactions brutes par page", "interactions (échelle log)"),
                               (ax[1], rel, "Interactions en % de l'habitude de la page", "% de l'habitude (échelle log)")]:
        bp = a.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                       medianprops={"color": INK, "lw": 1.6}, whiskerprops={"color": NEUTRAL},
                       capprops={"color": NEUTRAL}, boxprops={"color": NEUTRAL})
        for b in bp["boxes"]:
            b.set_facecolor(BLUE_RAMP[2]); b.set_edgecolor(BLUE_RAMP[5])
        a.set_yticks(range(1, len(order) + 1), order, fontsize=8.5)
        a.set_title(title); a.set_xlabel(xl); a.grid(axis="y", visible=False)
    ax[0].set_xticks([1, 2, 3, 4], ["10", "100", "1 000", "10 000"])
    ax[1].set_xticks([-1, 0, 1], ["10 %", "100 %", "1 000 %"])
    ax[1].axvline(np.log10(VIRAL_MULTIPLIER), color="#ec4647", lw=1.2, ls="--")
    ax[1].text(np.log10(VIRAL_MULTIPLIER), 0.45, f" seuil viral ({VIRAL_MULTIPLIER:g}×)", color=INK2, fontsize=8.5, va="top")
    # répartition des classes
    v = y["viral"].mean()
    ax[2].bar(["Non viral", "Viral"], [1 - v, v], color=[NEUTRAL, "#ec4647"], width=0.55)
    for i, val in enumerate([1 - v, v]):
        ax[2].text(i, val + 0.01, f"{val:.1%}\n({int(round(val * len(y)))} posts)", ha="center", va="bottom", fontsize=9)
    ax[2].set_ylim(0, 1); ax[2].set_title("Classes de la cible « viral »"); ax[2].yaxis.set_major_formatter("{x:.0%}")
    ax[2].grid(axis="x", visible=False)
    fig.suptitle("Les pages ont des tailles très différentes : on prédit l'engagement relatif à chaque page",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 2. univarié
def univariate(X, y) -> pd.DataFrame:
    num = [c for c in X.columns if c in GROUP_OF and c not in (TEXT_FEATURE, "time_slot", "emotion")]
    Z = X[num].astype(float).fillna(X[num].astype(float).median())
    discrete = [Z[c].nunique() <= 12 for c in num]
    mi = mutual_info_classif(Z, y["viral"], discrete_features=discrete, random_state=RANDOM_STATE, n_neighbors=5)
    rows = []
    for c, m in zip(num, mi):
        rho, p = spearmanr(Z[c], y["rel_interactions"]) if Z[c].nunique() > 1 else (np.nan, np.nan)
        rows.append({"variable": c, "groupe": GROUP_OF[c], "info_mutuelle_viral": m, "spearman_engagement": rho,
                     "p_value": p, "support": int((Z[c] != 0).sum()) if Z[c].nunique() == 2 else len(Z)})
    return pd.DataFrame(rows)


def fig_univariate(u: pd.DataFrame):
    u = u.sort_values("info_mutuelle_viral")
    fig, ax = plt.subplots(1, 2, figsize=(14, 10), sharey=True)
    y_ = np.arange(len(u)); cols = u["groupe"].map(GROUPS)
    ax[0].barh(y_, u["info_mutuelle_viral"], color=cols, height=0.7)
    ax[0].set_yticks(y_, [lab(c) for c in u["variable"]], fontsize=8.5)
    ax[0].set_title("Information mutuelle avec « viral »"); ax[0].set_xlabel("bits d'information (0 = indépendant)")
    sig = u["p_value"] < 0.05
    ax[1].barh(y_, u["spearman_engagement"], color=np.where(sig, cols, "none"), edgecolor=cols, height=0.7, lw=1)
    ax[1].axvline(0, color=AXIS, lw=1)
    ax[1].set_title("Corrélation de Spearman avec l'engagement relatif")
    ax[1].set_xlabel("ρ  (barre pleine = significatif à 5 %, vide = non significatif)")
    for a in ax:
        a.grid(axis="y", visible=False)
    _group_legend(ax[0], [g for g in GROUPS if g in set(u["groupe"])])
    fig.suptitle("Lien de chaque variable avec l'engagement, une variable à la fois", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 3. variables binaires
def binary_effects(X, y) -> pd.DataFrame:
    flags = [c for c in X.columns if c in GROUP_OF and c != TEXT_FEATURE and set(pd.unique(X[c].dropna())) <= {0, 1, True, False}]
    v = y["viral"].to_numpy(); base = v.mean(); rows = []
    for c in flags:
        m = X[c].astype(bool).to_numpy()
        p, lo, hi = wilson(v[m].sum(), m.sum())
        rows.append({"variable": c, "groupe": GROUP_OF[c], "n": int(m.sum()), "taux_viral": float(p),
                     "ic_bas": float(lo), "ic_haut": float(hi), "lift": float(p / base) if m.sum() else np.nan})
    return pd.DataFrame(rows).sort_values("taux_viral")


def fig_binary(b: pd.DataFrame, base: float, min_n: int = 30):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    y_ = np.arange(len(b))
    rare = b["n"] < min_n
    for i, r in enumerate(b.itertuples()):
        col = NEUTRAL if r.n < min_n else GROUPS[r.groupe]
        ax.plot([r.ic_bas, r.ic_haut], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.taux_viral, i, "o", ms=8, color=col, mec="white", mew=2)
        ax.text(1.0, i, f"n = {r.n}", va="center", ha="right", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
    ax.axvline(base, color=INK, lw=1, ls="--")
    ax.text(base, len(b) - 0.3, f" moyenne {base:.0%}", fontsize=8.5, color=INK2)
    ax.set_yticks(y_, [lab(c) + ("  (trop rare)" if r else "") for c, r in zip(b["variable"], rare)], fontsize=9)
    for t, r in zip(ax.get_yticklabels(), rare):
        t.set_color(INK2 if r else INK)
    ax.xaxis.set_major_formatter("{x:.0%}"); ax.set_xlim(0, max(0.6, b["ic_haut"].max() + 0.05))
    ax.set_xlabel("part de posts viraux quand la variable est présente (point) et intervalle de confiance à 95 %")
    ax.set_title("Variables oui/non : la présence change-t-elle la part de posts viraux ?")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GROUPS[g], label=g) for g in GROUPS if g in set(b["groupe"])],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=9)
    fig.text(0.01, -0.05, f"En gris : moins de {min_n} posts, effet impossible à mesurer avec les données actuelles. "
             "Un intervalle qui croise la ligne pointillée = pas de différence démontrée.", fontsize=9, color=INK2)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 4. heure et jour
def fig_time(X, y):
    jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
    d = pd.DataFrame({"h": X["hour"].astype(int), "j": X["day_of_week"].astype(int), "v": y["viral"].astype(int),
                      "r": np.exp(y["rel_interactions"]) * 100})
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], width_ratios=[2.6, 1.2], hspace=0.45, wspace=0.42)
    a0 = fig.add_subplot(gs[0, 0])
    cnt = d.groupby("h").size().reindex(range(24), fill_value=0)
    p, lo, hi = wilson(d.groupby("h")["v"].sum().reindex(range(24), fill_value=0), cnt)
    a0.bar(range(24), cnt, color=[NEUTRAL if n < 30 else BLUE_RAMP[3] for n in cnt], width=0.8)
    a0.set_ylabel("nombre de posts"); a0.set_xticks(range(0, 24, 2), [f"{h}h" for h in range(0, 24, 2)])
    a0.set_title("Combien de posts à chaque heure (gris : moins de 30, peu fiable)")
    a0.grid(axis="x", visible=False)
    a1 = fig.add_subplot(gs[0, 1])
    pj, loj, hij = wilson(d.groupby("j")["v"].sum().reindex(range(7)), d.groupby("j").size().reindex(range(7)))
    a1.errorbar(range(7), pj, yerr=[pj - loj, hij - pj], fmt="o", color=GROUPS["Calendrier"], ms=7, capsize=0, lw=2)
    a1.axhline(d["v"].mean(), color=INK, lw=1, ls="--")
    a1.set_xticks(range(7), jours); a1.yaxis.set_major_formatter("{x:.0%}"); a1.set_title("Part virale par jour")
    a2 = fig.add_subplot(gs[1, 0])
    ok = cnt >= 30
    a2.errorbar(np.arange(24)[ok], p[ok], yerr=[(p - lo)[ok], (hi - p)[ok]], fmt="o-", color=GROUPS["Calendrier"],
                ms=6, lw=1.5, capsize=0, label="heures avec ≥ 30 posts")
    a2.plot(np.arange(24)[~ok], p[~ok], "o", color=NEUTRAL, ms=6, label="heures avec < 30 posts")
    a2.axhline(d["v"].mean(), color=INK, lw=1, ls="--")
    a2.set_xticks(range(0, 24, 2), [f"{h}h" for h in range(0, 24, 2)]); a2.yaxis.set_major_formatter("{x:.0%}")
    a2.set_ylim(0, 0.6); a2.set_title("Part de posts viraux selon l'heure de publication (IC 95 %)")
    a2.legend(fontsize=8.5, loc="upper center")
    a3 = fig.add_subplot(gs[1, 1])
    slots = X["time_slot"].astype(str)
    ts = pd.DataFrame({"s": slots, "v": d["v"]}).groupby("s")["v"].agg(["sum", "size"]).sort_values("size")
    ps, los, his = wilson(ts["sum"], ts["size"])
    yy = np.arange(len(ts))
    a3.errorbar(ps, yy, xerr=[ps - los, his - ps], fmt="o", color=GROUPS["Calendrier"], ms=6, capsize=0, lw=2)
    a3.set_yticks(yy, [f"{s.replace('_', ' ')} (n={n})" for s, n in zip(ts.index, ts["size"])], fontsize=8)
    a3.axvline(d["v"].mean(), color=INK, lw=1, ls="--"); a3.xaxis.set_major_formatter("{x:.0%}")
    a3.set_title("Par créneau"); a3.grid(axis="y", visible=False)
    fig.suptitle("Le moment de publication", x=0.01, ha="left", fontsize=13, fontweight="bold")
    return fig


# --------------------------------------------------------------------------- 5. variables continues
def _binned(ax, x, v, bins, labels, color, title):
    cat = pd.cut(x, bins=bins, labels=labels, include_lowest=True, right=False)
    g = pd.DataFrame({"c": cat, "v": v}).groupby("c", observed=False)["v"].agg(["sum", "size"])
    p, lo, hi = wilson(g["sum"], g["size"])
    ax.errorbar(range(len(g)), p, yerr=[p - lo, hi - p], fmt="o-", color=color, ms=7, lw=1.5, capsize=0)
    ax.axhline(v.mean(), color=INK, lw=1, ls="--")
    ax.set_xticks(range(len(g)), [f"{l}\nn={n}" for l, n in zip(g.index, g["size"])], fontsize=8)
    ax.yaxis.set_major_formatter("{x:.0%}"); ax.set_title(title, fontsize=11); ax.set_ylim(0, 0.6)


def fig_continuous(X, y):
    v = y["viral"].astype(int).to_numpy()
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    c = GROUPS["Statistiques du texte"]
    _binned(ax[0, 0], X["n_words"], v, [0, 10, 20, 40, 70, 120, 1e9], ["<10", "10-19", "20-39", "40-69", "70-119", "120+"], c, "Nombre de mots")
    _binned(ax[0, 1], X["n_emojis"], v, [0, 1, 2, 4, 8, 1e9], ["0", "1", "2-3", "4-7", "8+"], c, "Nombre d'emojis")
    _binned(ax[0, 2], X["n_hashtags"], v, [0, 1, 3, 6, 1e9], ["0", "1-2", "3-5", "6+"], c, "Nombre de hashtags")
    _binned(ax[1, 0], X["arabic_ratio"], v, [0, .05, .35, .65, 1.01], ["latin", "surtout latin", "mixte", "surtout arabe"], c, "Part d'arabe dans le texte")
    _binned(ax[1, 1], X["n_lines"], v, [0, 2, 4, 8, 1e9], ["1", "2-3", "4-7", "8+"], c, "Nombre de lignes")
    if "log_typical" in X:
        t = np.expm1(X["log_typical"])
        _binned(ax[1, 2], t, v, [0, 50, 200, 1000, 1e12], ["<50", "50-199", "200-999", "1 000+"],
                GROUPS["Niveau habituel"], "Interactions habituelles de la page")
    for a in ax.flat:
        a.set_ylabel("part de posts viraux", fontsize=8.5)
    fig.suptitle("Variables numériques : part de posts viraux par tranche (IC 95 %, ligne = moyenne)", x=0.01,
                 ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_emotions(X, y):
    from src.emotion_lexicon import EMOTION_LABELS
    d = pd.DataFrame({"e": X["emotion"].map(lambda e: EMOTION_LABELS.get(e, e)), "v": y["viral"].astype(int),
                      "r": y["rel_interactions"]})
    g = d.groupby("e").agg(k=("v", "sum"), n=("v", "size"), med=("r", "median")).sort_values("n")
    p, lo, hi = wilson(g["k"], g["n"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    yy = np.arange(len(g)); col = GROUPS["Émotions"]
    ax[0].barh(yy, g["n"], color=col, height=0.6); ax[0].set_yticks(yy, g.index)
    for i, n in enumerate(g["n"]):
        ax[0].text(n, i, f" {n}", va="center", fontsize=8.5, color=INK2)
    ax[0].set_title("Nombre de posts par émotion dominante"); ax[0].grid(axis="y", visible=False)
    ax[1].errorbar(p, yy, xerr=[p - lo, hi - p], fmt="o", color=col, ms=8, lw=2, capsize=0)
    ax[1].axvline(d["v"].mean(), color=INK, lw=1, ls="--"); ax[1].set_yticks(yy, g.index)
    ax[1].xaxis.set_major_formatter("{x:.0%}"); ax[1].set_title("Part de posts viraux (IC 95 %)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 6. redondance
def fig_redundancy(X):
    num = [c for c in X.columns if c in GROUP_OF and c not in (TEXT_FEATURE, "time_slot", "emotion")
           and X[c].astype(float).nunique() > 1]
    C = X[num].astype(float).corr(method="spearman")
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    order = leaves_list(linkage(squareform(1 - C.abs().values, checks=False), "average"))
    C = C.iloc[order, order]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f6a679", "#c4501a"])
    fig, ax = plt.subplots(figsize=(12, 10.5))
    im = ax.imshow(C.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), [lab(c) for c in C.columns], rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(C)), [lab(c) for c in C.index], fontsize=7.5)
    for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        t.set_color(GROUPS.get(GROUP_OF.get(next(k for k in C.columns if lab(k) == t.get_text()), ""), INK))
    ax.grid(False)
    for i in range(len(C)):
        for j in range(len(C)):
            if i != j and abs(C.values[i, j]) >= 0.7:
                ax.text(j, i, f"{C.values[i, j]:.1f}", ha="center", va="center", fontsize=6, color="white")
    fig.colorbar(im, ax=ax, shrink=0.6, label="corrélation de Spearman")
    ax.set_title("Redondance : variables qui disent la même chose (|ρ| ≥ 0,7 affiché)\n"
                 "couleur des noms = groupe de la variable", fontsize=12)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- 7. importance par permutation
def _score(model, X, y):
    base = y[[f"med_{m}" for m in METRICS]].to_numpy(float)
    typ = y["med_interactions"].to_numpy(float)
    o = outputs(model, X, base, typ, np.zeros(1))
    auc = roc_auc_score(y["viral"], o["log_total"] - np.log1p(VIRAL_MULTIPLIER * typ))
    r2 = r2_score(y["rel_interactions"], o["log_total"] - np.log1p(typ))
    return auc, r2


def permutation(pages, X, y, repeats_group: int = 10, repeats_var: int = 5):
    """Entraîne sur le passé (80 % les plus anciens de chaque page), mesure sur le futur, puis mélange
    chaque groupe / variable dans le jeu de test et mesure la perte de ROC AUC et de R²."""
    tr, te = next(time_folds(pages["source"], pages["published_at"], n_folds=1, first_train=0.8))
    Y = y[["rel_reactions", "rel_comments", "rel_shares"]].to_numpy()
    model = RateModel("ensemble").fit(X.iloc[tr], Y[tr])
    Xte, yte = X.iloc[te].reset_index(drop=True), y.iloc[te].reset_index(drop=True)
    ref_auc, ref_r2 = _score(model, Xte, yte)
    rng = np.random.default_rng(RANDOM_STATE)

    def run(cols, repeats):
        out = []
        for _ in range(repeats):
            Xp = Xte.copy()
            idx = rng.permutation(len(Xp))
            Xp[cols] = Xte[cols].iloc[idx].to_numpy()     # même permutation pour tout le groupe
            auc, r2 = _score(model, Xp, yte)
            out.append((ref_auc - auc, ref_r2 - r2))
        a = np.array(out)
        return a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 1].std()

    groups = [{"groupe": g, **dict(zip(["perte_auc", "std_auc", "perte_r2", "std_r2"], run(cols, repeats_group)))}
              for g, cols in GROUP_COLUMNS.items() if cols]
    singles = [c for c in X.columns if c in GROUP_OF and c != TEXT_FEATURE]
    variables = [{"variable": c, "groupe": GROUP_OF[c],
                  **dict(zip(["perte_auc", "std_auc", "perte_r2", "std_r2"], run([c], repeats_var)))} for c in singles]
    words = top_words(model)
    return {"ref_auc": ref_auc, "ref_r2": ref_r2, "n_train": len(tr), "n_test": len(te),
            "groups": pd.DataFrame(groups), "variables": pd.DataFrame(variables), "words": words}


def top_words(model, k: int = 15) -> pd.DataFrame:
    lin = model.ridge_
    prep, est = lin.named_steps["prep"], lin.named_steps["model"]
    names = prep.get_feature_names_out()
    coef = est.coef_.mean(axis=0)
    m = np.array([n.startswith("txt__") for n in names])
    w = pd.DataFrame({"mot": [n[5:] for n in names[m]], "poids": coef[m]}).sort_values("poids")
    return pd.concat([w.head(k), w.tail(k)])


def fig_perm_groups(perm):
    g = perm["groups"].sort_values("perte_auc")
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    yy = np.arange(len(g)); cols = g["groupe"].map(GROUPS)
    ax[0].barh(yy, g["perte_auc"], xerr=g["std_auc"], color=cols, height=0.6, error_kw={"ecolor": INK2, "lw": 1})
    ax[0].set_yticks(yy, g["groupe"]); ax[0].axvline(0, color=AXIS)
    ax[0].set_title(f"Perte de ROC AUC (viral) si on mélange le groupe\nréférence : {perm['ref_auc']:.3f}")
    ax[1].barh(yy, g["perte_r2"], xerr=g["std_r2"], color=cols, height=0.6, error_kw={"ecolor": INK2, "lw": 1})
    ax[1].axvline(0, color=AXIS)
    ax[1].set_title(f"Perte de R² (interactions, % de l'habitude)\nréférence : {perm['ref_r2']:.3f}")
    for a in ax:
        a.grid(axis="y", visible=False)
    fig.text(0.01, -0.04, f"Modèle entraîné sur les 80 % les plus anciens de chaque page ({perm['n_train']} posts), "
             f"testé sur les 20 % les plus récents ({perm['n_test']} posts). Barre = moyenne de 10 mélanges, trait = écart-type. "
             "Perte ≈ 0 : le modèle n'utilise pas ce groupe.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    return fig


def fig_perm_vars(perm, top: int = 25):
    v = perm["variables"].sort_values("perte_auc", ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 8))
    yy = np.arange(len(v))
    ax.barh(yy, v["perte_auc"], xerr=v["std_auc"], color=v["groupe"].map(GROUPS), height=0.65,
            error_kw={"ecolor": INK2, "lw": 1})
    ax.set_yticks(yy, [lab(c) for c in v["variable"]], fontsize=9); ax.axvline(0, color=AXIS)
    ax.set_xlabel("perte de ROC AUC quand la variable est mélangée (sur la période future)")
    ax.set_title(f"Les {top} variables (hors texte brut) les plus utilisées par le modèle")
    ax.grid(axis="y", visible=False)
    _group_legend(ax, [g for g in GROUPS if g in set(v["groupe"])])
    fig.tight_layout()
    return fig


def fig_words(words):
    w = words.copy()
    fig, ax = plt.subplots(figsize=(10, 8))
    yy = np.arange(len(w))
    ax.barh(yy, w["poids"], color=np.where(w["poids"] > 0, GROUPS["Mots et n-grammes"], NEUTRAL), height=0.7)
    ax.set_yticks(yy, w["mot"], fontsize=9); ax.axvline(0, color=AXIS)
    ax.set_xlabel("poids moyen dans la partie linéaire (Ridge) : effet sur le log de l'engagement relatif")
    ax.set_title("Mots (sans mots-outils) associés à plus (vert) ou moins (gris) d'engagement")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- synthèse
def verdict_table(u, b, perm, min_n: int = 30) -> pd.DataFrame:
    v = perm["variables"].set_index("variable")
    t = u.set_index("variable").join(v[["perte_auc", "std_auc"]], how="outer")
    t["groupe"] = [GROUP_OF.get(c, "") for c in t.index]
    t = t.join(b.set_index("variable")[["n", "taux_viral"]].rename(columns={"n": "posts_avec"}), how="left")

    def verdict(r):
        if pd.notna(r.get("posts_avec")) and r["posts_avec"] < min_n:
            return "trop rare pour juger"
        used = pd.notna(r["perte_auc"]) and r["perte_auc"] > max(2 * (r["std_auc"] or 0), 0.002)
        linked = (pd.notna(r.get("p_value")) and r["p_value"] < 0.05) or r.get("info_mutuelle_viral", 0) > 0.01
        if used:
            return "pertinente"
        return "liée mais redondante" if linked else "peu ou pas pertinente"
    t["verdict"] = t.apply(verdict, axis=1)
    t.index = [lab(c) for c in t.index]
    cols = ["groupe", "verdict", "perte_auc", "info_mutuelle_viral", "spearman_engagement", "p_value", "posts_avec", "taux_viral"]
    order = ["pertinente", "liée mais redondante", "peu ou pas pertinente", "trop rare pour juger"]
    t["_o"] = t["verdict"].map(order.index)
    return t.sort_values(["_o", "perte_auc"], ascending=[True, False])[cols].round(4)


FIGURES = ["01_cibles", "02_pertinence_univariee", "03_variables_oui_non", "04_moment_publication",
           "05_variables_numeriques", "06_emotions", "07_redondance", "08_importance_groupes",
           "09_importance_variables", "10_mots"]


def run(save: bool = True):
    _style()
    pages, X, y = load()
    u = univariate(X, y)
    b = binary_effects(X, y)
    perm = permutation(pages, X, y)
    figs = dict(zip(FIGURES, [fig_targets(pages, X, y), fig_univariate(u), fig_binary(b, y["viral"].mean()),
                              fig_time(X, y), fig_continuous(X, y), fig_emotions(X, y), fig_redundancy(X),
                              fig_perm_groups(perm), fig_perm_vars(perm), fig_words(perm["words"])]))
    table = verdict_table(u, b, perm)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, f in figs.items():
            f.savefig(OUT / f"{name}.png")
        table.to_csv(ROOT / "reports" / "pertinence_variables.csv", encoding="utf-8-sig")
    return {"pages": pages, "X": X, "y": y, "univariate": u, "binary": b, "perm": perm, "figs": figs, "table": table}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run()
    print(r["perm"]["groups"].round(4).to_string(index=False))
    print()
    print(r["table"].to_string())
    print(f"\nFigures : {OUT}")
