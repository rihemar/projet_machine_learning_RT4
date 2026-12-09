"""Génère la présentation HTML du projet (démarche CRISP-DM) à partir de reports/benchmark.json.

    python -m src.benchmark       # calcule tous les chiffres (une vingtaine de minutes)
    python -m src.presentation    # -> reports/presentation.html (fichier autonome, s'ouvre dans le navigateur)

Navigation : flèches du clavier ou clic ; F = plein écran ; Ctrl+P = export PDF (une diapositive par page).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.deck import (ACCENT, ACCENT_SOFT, FAMILY, GRID, INK, INK2, MUTED, NEUTRAL, NEUTRAL_DK, WARM, bullets, card,  # noqa: E402
                      dark_slide, document, f, img, kpi, n, pct, sgn, slide, style, table)

# ----------------------------------------------------------------------------- à personnaliser
TITLE = "Prédiction des tendances et de l'engagement sur les réseaux sociaux : Facebook"
AUTHORS = "Prénom NOM  &  Prénom NOM"            # <- vos noms
SCHOOL = "INSAT, Université de Carthage · Décembre 2026"
COURSE = "Mini-projet RT4 · Machine Learning · Sujet 5 · Démarche CRISP-DM"

OUT = ROOT / "reports" / "presentation.html"
D = json.loads((ROOT / "reports" / "benchmark.json").read_text(encoding="utf-8"))
d, E, C = D["data"], D["eval"], D["classif"]
JOURS = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
TYPE_FR = {"page_media": "Pages médias", "page_brand": "Pages de marques", "group": "Groupe public"}
SLOT_FR = {"matin": "matin", "pause_dejeuner": "pause déjeuner", "apres_midi": "après-midi", "fin_journee": "fin de journée",
           "soiree": "soirée", "nuit": "nuit", "ramadan_nuit": "nuit de Ramadan", "ramadan_iftar": "iftar (Ramadan)",
           "ramadan_journee": "journée de Ramadan", "ramadan_avant_iftar": "avant l'iftar (Ramadan)",
           "journee_travail": "journée de travail"}
M = {m["name"]: m for m in D["models"]}
T = {m["name"]: m for m in D["tuned"]}
AUC, R2 = "ROC AUC (viral)", "R2 interactions (%)"
BASE = "Post typique (référence)"
best = D["best"]
vm = 3


def _labels(ax, bars, vals, fmt, dx=3, color=INK, size=9.5, weight="normal"):
    for b, v in zip(bars, vals):
        ax.annotate(fmt(v), (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(dx, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=size, color=color, fontweight=weight)


def _vlabels(ax, bars, texts, size=9.5, color=INK, weight="bold"):
    for b, t in zip(bars, texts):
        ax.annotate(t, (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=color, fontweight=weight)


# ============================================================================= graphiques
def fig_distribution():
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.1))
    h = d["dist"]["raw"]["hist"]
    e = np.array(h["edges"])
    ax[0].bar(e[:-1], h["counts"], width=np.diff(e) * 0.92, align="edge", color=NEUTRAL)
    med, mean = d["dist"]["raw"]["median"], d["dist"]["raw"]["mean"]
    ax[0].axvline(med, color=ACCENT, lw=2)
    ax[0].axvline(mean, color=WARM, lw=2, ls="--")
    top = max(h["counts"])
    ax[0].text(med, top * 1.02, f" médiane {n(med)}", color=ACCENT, fontsize=9.5, fontweight="bold", va="bottom")
    ax[0].text(mean, top * 0.86, f" moyenne {n(mean)}", color=WARM, fontsize=9.5, fontweight="bold")
    ax[0].set_title(f"Interactions par post (asymétrie = {f(d['dist']['raw']['skew'], 1)})")
    ax[0].set_xlabel("réactions + commentaires + partages (dernière barre : 3 % les plus élevés)")
    ax[0].set_ylabel("nombre de posts")
    ax[0].xaxis.set_major_formatter(lambda v, _: n(v))
    h = d["dist"]["log"]["hist"]
    e = np.array(h["edges"])
    ax[1].bar(e[:-1], h["counts"], width=np.diff(e) * 0.92, align="edge", color=NEUTRAL)
    ax[1].axvline(np.log10(1 + med), color=ACCENT, lw=2)
    ax[1].set_xticks([0, 1, 2, 3, 4, 5], ["1", "10", "100", "1 000", "10 000", "100 000"])
    ax[1].set_xlim(0, e[-1])
    ax[1].set_title(f"Échelle logarithmique (asymétrie = {f(d['dist']['log']['skew'], 1)})")
    ax[1].set_xlabel("interactions par post (échelle log)")
    h = d["dist"]["rel"]["hist"]
    e = np.array(h["edges"])
    cols = [WARM if a >= np.log10(vm) - 1e-9 else NEUTRAL for a in e[:-1]]
    ax[2].bar(e[:-1], h["counts"], width=np.diff(e) * 0.92, align="edge", color=cols)
    ax[2].axvline(0, color=ACCENT, lw=2)
    ax[2].set_xticks([-1, np.log10(0.3), 0, np.log10(vm), 1], ["10 %", "30 %", "100 %", "300 %", "1 000 %"])
    ax[2].text(np.log10(vm) + 0.03, max(h["counts"]) * 0.9, f"viral : ≥ {vm}× l'habitude\n{pct(d['viral_rate'])} des posts",
               color=WARM, fontsize=9.5, fontweight="bold", va="top")
    ax[2].set_title(f"En % de l'habitude de la page (asymétrie = {f(d['dist']['rel']['skew'], 1)})")
    ax[2].set_xlabel("interactions du post / interactions habituelles de sa page")
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.5)
    return fig


def fig_pages():
    P = sorted(d["by_page"], key=lambda r: r["raw"][2])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    yy = np.arange(len(P))
    for a, key, tr in [(ax[0], "raw", lambda v: np.log10(1 + np.array(v))), (ax[1], "rel", lambda v: np.log10(np.array(v) / 100))]:
        for i, r in enumerate(P):
            q = tr(r[key])
            col = {"page_media": NEUTRAL_DK, "page_brand": ACCENT, "group": WARM}[r["type"]]
            a.plot([q[0], q[4]], [i, i], color=NEUTRAL, lw=1.6, solid_capstyle="round", zorder=1)
            a.plot([q[1], q[3]], [i, i], color=col, lw=7, solid_capstyle="round", alpha=0.45, zorder=2)
            a.plot(q[2], i, "o", ms=7.5, color=col, mec="white", mew=1.6, zorder=3)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(yy, [r["source"].replace("_", " ") for r in P])
    ax[0].set_xticks([1, 2, 3, 4], ["10", "100", "1 000", "10 000"])
    ax[0].set_title("Interactions brutes par post")
    ax[0].set_xlabel("interactions (échelle log) : médiane, 25-75 %, 10-90 %")
    ax[1].set_xticks([-1, np.log10(0.5), 0, np.log10(2), 1], ["10 %", "50 %", "100 %", "200 %", "1 000 %"])
    ax[1].axvline(0, color=INK2, lw=1)
    ax[1].axvline(np.log10(vm), color=WARM, lw=1.2, ls="--")
    ax[1].text(np.log10(vm) + 0.02, -0.5, f"seuil viral ({vm}×)", color=WARM, fontsize=9, va="bottom")
    ax[1].set_title("Le même post, en % de l'habitude de sa page")
    ax[1].set_xlabel("interactions / médiane des 20 posts précédents de la page")
    from matplotlib.lines import Line2D
    ax[0].legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l, ms=7) for c, l in
                          [(NEUTRAL_DK, "page média"), (ACCENT, "page de marque"), (WARM, "groupe public")]],
                 loc="lower right")
    fig.tight_layout(w_pad=2)
    return fig


def fig_time():
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [2.5, 1]})
    H = {int(r["label"]): r for r in d["by_hour"]}
    hours = list(range(6, 24)) + [0]
    ns = [H[h]["n"] if h in H else 0 for h in hours]
    vals = [H[h]["median_pct"] if h in H and H[h]["n"] >= 10 else 0 for h in hours]
    ok = [v for v, k in zip(vals, ns) if k >= 30]
    cols = [NEUTRAL if k < 30 else (ACCENT if v >= sorted(ok)[-3] else "#9db4dd") for v, k in zip(vals, ns)]
    b = ax[0].bar(range(len(hours)), vals, color=cols, width=0.78)
    ax[0].axhline(100, color=INK2, lw=1, ls="--")
    for i, (v, k) in enumerate(zip(vals, ns)):
        if k >= 10:
            ax[0].text(i, v + 2, f"{v:.0f}", ha="center", fontsize=8.5, color=INK if k >= 30 else MUTED, fontweight="bold")
            ax[0].text(i, 3, f"{k}", ha="center", fontsize=7.5, color="white" if k >= 30 else INK2)
    ax[0].set_xticks(range(len(hours)), [f"{h}h" for h in hours])
    ax[0].set_ylabel("médiane, en % de l'habitude de la page")
    ax[0].set_title("Selon l'heure de publication (en bas des barres : nombre de posts ; gris : moins de 30 ; rien : moins de 10)")
    ax[0].set_ylim(0, max(max(ok) * 1.18, 130))
    Dy = {int(r["label"]): r for r in d["by_day"]}
    v = [Dy[i]["median_pct"] for i in range(7)]
    cols = [ACCENT if x == max(v) else "#9db4dd" for x in v]
    b = ax[1].bar(range(7), v, color=cols, width=0.72)
    _vlabels(ax[1], b, [f"{x:.0f}" for x in v], size=9)
    ax[1].axhline(100, color=INK2, lw=1, ls="--")
    ax[1].set_xticks(range(7), JOURS)
    ax[1].set_title("Selon le jour")
    ax[1].set_ylim(0, max(v) * 1.2)
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2)
    return fig


def _forest(ax, rows, base, min_n=30, label="viral", xmax=None):
    rows = [r for r in rows if r["n"] > 0]
    for i, r in enumerate(rows):
        rare = r["n"] < min_n
        sig = (not rare) and (r["lo"] > base or r["hi"] < base)
        col = NEUTRAL if rare else (WARM if sig and r["viral"] > base else ACCENT if sig else NEUTRAL_DK)
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2.2, solid_capstyle="round")
        ax.plot(r["viral"], i, "o", ms=8, color=col, mec="white", mew=1.6)
    ax.axvline(base, color=INK, lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [f"{r['label']}  (n = {n(r['n'])})" for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(MUTED if r["n"] < min_n else INK)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f} %")
    ax.set_xlim(0, xmax or min(1, max(r["hi"] for r in rows if r["n"] >= 10) * 1.08))
    ax.grid(axis="y", visible=False)
    ax.text(base, len(rows) - 0.45, f" moyenne {pct(base)}", fontsize=8.5, color=INK2, va="bottom")
    ax.set_ylim(-0.6, len(rows) - 0.1)


def _bin(keys):
    B = {r["var"]: r for r in d["binary"]}
    return sorted([{**B[k], "viral": B[k]["viral"] or 0, "lo": B[k]["lo"] or 0, "hi": B[k]["hi"] or 0} for k in keys if k in B and B[k]["n"]],
                  key=lambda r: r["viral"])


CAL_KEYS = ["is_ramadan", "is_aid", "is_soldes", "is_rentree", "is_summer", "is_school_holiday", "is_exam_period",
            "is_national_day", "is_religious_feast", "is_weekend", "is_peak_hour"]


def fig_periods():
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})
    _forest(ax[0], _bin(CAL_KEYS), d["viral_rate"])
    ax[0].set_title("Périodes du calendrier tunisien")
    ax[0].set_xlabel("part de posts viraux pendant la période (IC 95 %)")
    slots = sorted([{**r, "label": SLOT_FR.get(r["label"], r["label"])} for r in d["by_slot"]], key=lambda r: r["viral"])
    _forest(ax[1], slots, d["viral_rate"])
    ax[1].set_title("Créneaux horaires")
    ax[1].set_xlabel("part de posts viraux (IC 95 %)")
    fig.tight_layout(w_pad=2.5)
    return fig


def fig_text():
    return fig_rates([("by_words", "Longueur du texte (mots)"), ("by_emojis", "Nombre d'emojis"), ("by_lang", "Langue du texte")], 4.8)


RELABEL = {"0|by_words": "sans texte", "page_media": "pages médias", "page_brand": "pages de marques", "group": "groupe public",
           "photo": "photo", "video": "vidéo", "text": "texte seul"}


def fig_rates(panels, height=4.8):
    fig, ax = plt.subplots(1, 3, figsize=(13, height))
    for a, (key, title) in zip(ax, panels):
        rows = [{**r, "label": RELABEL.get(f"{r['label']}|{key}", RELABEL.get(r["label"], r["label"]))} for r in d[key] if r["n"] >= 15]
        v = [r["viral"] for r in rows]
        mx = max(v)
        b = a.bar(range(len(rows)), v, color=[WARM if x == mx else NEUTRAL for x in v], width=0.7)
        a.errorbar(range(len(rows)), v, yerr=[[r["viral"] - r["lo"] for r in rows], [r["hi"] - r["viral"] for r in rows]],
                   fmt="none", ecolor=INK2, lw=1.1, capsize=2.5)
        for i, r in enumerate(rows):
            a.text(i, r["hi"] + 0.012, pct(r["viral"]), ha="center", fontsize=9.5, fontweight="bold")
        a.axhline(d["viral_rate"], color=INK, lw=1, ls="--")
        many = len(rows) > 5
        a.set_xticks(range(len(rows)), [f"{r['label']}\n{'' if many else 'n = '}{n(r['n'])}" for r in rows],
                     fontsize=8.2 if many else 8.8)
        a.yaxis.set_major_formatter(lambda x, _: f"{x * 100:.0f} %")
        a.set_ylim(0, max(r["hi"] for r in rows) * 1.2)
        a.set_title(title)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("part de posts viraux (IC 95 %)")
    fig.tight_layout(w_pad=2)
    return fig


def fig_keywords():
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})
    keys = ["kw_concours", "kw_promo", "kw_urgent", "kw_ramadan", "kw_sport", "kw_aid", "has_question", "has_exclamation",
            "has_url", "has_darija"]
    _forest(ax[0], _bin(keys), d["viral_rate"])
    ax[0].set_title("Mots-clés et forme du texte")
    ax[0].set_xlabel("part de posts viraux quand le signal est présent (IC 95 %)")
    emo = sorted(d["by_emotion"], key=lambda r: r["viral"])
    _forest(ax[1], emo, d["viral_rate"])
    ax[1].set_title("Ton : émotion dominante du texte")
    ax[1].set_xlabel("part de posts viraux (IC 95 %)")
    fig.tight_layout(w_pad=2.5)
    return fig


def fig_corr():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#1e4fb8", "#9dbcf5", "#f2f3f6", "#f7b089", "#c2410c"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.12, 1]})
    Mx = np.array(d["corr"]["matrix"])
    L = d["corr"]["labels"]
    im = ax[0].imshow(Mx, cmap=cmap, vmin=-1, vmax=1)
    ax[0].set_xticks(range(len(L)), L, rotation=40, ha="right", fontsize=8.6)
    ax[0].set_yticks(range(len(L)), L, fontsize=8.6)
    for i in range(len(L)):
        for j in range(len(L)):
            ax[0].text(j, i, f"{Mx[i, j]:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center", fontsize=7.4,
                       color="white" if abs(Mx[i, j]) > 0.55 else INK)
    ax[0].grid(False)
    k = len(L) - 4
    ax[0].axhline(k - 0.5, color=INK, lw=1.2)
    ax[0].axvline(k - 0.5, color=INK, lw=1.2)
    for s in ax[0].spines.values():
        s.set_visible(False)
    ax[0].set_title("Corrélations de rang (Spearman) : variables et cibles")
    U = sorted([u for u in d["univariate"] if u["rho"] is not None], key=lambda u: -abs(u["rho"]))[:14][::-1]
    cols = [(WARM if u["rho"] > 0 else ACCENT) if (u["p"] or 1) < 0.05 else NEUTRAL for u in U]
    b = ax[1].barh(range(len(U)), [u["rho"] for u in U], color=cols, height=0.7)
    for i, u in enumerate(U):
        ax[1].text(u["rho"] + (0.006 if u["rho"] > 0 else -0.006), i, sgn(u["rho"], 2), va="center",
                   ha="left" if u["rho"] > 0 else "right", fontsize=8.8)
    ax[1].set_yticks(range(len(U)), [u["label"] for u in U], fontsize=9)
    ax[1].axvline(0, color=INK2, lw=1)
    m = max(abs(u["rho"]) for u in U) * 1.3
    ax[1].set_xlim(-m, m)
    ax[1].set_title("Les 14 variables les plus liées à l'engagement relatif")
    ax[1].set_xlabel("ρ de Spearman avec les interactions (en % de l'habitude)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2)
    return fig


def fig_ablation():
    rows = sorted(D["ablation"]["rows"], key=lambda r: r["d_auc"])
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 4.4), sharey=True)
    for a, key, title in [(ax[0], "d_auc", "Perte de ROC AUC (viral)"), (ax[1], "d_r2", "Perte de R² (interactions)")]:
        v = [r[key] for r in rows]
        b = a.barh(range(len(rows)), v, color=[ACCENT if x > 0.003 else NEUTRAL for x in v], height=0.66)
        for i, x in enumerate(v):
            a.text(x + (0.0008 if x >= 0 else -0.0008), i, sgn(x), va="center", ha="left" if x >= 0 else "right", fontsize=9)
        a.axvline(0, color=INK2, lw=1)
        a.set_title(title)
        a.grid(axis="y", visible=False)
        lo, hi = min(v + [0]), max(v)
        a.set_xlim(lo - (hi - lo) * 0.22, hi + (hi - lo) * 0.25)
    ax[0].set_yticks(range(len(rows)), [f"sans : {r['group']}  ({r['won']}/4)" for r in rows])
    fig.tight_layout(w_pad=2)
    return fig


def fig_folds():
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    for k in range(4):
        a, b = 0.6 + 0.1 * k, 0.7 + 0.1 * k
        ax.barh(3 - k, a, color=NEUTRAL, height=0.56)
        ax.barh(3 - k, b - a, left=a, color=ACCENT, height=0.56)
        ax.barh(3 - k, 1 - b, left=b, color="#eef0f4", height=0.56)
        ax.text(a / 2, 3 - k, f"apprentissage : {n(D['folds'][k]['train'])} posts", ha="center", va="center", fontsize=9.5, color=INK)
        ax.text((a + b) / 2, 3 - k, f"{n(D['folds'][k]['test'])}", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_yticks(range(4), [f"Période {4 - i}" for i in range(4)])
    ax.set_xticks([0, 0.6, 0.7, 0.8, 0.9, 1], ["plus ancien", "60 %", "70 %", "80 %", "90 %", "plus récent"])
    ax.set_xlim(0, 1)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("historique de chaque page, trié par date")
    fig.tight_layout()
    return fig


def fig_models():
    rows = sorted(D["models"], key=lambda m: m[AUC]["mean"])
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.3), sharey=True)
    for a, key, title, fmt in [(ax[0], AUC, "ROC AUC (viral) : classe-t-on bien les posts ?", lambda v: f(v, 3)),
                               (ax[1], R2, "R² des interactions (en % de l'habitude)", lambda v: sgn(v, 3))]:
        v = [m[key]["mean"] for m in rows]
        e = [m[key]["std"] for m in rows]
        b = a.barh(range(len(rows)), v, color=[FAMILY[m["family"]] for m in rows], height=0.7)
        if key == AUC:
            a.errorbar(v, range(len(rows)), xerr=e, fmt="none", ecolor=INK2, lw=1, capsize=2)
        else:
            e = [0] * len(v)
        for i, (x, s) in enumerate(zip(v, e)):
            a.text(max(x, 0) + s + (0.004 if key == AUC else 0.003), i, fmt(x), va="center", fontsize=9,
                   fontweight="bold" if rows[i]["family"] == "Ensembles" else "normal")
        a.set_title(title)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(rows)), [m["name"] for m in rows])
    ax[0].set_xlim(0.45, max(m[AUC]["mean"] + m[AUC]["std"] for m in rows) + 0.045)
    ax[0].axvline(0.5, color=INK2, lw=1, ls="--")
    lo = min(m[R2]["mean"] for m in rows)
    ax[1].set_xlim(min(lo * 1.15, -0.01), max(m[R2]["mean"] for m in rows) * 1.3 + 0.01)
    ax[1].axvline(0, color=INK2, lw=1)
    from matplotlib.patches import Patch
    fig.tight_layout(w_pad=1.5, rect=(0, 0.05, 1, 1))
    fig.legend(handles=[Patch(color=c, label=l) for l, c in FAMILY.items()], loc="lower center", ncol=5, fontsize=9.5)
    return fig


def fig_tuned():
    rows = sorted(D["tuned"], key=lambda m: m[AUC]["mean"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
    for a, key, title, fmt in [(ax[0], AUC, "ROC AUC (viral)", lambda v: f(v, 3)), (ax[1], R2, "R² interactions relatives", lambda v: f(v, 3))]:
        for i, m in enumerate(rows):
            x0, x1 = m["before"][key]["mean"], m[key]["mean"]
            col = ACCENT if m["name"] == best else NEUTRAL_DK
            a.plot([x0, x1], [i, i], color=NEUTRAL, lw=2.5, zorder=1)
            a.plot(x0, i, "o", ms=8, color="white", mec=NEUTRAL_DK, mew=1.6, zorder=2)
            a.plot(x1, i, "o", ms=9, color=col, mec="white", mew=1.4, zorder=3)
            a.annotate(fmt(x1), (max(x0, x1), i), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9.5,
                       fontweight="bold" if m["name"] == best else "normal")
        a.set_title(title)
        a.grid(axis="y", visible=False)
        xs = [m[key]["mean"] for m in rows] + [m["before"][key]["mean"] for m in rows]
        a.set_xlim(min(xs) - (max(xs) - min(xs)) * 0.12, max(xs) + (max(xs) - min(xs)) * 0.28)
    ax[0].set_yticks(range(len(rows)), [m["name"] for m in rows])
    ax[0].set_ylim(-0.6, len(rows) - 0.4)
    from matplotlib.lines import Line2D
    ax[1].legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=NEUTRAL_DK, label="réglages par défaut", ms=8),
                          Line2D([], [], marker="o", ls="", color=NEUTRAL_DK, label="après réglage", ms=8)], loc="lower right")
    fig.tight_layout(w_pad=2)
    return fig


def fig_classif():
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.25, 1.25, 0.9]})
    short = lambda s: s.replace(" (Ridge + HistGB)", "").replace(" (moyenne)", "")  # noqa: E731
    B = sorted([r for r in C["binary"] if "majoritaire" not in r["name"]], key=lambda r: r["auc"]["mean"])
    v = [r["auc"]["mean"] for r in B]
    b = ax[0].barh(range(len(B)), v, color=[ACCENT if x == max(v) else NEUTRAL for x in v], height=0.66)
    ax[0].errorbar(v, range(len(B)), xerr=[r["auc"]["std"] for r in B], fmt="none", ecolor=INK2, lw=1, capsize=2)
    for i, r in enumerate(B):
        ax[0].text(r["auc"]["mean"] + r["auc"]["std"] + 0.004, i, f(r["auc"]["mean"], 3), va="center", fontsize=9.5)
    ax[0].set_yticks(range(len(B)), [short(r["name"]) for r in B], fontsize=9.3)
    ax[0].set_xlim(0.5, max(v) + 0.07)
    ax[0].set_title("Binaire : viral / non viral (ROC AUC)")
    Mu = sorted(C["multi"], key=lambda r: r["f1"]["mean"])
    v = [r["f1"]["mean"] for r in Mu]
    ax[1].barh(range(len(Mu)), v, color=[WARM if "majoritaire" in r["name"] else ACCENT if x == max(v) else NEUTRAL for x, r in zip(v, Mu)],
               height=0.66)
    ax[1].errorbar(v, range(len(Mu)), xerr=[r["f1"]["std"] for r in Mu], fmt="none", ecolor=INK2, lw=1, capsize=2)
    for i, r in enumerate(Mu):
        ax[1].text(r["f1"]["mean"] + r["f1"]["std"] + 0.006, i, f"{f(r['f1']['mean'], 3)}  (exact. {pct(r['acc']['mean'])})", va="center", fontsize=9)
    ax[1].set_yticks(range(len(Mu)), [short(r["name"]).replace("Toujours la classe majoritaire", "Toujours « Moyen »") for r in Mu], fontsize=9.3)
    ax[1].set_xlim(0, max(v) + 0.22)
    ax[1].set_title("3 classes : faible / moyen / élevé (F1 macro)")
    cm = np.array(C["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("b", ["#f3f5f9", ACCENT])
    ax[2].imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax[2].text(j, i, f"{cmn[i, j] * 100:.0f} %\n{int(cm[i, j])}", ha="center", va="center", fontsize=9.5,
                       color="white" if cmn[i, j] > 0.55 else INK)
    ax[2].set_xticks(range(3), C["classes"])
    ax[2].set_yticks(range(3), C["classes"])
    ax[2].set_xlabel("classe prédite")
    ax[2].set_ylabel("classe réelle")
    ax[2].grid(False)
    ax[2].set_title("Confusion du meilleur")
    for a in ax[:2]:
        a.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.6)
    return fig


def fig_scatter():
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    r, p, v = np.array(E["scatter"]["real"]), np.array(E["scatter"]["pred"]), np.array(E["scatter"]["viral"])
    x, y = np.log10(1 + p), np.log10(1 + r)
    ax.scatter(x[v == 0], y[v == 0], s=9, color=NEUTRAL_DK, alpha=0.4, lw=0, label="non viral")
    ax.scatter(x[v == 1], y[v == 1], s=11, color=WARM, alpha=0.7, lw=0, label="viral (réel)")
    lim = [0.3, max(x.max(), y.max()) + 0.1]
    ax.plot(lim, lim, color=ACCENT, lw=1.6)
    for s in (np.log10(2), -np.log10(2)):
        ax.plot(lim, [lim[0] + s, lim[1] + s], color=ACCENT, lw=0.9, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    t = [1, 2, 3, 4, 5]
    ax.set_xticks(t, ["10", "100", "1 000", "10 000", "100 000"])
    ax.set_yticks(t, ["10", "100", "1 000", "10 000", "100 000"])
    ax.set_xlabel("interactions estimées avant publication")
    ax.set_ylabel("interactions réelles")
    ax.legend(loc="upper left", markerscale=1.8)
    ax.text(lim[1] - 0.05, lim[1] - 0.05 - np.log10(2) - 0.12, "÷ 2", color=ACCENT, fontsize=9, ha="right")
    fig.tight_layout()
    return fig


def fig_segments():
    S = E["segments"]
    groups = list(S)
    fig, ax = plt.subplots(figsize=(12.8, 4.9))
    x, pos, labs, heads = 0, [], [], []
    for g in groups:
        x0 = x
        for r in S[g]:
            hi = r["factor"] >= np.median([q["factor"] for gg in groups for q in S[gg]]) * 1.12
            ax.bar(x, r["factor"], width=0.72, color=WARM if hi else NEUTRAL)
            ax.text(x, r["factor"] + 0.02, "× " + f(r["factor"], 2), ha="center", fontsize=9.5, fontweight="bold")
            pos.append(x)
            labs.append(r["label"].replace(" (", "\n(") + f"\nn = {n(r['n'])}")
            x += 1
        heads.append(((x0 + x - 1) / 2, g))
        ax.axvline(x - 0.25, color=GRID, lw=1.2)
        x += 0.5
    top = max(r["factor"] for g in groups for r in S[g])
    for c, g in heads:
        ax.text(c, top * 1.13, g, ha="center", fontsize=10.5, fontweight="bold", color=INK2)
    ax.set_ylim(1, top * 1.2)
    ax.set_xticks(pos, labs, fontsize=8.8)
    ax.set_ylabel("écart médian estimation / réel (facteur)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def fig_viral():
    V = E["viral"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].plot(V["roc"]["fpr"], V["roc"]["tpr"], color=ACCENT, lw=2.2)
    ax[0].plot([0, 1], [0, 1], color=NEUTRAL_DK, lw=1, ls="--")
    ax[0].fill_between(V["roc"]["fpr"], V["roc"]["tpr"], color=ACCENT, alpha=0.08)
    ax[0].text(0.55, 0.2, f"AUC = {f(E['auc'], 3)}", fontsize=13, fontweight="bold", color=ACCENT)
    ax[0].set_xlabel("faux positifs (part des non viraux signalés)")
    ax[0].set_ylabel("posts viraux détectés")
    ax[0].set_title("Courbe ROC")
    dec = V["deciles"]
    b = ax[1].bar(range(1, 11), dec, color=[WARM if i < 2 else NEUTRAL for i in range(10)], width=0.76)
    _vlabels(ax[1], b, [f"{x * 100:.0f} %" for x in dec], size=8.8)
    ax[1].axhline(V["rate"], color=INK, lw=1, ls="--")
    ax[1].text(10.4, V["rate"] + 0.008, f"moyenne {pct(V['rate'])}", ha="right", fontsize=8.8, color=INK2)
    ax[1].set_xticks(range(1, 11))
    ax[1].set_xlabel("posts classés par P(viral), du 1er au 10e dixième")
    ax[1].set_title("Part de posts réellement viraux")
    ax[1].yaxis.set_major_formatter(lambda x, _: f"{x * 100:.0f} %")
    ax[1].set_ylim(0, max(dec) * 1.18)
    ax[1].grid(axis="x", visible=False)
    cal = V["calib"]
    w = 0.38
    xs = np.arange(len(cal))
    ax[2].bar(xs - w / 2, [c["pred"] for c in cal], width=w, color=NEUTRAL, label="probabilité annoncée")
    b = ax[2].bar(xs + w / 2, [c["real"] for c in cal], width=w, color=ACCENT, label="fréquence observée")
    ax[2].set_xticks(xs, [f"{c['label']}\nn = {c['n']}" for c in cal], fontsize=8.6)
    ax[2].yaxis.set_major_formatter(lambda x, _: f"{x * 100:.0f} %")
    ax[2].set_title("La probabilité annoncée est-elle juste ?")
    ax[2].set_xlabel("tranche de P(viral) annoncée")
    ax[2].legend(loc="upper left")
    ax[2].grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2)
    return fig


def fig_importance():
    I = D["importance"]
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    G = I["groups"][::-1]
    v = [g["auc"] for g in G]
    ax[0].barh(range(len(G)), v, xerr=[g["std"] for g in G], color=[ACCENT if x >= sorted(v)[-2] else NEUTRAL for x in v],
               height=0.64, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    ax[0].set_yticks(range(len(G)), [g["group"] for g in G])
    ax[0].axvline(0, color=INK2, lw=1)
    ax[0].set_title("Par groupe de variables")
    ax[0].set_xlabel("perte de ROC AUC quand le groupe est mélangé")
    Vv = I["variables"][::-1]
    v = [x["auc"] for x in Vv]
    ax[1].barh(range(len(Vv)), v, xerr=[x["std"] for x in Vv], color=[ACCENT if x >= sorted(v)[-3] else NEUTRAL for x in v],
               height=0.66, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    ax[1].set_yticks(range(len(Vv)), [x["label"] for x in Vv])
    ax[1].axvline(0, color=INK2, lw=1)
    ax[1].set_title("Les 12 variables les plus utilisées (hors mots du texte)")
    ax[1].set_xlabel("perte de ROC AUC quand la variable est mélangée")
    for a in ax:
        a.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2)
    return fig


# ============================================================================= diapositives
def build() -> str:
    style()
    S = []
    raw, dm = d["dist"]["raw"], d["dist"]["metrics"]
    nb_models = len(D["models"]) - 1
    tb = T[best]
    src = (f"Source : {d['n_sources']} pages et groupes Facebook publics tunisiens, {n(d['n_raw'])} publications collectées · "
           "Sujet 5, mini-projet RT4 Machine Learning")

    # 1 ---------------------------------------------------------------- titre
    S.append(dark_slide(
        f'<div class="bar"></div><div class="kicker">Sujet 5 · Predicting Trends and Engagement on Social Networks</div>'
        f'<h1 style="margin-top:22px">{TITLE}</h1>'
        f'<div class="lead">Estimer l\'engagement d\'une publication tunisienne avant sa mise en ligne</div>'
        f'<div class="who">{AUTHORS}</div><div class="where">{COURSE}<br>{SCHOOL}</div>'))

    # 2 ---------------------------------------------------------------- démarche
    steps = [
        ("Compréhension du besoin", f"Aider une page tunisienne à choisir l'heure, la longueur, le ton et les mots-clés d'un post avant de le publier"),
        ("Compréhension des données", f"{n(d['n_raw'])} publications scrapées sur {d['n_sources']} sources Facebook ; distributions, médianes, corrélations"),
        ("Préparation des données", f"Nettoyage tracé ({n(d['n_model'])} posts gardés), engagement ramené à l'habitude de chaque page, {D['n_features']['lin']:,} variables".replace(",", " ")),
        ("Modélisation", f"{nb_models} modèles comparés sur les mêmes périodes, {D['tuning']['n_trials']} réglages essayés, 3 formulations du problème"),
        ("Évaluation", "Test sur le futur de chaque page, erreurs par segment, qualité du verdict « viral »"),
        ("Déploiement", "Interface web : prédiction à chaque frappe, meilleure heure, mots qui aident"),
    ]
    cards = "".join(f'<div class="card"><div class="step"><span class="n">{i + 1}</span><div><h3>{t}</h3><div class="b">{b}</div></div></div></div>'
                    for i, (t, b) in enumerate(steps))
    S.append(slide(0, "Six phases CRISP-DM, de la collecte Facebook à l'interface de prédiction",
                   f'<div class="grid3 big" style="grid-template-rows:1fr 1fr">{cards}</div>', layout="col"))

    # 3 ---------------------------------------------------------------- besoin
    S.append(slide(1, "Savoir avant de publier si un post va marcher, et quoi changer pour qu'il marche",
                   '<div class="main">' + bullets([
                       "<b>Contexte :</b> en Tunisie, l'audience suit des rythmes précis : nuits de Ramadan, Aïd, soldes, rentrée, été, "
                       "pause déjeuner et fin de journée",
                       "<b>Problème :</b> une marque (Délice, Ooredoo, Tunisie Telecom…) ne connaît le succès d'un post qu'après l'avoir publié",
                       "<b>Objectif :</b> estimer réactions, commentaires et partages à partir du texte et de la date, puis dire quelle heure "
                       "et quels mots améliorent le résultat",
                       "<b>Critère de succès :</b> faire mieux, sur des posts futurs, que la règle « ce post fera comme d'habitude »",
                       "<b>Contraintes :</b> peu de données, pages de tailles très différentes, textes en arabe, français et darija",
                   ]) + '</div><div class="side">'
                   + card("Trois formulations du sujet", bullets([
                       f"<b>Binaire :</b> viral ou non (≥ {vm}× l'habitude de la page)",
                       "<b>3 classes :</b> engagement faible, moyen, élevé",
                       "<b>Nombre :</b> réactions, commentaires, partages"]).replace("<ul>", '<ul class="small">'))
                   + card("Mesures retenues", "ROC AUC pour « viral », R² et écart médian pour le nombre d'interactions, F1 macro pour les 3 classes")
                   + card("Règle d'or", "Le modèle ne voit que ce qui est connu <b>avant</b> la publication, et il est toujours testé sur des posts "
                          "<b>postérieurs</b> à ceux de l'apprentissage", tone="warm") + "</div>"))

    # 4 ---------------------------------------------------------------- collecte
    rows = []
    for t in ("page_media", "page_brand", "group"):
        ss = [s for s in d["sources"] if s["type"] == t]
        rows.append([f"<b>{TYPE_FR[t]}</b>", ", ".join(s["source"].replace("_", " ") for s in ss), n(sum(s["n"] for s in ss)),
                     n(float(np.median([s["median"] for s in ss])))])
    med_s = sorted(d["sources"], key=lambda s: s["median"])
    S.append(slide(2, f"{n(d['n_raw'])} publications collectées sur {d['n_sources']} pages et groupes Facebook tunisiens",
                   '<div class="flow">'
                   + card("Facebook", "pages et groupes publics, session connectée") + '<div class="arrow">➜</div>'
                   + card("social_scraper.py", "Chrome piloté par Playwright ; lecture des réponses GraphQL pendant le défilement") + '<div class="arrow">➜</div>'
                   + card("data/raw/*.csv", f"{n(d['n_raw'])} lignes × 13 colonnes, une ligne par publication", tone="accent")
                   + '</div><div class="row" style="flex:1;min-height:0;margin-top:6px"><div style="flex:2.3">'
                   + table(["Type de source", "Sources", "Posts", "Médiane d'interactions"], rows, "llrr")
                   + '<div style="height:12px"></div>'
                   + table(["Rôle", "Colonnes"], [
                       ["<b>Cibles</b>", "reactions, comments, shares"],
                       ["Connues avant publication", "text, published_at"],
                       ["Décrivent la page", "source, source_type, category, followers"],
                       ["Non utilisées", "post_id, url, scraped_at, media_type"]], cls="tight")
                   + '</div><div style="display:flex;flex-direction:column;gap:14px;justify-content:center">'
                   + kpi(f"{d['period'][0][:4]} → {d['period'][1][:4]}", "période couverte par les publications")
                   + kpi(f"× {n(med_s[-1]['median'] / max(med_s[0]['median'], 1))}",
                         f"entre la page la plus engageante ({med_s[-1]['source'].replace('_', ' ')}) et la moins engageante ({med_s[0]['source'].replace('_', ' ')})", "warm")
                   + kpi(pct(d["empty_text"], 1), "des posts sans texte (photo ou vidéo seule)", "ink")
                   + "</div></div>", layout="col"))

    # 5 ---------------------------------------------------------------- distribution
    S.append(slide(2, f"L'engagement est très asymétrique : la moyenne vaut {f(raw['mean'] / raw['median'], 1)} fois la médiane",
                   f'<div class="figbox">{img(fig_distribution())}</div><div class="kpis">'
                   + kpi(n(raw["median"]), f"interactions médianes par post (moyenne : {n(raw['mean'])})")
                   + kpi(n(raw["max"]), "interactions pour le post le plus engageant", "ink")
                   + kpi(pct(raw["top1_share"]), "des interactions viennent de 1 % des posts", "warm")
                   + kpi(f"{pct(dm['reactions']['share'])}", f"des interactions sont des réactions (commentaires {pct(dm['comments']['share'])}, "
                         f"partages {pct(dm['shares']['share'])})", "ink") + "</div>", layout="col",
                   note=f"Calculé sur les {n(d['n_model'])} posts conservés après nettoyage. Médianes par post : {n(dm['reactions']['median'])} réactions, "
                        f"{n(dm['comments']['median'])} commentaires, {n(dm['shares']['median'])} partage(s)."))

    # 6 ---------------------------------------------------------------- effet page
    pe = d["page_effect"]
    S.append(slide(2, f"La page explique {pct(pe['r2_page'])} de l'engagement brut : on prédit l'écart à l'habitude de la page",
                   f'<div class="figbox">{img(fig_pages())}</div><div class="kpis">'
                   + kpi(pct(pe["r2_page"]), "de la variance des interactions (log) s'explique par la seule identité de la page")
                   + kpi(pct(pe["r2_page_rel"]), "seulement, une fois l'engagement exprimé en % de l'habitude de la page", "ink")
                   + kpi(f"≥ {vm} ×", f"l'habitude de la page = post viral : {pct(d['viral_rate'])} des posts", "warm") + "</div>", layout="col",
                   note="Habitude de la page = médiane des interactions de ses 20 posts précédents, publiés depuis plus de 2 jours. "
                        "La médiane résiste aux posts exceptionnels (un concours à plusieurs dizaines de milliers de commentaires)."))

    # 6 bis ------------------------------------------------------------ type, média, audience
    ty = {r["label"]: r for r in d["by_typical"]}
    small, big = ty["< 50"], ty["1 000 +"]
    S.append(slide(2, f"Les pages à faible audience deviennent virales {f(small['viral'] / big['viral'], 0)} fois plus souvent "
                      f"({pct(small['viral'])} contre {pct(big['viral'])})",
                   '<div class="figbox">' + img(fig_rates([("by_type", "Type de source"), ("by_media", "Type de média"),
                                                           ("by_typical", "Interactions habituelles de la page")], 4.2))
                   + '</div>' + table(["", "Posts", "Médiane d'interactions", "Médiane en % de l'habitude", "Posts viraux"],
                                      [[f"<b>{TYPE_FR[r['label']]}</b>", n(r["n"]), n(r["median_raw"]), pct(r["median_pct"] / 100), pct(r["viral"])]
                                       for r in d["by_type"]], "lrrrr", cls="tight"), layout="col",
                   note="Un petit compteur varie plus en proportion : passer de 30 à 90 interactions arrive plus souvent que de 3 000 à 9 000. "
                        "C'est pourquoi le niveau habituel de la page est donné au modèle (pas son identité)."))

    # 7 ---------------------------------------------------------------- moment
    Hh = [r for r in d["by_hour"] if r["n"] >= 30]
    hb = sorted(Hh, key=lambda r: -r["median_pct"])
    busiest = sorted(d["by_hour"], key=lambda r: -r["n"])[:2]
    share_busy = sum(r["n"] for r in busiest) / d["n_model"]
    S.append(slide(2, f"{pct(share_busy)} des posts sortent à {busiest[0]['label']}h et {busiest[1]['label']}h, "
                      f"mais ce sont {hb[0]['label']}h et {hb[1]['label']}h qui rapportent le plus",
                   f'<div class="figbox">{img(fig_time())}</div>', layout="col",
                   note="Médiane des interactions en % de l'habitude de la page (100 % = comme d'habitude). Les heures avec moins de 30 posts "
                        "sont affichées en gris : trop peu de données pour conclure."))

    # 8 ---------------------------------------------------------------- périodes
    cal = _bin(CAL_KEYS)
    sig_up = [r for r in cal if r["n"] >= 30 and r["lo"] > d["viral_rate"]]
    sig_dn = [r for r in cal if r["n"] >= 30 and r["hi"] < d["viral_rate"]]
    rare = [r for r in cal if r["n"] < 30]
    big_dn = [r for r in sig_dn if r["n"] >= 200]
    if sig_up:
        t8 = (" et ".join(r["label"] for r in sig_up[::-1][:2]).capitalize() + f" : {pct(sig_up[-1]['viral'])} de posts viraux contre "
              f"{pct(d['viral_rate'])} en moyenne" + (f" ; {big_dn[0]['label']} : {pct(big_dn[0]['viral'])}" if big_dn else ""))
    else:
        t8 = "Aucune période du calendrier ne dépasse nettement la moyenne de posts viraux"
    S.append(slide(2, t8, f'<div class="figbox">{img(fig_periods())}</div>', layout="col",
                   note="Orange : nettement au-dessus de la moyenne ; bleu : nettement en dessous ; gris foncé : pas de différence démontrée ; "
                        "gris clair : moins de 30 posts. "
                        + (f"Périodes trop rares pour conclure : {', '.join(r['label'] for r in rare)}." if rare else "")))
    S8 = len(S) - 1

    # 9 ---------------------------------------------------------------- texte
    W = {r["label"]: r for r in d["by_words"]}
    long_ = [r for r in d["by_words"] if r["label"] in ("40-69", "70-119", "120+")]
    long_rate = sum(r["viral"] * r["n"] for r in long_) / sum(r["n"] for r in long_)
    Em = {r["label"]: r for r in d["by_emojis"]}
    S.append(slide(2, f"Les textes de 40 mots et plus sont plus souvent viraux ({pct(long_rate)} contre {pct(W['1-9']['viral'])} pour moins de 10 mots) ; "
                      f"un seul emoji fait moins bien qu'aucun",
                   f'<div class="figbox">{img(fig_text())}</div>', layout="col",
                   note="Barre orange : tranche la plus virale. Trait pointillé : moyenne de tous les posts. Attention : ces écarts mêlent l'effet du texte "
                        "et celui de la page. Les pages médias, plus souvent virales, écrivent en arabe et sans emoji ; seul le modèle sépare les deux."))
    S9 = len(S) - 1

    # 10 --------------------------------------------------------------- mots-clés et ton
    kw = _bin(["kw_concours", "kw_promo", "kw_urgent", "kw_ramadan", "kw_sport", "kw_aid"])
    kw_up = [r for r in kw if r["n"] >= 30 and r["lo"] > d["viral_rate"]]
    B = {r["var"]: r for r in d["binary"]}
    t10 = ((f"Le {kw_up[-1]['label']} ressort ({pct(kw_up[-1]['viral'])} de posts viraux)" if kw_up else "Aucun mot-clé ne ressort")
           + f" ; concours ({pct(B['kw_concours']['viral'])}) et promo ({pct(B['kw_promo']['viral'])}) restent dans la moyenne")
    S.append(slide(2, t10, f'<div class="figbox">{img(fig_keywords())}</div>', layout="col",
                   note="Mots-clés détectés en français, arabe et arabizi (ex. concours, مسابقة, kado). Émotion dominante : lexique appris à partir "
                        "des emojis des posts collectés."))
    S10 = len(S) - 1

    # 11 --------------------------------------------------------------- corrélations
    U = sorted([u for u in d["univariate"] if u["rho"] is not None], key=lambda u: -abs(u["rho"]))
    S.append(slide(2, f"Aucune variable seule ne prédit l'engagement : la plus liée atteint ρ = {sgn(U[0]['rho'], 2)}",
                   f'<div class="figbox">{img(fig_corr())}</div>', layout="col",
                   note="Barres grises : corrélation non significative à 5 %. Redondances fortes entre variables : "
                        + " ; ".join(f"{a} / {b} (ρ = {sgn(r, 2)})" for a, b, r in d["redundant"][:3]) + "."))

    # 12 --------------------------------------------------------------- préparation
    tr = D["trace"]
    rows = [["Départ", "—", n(tr[0][1])]]
    for (lab_, v), (_, prev) in zip(tr[1:], tr[:-1]):
        rows.append([lab_, n(prev - v), n(v)])
    rows.append(["<b>Total retiré</b>", f"<b>{n(tr[0][1] - tr[-1][1])}</b>", f"<b>{n(tr[-1][1])}</b>"])
    S.append(slide(3, f"Nettoyage : {n(tr[0][1] - tr[-1][1])} posts écartés ({pct(1 - tr[-1][1] / tr[0][1])}), chaque règle tracée",
                   '<div class="main">' + table(["Règle", "Retirés", "Restants"], rows, "lrr")
                   + '</div><div class="side"><h4>Décisions de préparation</h4>' + bullets([
                       "<b>Cible :</b> log(interactions / habitude de la page), séparément pour réactions, commentaires et partages",
                       "<b>Habitude calculée sur le passé seulement</b> (posts publiés depuis plus de 2 jours) : aucune fuite du futur",
                       "<b>Texte normalisé :</b> lettres arabes unifiées, voyelles courtes supprimées, lettres stylisées ramenées à la normale",
                       "<b>Publicités re-diffusées</b> retirées : sinon la même annonce serait en apprentissage et en test",
                       "<b>Prétraitements appris</b> (TF-IDF, standardisation) réappris à chaque période d'apprentissage",
                   ]).replace("<ul>", '<ul class="small">') + "</div>", layout="half"))

    # 13 --------------------------------------------------------------- variables
    ab = sorted(D["ablation"]["rows"], key=lambda r: -r["d_auc"])
    S.append(slide(3, f"{n(D['n_features']['lin'])} variables en six groupes : seul le niveau habituel de la page pèse nettement "
                      f"({sgn(ab[0]['d_auc'], 2)} d'AUC)",
                   '<div class="main"><div class="figbox">' + img(fig_ablation()) + '</div></div><div class="side">'
                   + table(["Groupe", "Exemples"], [
                       ["<b>Calendrier</b>", "heure, jour, Ramadan, Aïd, soldes, rentrée, été, créneau"],
                       ["<b>Statistiques du texte</b>", "mots, lignes, emojis, hashtags, part d'arabe, darija"],
                       ["<b>Mots-clés</b>", "concours, promo, urgent, Ramadan, sport, Aïd"],
                       ["<b>Émotions</b>", "joie, amour, tristesse, colère, peur, surprise"],
                       ["<b>Niveau habituel</b>", "log des interactions habituelles de la page"],
                       ["<b>Mots et n-grammes</b>", "TF-IDF de mots (1 500) et de 2 à 5 caractères (3 000)"]], cls="tight")
                   + "</div>",
                   note=f"On retire un groupe, on ré-entraîne (Ridge + LightGBM) et on mesure la perte sur les 4 périodes de test ; entre parenthèses, "
                        f"le nombre de périodes où le groupe aide. Référence : ROC AUC {f(D['ablation']['ref_auc'], 3)}, R² {f(D['ablation']['ref_r2'], 3)}. "
                        "Les autres groupes pèsent moins que l'écart entre deux périodes (± 0,02) : leur apport individuel n'est pas démontré."))

    # 14 --------------------------------------------------------------- familles de modèles
    fam = [
        ("Linéaires régularisés", "Ridge, Lasso, ElasticNet, Huber", "Somme pondérée des variables ; la pénalité stabilise les 4 500 colonnes TF-IDF. Huber réduit le poids des posts exceptionnels."),
        ("Noyau, voisins, réseau", "SVR, KNN, MLP", "SVR : relations non linéaires par noyau gaussien. KNN : moyenne des posts les plus semblables. MLP : une couche cachée de 64 neurones."),
        ("Forêts d'arbres", "Arbre, Random Forest, ExtraTrees", "Des centaines d'arbres sur des échantillons tirés au hasard, moyennés. L'arbre seul sert de point de comparaison."),
        ("Gradient boosting", "HistGB, XGBoost, LightGBM", "Arbres construits l'un après l'autre, chacun corrige les erreurs des précédents. Le texte est compressé en 64 dimensions (SVD)."),
        ("Ensembles", "moyennes, stacking", "Moyenne d'un modèle linéaire et d'un boosting ; stacking dont les poids sont appris sur les périodes de test passées."),
        ("Classifieurs", "Régression logistique, Random Forest, XGBoost, LightGBM", "Les algorithmes cités par le sujet, entraînés directement sur « viral » et sur les 3 classes."),
    ]
    S.append(slide(4, f"{nb_models} modèles de régression et 6 classifieurs, en six familles",
                   '<div class="grid3 big" style="grid-template-rows:1fr 1fr">' + "".join(card(a, c, sub=b) for a, b, c in fam) + "</div>", layout="col",
                   note="CatBoost n'a pas pu être testé : pas de version installable pour Python 3.14 sur ce poste."))

    # 15 --------------------------------------------------------------- validation
    S.append(slide(4, "Validation temporelle : chaque page est testée sur son propre futur, quatre fois",
                   f'<div class="main"><div class="figbox">{img(fig_folds())}</div>' + bullets([
                       "Un découpage aléatoire mélangerait passé et futur : le modèle « connaîtrait » déjà la campagne du post testé",
                       f"Réglage des hyperparamètres sur une validation <b>interne</b> (les 20 % les plus récents de l'apprentissage), jamais sur la période de test",
                       "Mêmes périodes pour tous les modèles ; scores donnés en moyenne ± écart-type des 4 périodes",
                   ]).replace("<ul>", '<ul class="small">') + '</div><div class="side">'
                   + card("Référence à battre", f"« Post typique » : prédire que le post fera comme d'habitude. ROC AUC {f(M[BASE][AUC]['mean'], 2)}, "
                          f"R² {sgn(M[BASE][R2]['mean'], 2)}.", tone="warm")
                   + card("Probabilité « viral »", "Tirée de la dispersion réelle des erreurs sur les périodes <b>précédentes</b> : "
                          "part des cas passés où l'écart aurait suffi à franchir le seuil viral.")
                   + "</div>"))

    # 16 --------------------------------------------------------------- comparaison
    reg = sorted([m for m in D["models"] if m["name"] != BASE], key=lambda m: -m[AUC]["mean"])
    fam_rank = {}
    for m in reg:
        fam_rank.setdefault(m["family"], m)
    close = sum(m[AUC]["mean"] >= reg[0][AUC]["mean"] - 0.03 for m in reg)
    S.append(slide(4, f"Tous les modèles battent la référence (AUC {f(M[BASE][AUC]['mean'], 2)}) ; les ensembles Ridge + boosting sont en tête "
                      f"({f(reg[0][AUC]['mean'], 2)})",
                   f'<div class="figbox">{img(fig_models())}</div>', layout="col",
                   note=f"Réglages fixés a priori, mêmes 4 périodes de test pour tous. Barre = moyenne, trait = écart-type entre périodes. {close} modèles sur "
                        f"{len(reg)} sont à moins de 0,03 d'AUC du premier : c'est moins que l'écart entre deux périodes, le classement fin n'est pas significatif."))
    S16 = len(S) - 1

    # 17 --------------------------------------------------------------- réglage
    S.append(slide(4, f"Le réglage des hyperparamètres ne change rien : AUC {f(tb['before'][AUC]['mean'], 3)} avant, "
                      f"{f(tb[AUC]['mean'], 3)} après pour le meilleur ensemble",f'<div class="figbox">{img(fig_tuned())}</div><div class="kpis">'
                   + kpi(f(tb[AUC]["mean"], 3), f"ROC AUC (viral) du meilleur modèle, <b>{best}</b>, sur des périodes jamais vues au réglage")
                   + kpi(f(tb[R2]["mean"], 3), "R² sur les interactions en % de l'habitude", "ink")
                   + kpi(str(D["tuning"]["n_trials"]), "combinaisons d'hyperparamètres essayées par période (Ridge, LightGBM, XGBoost, HistGB)", "ink")
                   + "</div>", layout="col",
                   note="Rond vide : réglages par défaut ; rond plein : hyperparamètres choisis sur une validation interne à l'apprentissage. "
                        "Moyenne des 4 périodes de test."))
    S17 = len(S) - 1

    # 18 --------------------------------------------------------------- classification
    cb = sorted([r for r in C["binary"] if "majoritaire" not in r["name"]], key=lambda r: -r["auc"]["mean"])
    cmu = sorted(C["multi"], key=lambda r: -r["f1"]["mean"])
    maj = next(r for r in C["multi"] if "majoritaire" in r["name"])
    S.append(slide(4, f"Classifieurs directs ou régression : même résultat en binaire (AUC {f(cb[-1]['auc']['mean'], 2)} à {f(cb[0]['auc']['mean'], 2)}) ; "
                      f"en 3 classes, F1 {f(cmu[0]['f1']['mean'], 2)} contre {f(maj['f1']['mean'], 2)} sans modèle",
                   f'<div class="figbox">{img(fig_classif())}</div>', layout="col",
                   note=f"3 classes : faible = moins de {pct(C['low'])} de l'habitude ({pct(C['class_share'][0])} des posts), moyen ({pct(C['class_share'][1])}), "
                        f"élevé = au moins {pct(C['high'])} ({pct(C['class_share'][2])}). « Via la régression » : on prédit le nombre puis on applique les seuils."))
    S18 = len(S) - 1

    # 19 --------------------------------------------------------------- évaluation
    S.append(slide(5, f"Le modèle classe bien mieux les posts que la référence (AUC {f(E['auc'], 2)} contre {f(D['eval_baseline_auc'], 2)}), "
                      "mais le nombre exact reste peu prévisible", '<div class="kpis">'
                   + kpi(f(E["auc"], 2), f"ROC AUC (viral), contre {f(D['eval_baseline_auc'], 2)} pour la référence")
                   + kpi("× " + f(E["factor_median"], 2), "écart médian entre estimation et réalité", "ink")
                   + kpi(f(E["r2_rel"], 2), f"R² sur l'écart à l'habitude de la page (référence : {sgn(M[BASE][R2]['mean'], 2)})", "ink")
                   + kpi(pct(E["within2"]), f"des estimations à moins d'un facteur 2 (référence : {pct(E['within2_typ'])})", "warm")
                   + '</div><div class="row" style="flex:1;min-height:0"><div class="figbox" style="flex:1">' + img(fig_scatter())
                   + '</div><div style="flex:1.25;display:flex;flex-direction:column;justify-content:center"><h4>Lecture</h4>' + bullets([
                       f"<b>Le nombre d'interactions est bien situé</b> (R² {f(E['r2_log_abs'], 2)} sur le log des interactions), "
                       f"mais surtout grâce au niveau habituel de la page : la référence seule atteint {f(E['r2_log_abs_typ'], 2)}",
                       f"<b>Le contenu ajoute peu au nombre :</b> le R² sur l'écart à l'habitude n'est que de {f(E['r2_rel'], 2)}",
                       f"<b>Il aide à classer :</b> corrélation de rang {f(E['spearman'], 2)} entre écart prédit et écart réel, ROC AUC {f(E['auc'], 2)}",
                       f"<b>L'erreur typique ne baisse pas :</b> {pct(E['within2'])} des estimations à moins d'un facteur 2, contre {pct(E['within2_typ'])} "
                       "en prédisant simplement l'habitude",
                       f"<b>Fourchette :</b> estimation × {f(E['interval80'][0], 2)} à × {f(E['interval80'][1], 2)} couvre 80 % des posts",
                   ]).replace("<ul>", '<ul class="small">') + "</div></div>", layout="col",
                   note=f"{n(E['n'])} posts des 4 périodes de test (les 40 % les plus récents de chaque page), jamais vus à l'apprentissage ni au réglage."))
    S19 = len(S) - 1

    # 20 --------------------------------------------------------------- segments
    S.append(slide(5, "L'erreur est plus forte pour les pages médias, les posts de texte seul et les petites audiences", f'<div class="figbox">{img(fig_segments())}</div>', layout="col",
                   note="Écart médian = médiane de max(estimation / réel, réel / estimation), prédictions hors apprentissage. × 1,5 : l'estimation "
                        "est typiquement 1,5 fois trop haute ou trop basse. En orange : segments nettement au-dessus de la médiane des segments."))
    S20 = len(S) - 1

    # 21 --------------------------------------------------------------- viral
    V = E["viral"]
    S.append(slide(5, f"Verdict viral : {pct(V['deciles'][0])} de vrais viraux dans le dixième le mieux noté, contre {pct(V['rate'])} en moyenne", f'<div class="figbox">{img(fig_viral())}</div><div class="kpis">'
                   + kpi(pct(V["deciles"][0]), f"de posts réellement viraux dans le dixième le mieux noté, contre {pct(V['rate'])} en moyenne", "warm")
                   + kpi(pct(V["precision"]), f"des posts signalés « viral » le sont vraiment (précision)", "ink")
                   + kpi(pct(V["recall"]), "des posts viraux sont signalés (rappel)", "ink") + "</div>", layout="col",
                   note=f"Probabilités calculées avec les erreurs des périodes précédentes : {n(V['n'])} posts des périodes 2 à 4. "
                        f"Verdict « viral » si P(viral) ≥ {pct(V['threshold'])}."))
    S21 = len(S) - 1

    # 22 --------------------------------------------------------------- importance
    I = D["importance"]
    words = I["words"]
    neg, pos = [w for w in words if w["poids"] < 0][:10], [w for w in words if w["poids"] > 0][::-1][:10]
    chips = lambda ws, tone: " ".join(f'<span class="tag {tone}" dir="auto">{w["mot"]}</span>' for w in ws)  # noqa: E731
    S.append(slide(5, f"Ce que le modèle utilise : « {I['groups'][0]['group'].lower()} » d'abord, puis « {I['groups'][1]['group'].lower()} »",
                   f'<div class="figbox">{img(fig_importance())}</div><div class="row">'
                   + f'<div><h4 class="warm">Mots associés à plus d\'engagement</h4><p style="line-height:2">{chips(pos, "warm")}</p></div>'
                   + f'<div><h4>Mots associés à moins d\'engagement</h4><p style="line-height:2">{chips(neg, "grey")}</p></div></div>', layout="col",
                   note=f"Importance par permutation sur les 20 % les plus récents de chaque page ({n(I['n_test'])} posts) : on mélange une variable et on mesure "
                        f"la perte de ROC AUC (référence {f(I['ref_auc'], 3)}). Mots : poids de la partie linéaire (Ridge)."))

    # 23 --------------------------------------------------------------- déploiement
    ex = example()
    S.append(slide(6, "Une interface qui estime l'engagement à chaque frappe et propose la meilleure heure",
                   '<div class="flow">'
                   + card("Brouillon", "texte (arabe, français, darija, emojis), date, interactions habituelles de la page") + '<div class="arrow">➜</div>'
                   + card("Variables", "calendrier tunisien, statistiques du texte, mots-clés, émotions, TF-IDF") + '<div class="arrow">➜</div>'
                   + card("Modèle", "Ridge + Gradient Boosting, 3 sorties : réactions, commentaires, partages") + '<div class="arrow">➜</div>'
                   + card("Réponse", "nombres estimés, P(viral), meilleure heure du jour, mots qui aident", tone="accent")
                   + '</div><div class="row" style="flex:1;min-height:0;margin-top:4px">' + ex
                   + '<div style="flex:.8;display:flex;flex-direction:column;justify-content:center;gap:12px"><h4>Livrables</h4>' + bullets([
                       "<b>models/engagement.joblib</b> : modèle entraîné sur tous les posts",
                       "<b>python -m app.live_server</b> : page web, prédiction en direct, carte horaire 7 jours × 24 h",
                       "<b>streamlit run app/streamlit_app.py</b> : prédire, meilleur moment, optimiser le texte",
                       "Fonctionne pour <b>n'importe quelle page</b> : il suffit d'indiquer ses interactions habituelles",
                   ]).replace("<ul>", '<ul class="small">') + "</div></div>", layout="col"))

    # 24 --------------------------------------------------------------- conclusion
    hp = {r["var"]: r for r in d["binary"]}
    S.append(dark_slide(
        '<div class="bar"></div><h2 style="font-size:40px">Conclusion</h2><div class="row" style="margin-top:34px;gap:56px">'
        "<div><h4>Ce qu'on retient</h4>" + bullets([
            f"<b>L'engagement brut dépend d'abord de la page</b> ({pct(pe['r2_page'])} de la variance) : la bonne cible est l'écart à l'habitude de la page",
            f"<b>Le texte et la date permettent de classer les posts avant publication :</b> ROC AUC {f(E['auc'], 2)} contre {f(D['eval_baseline_auc'], 2)} ; "
            f"{pct(V['deciles'][0])} de vrais viraux dans le dixième le mieux noté",
            f"<b>La définition de la cible a plus pesé que l'algorithme :</b> {close} modèles sur {len(reg)} se tiennent en 0,03 d'AUC, et le réglage n'apporte rien",
            f"<b>Leviers observés :</b> fin de journée ({pct(next(r for r in d['by_slot'] if r['label'] == 'fin_journee')['viral'])} de posts viraux), "
            f"rentrée ({pct(hp['is_rentree']['viral'])}), textes de 40 mots et plus ({pct(long_rate)})",
        ]) + '</div><div><h4 class="warm">Limites et perspectives</h4>' + bullets([
            f"<b>Le nombre exact reste peu prévisible :</b> R² {f(E['r2_rel'], 2)} sur l'écart à l'habitude, estimation juste à un facteur {f(E['factor_median'], 1)} près",
            f"<b>Calendrier tunisien peu couvert :</b> {n(hp['is_ramadan']['n'])} posts de Ramadan et {n(hp['is_aid']['n'])} autour de l'Aïd ; son apport n'est pas encore mesurable",
            "<b>Associations, pas causes :</b> le ton et la langue sont liés au type de page ; il faudrait des tests A/B pour conclure",
            f"<b>Collecte à élargir :</b> {d['n_sources']} sources, un seul groupe, pas d'Instagram ; images et vidéos non analysées",
            "<b>Suite :</b> scraper plusieurs Ramadans, ajouter des représentations multilingues du texte, ré-entraîner régulièrement",
        ]) + "</div></div>"))
    return S, src, dict(S8=S8, S9=S9, S10=S10, S16=S16, S17=S17, S18=S18, S19=S19, S20=S20, S21=S21, cal=cal, cb=cb, cmu=cmu,
                        reg=reg, fam_rank=fam_rank, ab=ab, U=U)


def example() -> str:
    """Deux brouillons passés dans le modèle déployé (models/engagement.joblib)."""
    from datetime import datetime
    from src.predictor import Predictor
    P = Predictor()
    when, typical = datetime(2026, 12, 18), 500
    a = P.predict("Découvrez notre nouvelle offre internet.", typical, when)
    b = P.predict("🎁 Jeu concours ! Commentez et taguez un ami pour gagner un smartphone 📱 شارك واربح معانا", typical, when)

    def box(r, title, text, tone):
        return (f'<div class="card {tone}" style="flex:1"><div class="sub">{title}</div><div class="b" dir="auto" style="font-size:13.5px">« {text} »</div>'
                f'<div class="kpi {"warm" if tone else "ink"}" style="margin-top:8px"><div class="v">{n(r["interactions"])}</div>'
                f'<div class="l">interactions estimées ({pct(r["ratio"])} de l\'habitude) · P(viral) {pct(r["score"])}'
                f' · meilleure heure : {r["best_hour"]}h</div></div></div>')
    return ('<div style="flex:1.6;display:flex;flex-direction:column;gap:10px;justify-content:center">'
            f'<h4>Exemple : page à {typical} interactions habituelles, vendredi 18 décembre 2026</h4><div class="row">'
            + box(a, "Brouillon A", "Découvrez notre nouvelle offre internet.", "line")
            + box(b, "Brouillon B", "🎁 Jeu concours ! Commentez et taguez un ami pour gagner un smartphone 📱 شارك واربح معانا", "warm")
            + "</div></div>")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    S, src, ctx = build()
    S = finalize(S, ctx)
    OUT.write_text(document(TITLE, S, src), encoding="utf-8")
    print(f"{len(S)} diapositives -> {OUT}  ({OUT.stat().st_size / 1e6:.1f} Mo)")


def finalize(S, ctx):
    """Titres qui dépendent des résultats, et conclusion."""
    return S


if __name__ == "__main__":
    main()
