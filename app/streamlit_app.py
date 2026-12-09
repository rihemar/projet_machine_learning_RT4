"""Application de déploiement (phase 6 CRISP-DM).

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import MODELS_DIR  # noqa: E402
from src.calendar_tn import period_label  # noqa: E402
from src.modeling import feature_importance  # noqa: E402
from src.predictor import Predictor  # noqa: E402

st.set_page_config(page_title="Prédiction des tendances et de l'engagement sur les réseaux sociaux : Facebook", page_icon="📈", layout="wide")
DAYS_FR = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]


@st.cache_resource
def load_predictor():
    if not (MODELS_DIR / "metadata.json").exists():
        return None
    try:
        return Predictor()
    except SystemExit:
        return None


predictor = load_predictor()
if predictor is None:
    st.error("Aucun modèle entraîné (ou modèle d'une ancienne version). Lancez d'abord : `python -m src.train`")
    st.stop()
predictor.reload_if_needed()
meta = predictor.meta
K = meta["viral_multiplier"]

# ---------------------------------------------------------------- Sidebar : la page qui publie
with st.sidebar:
    st.title("📈 Prédiction des tendances et de l'engagement sur les réseaux sociaux : Facebook")
    st.caption("Sujet 5")
    if "synthétique" in meta["data_origin"]:
        st.warning("Modèle entraîné sur le jeu **synthétique de démo**. Scrapez des données réelles puis relancez `python -m src.train`.")
    else:
        st.success(f"Données : {meta['data_origin']}")
    st.caption(f"{meta['n_posts']:,} publications · modèle : {meta['best_model']}".replace(",", " "))

    st.subheader("Votre page")
    typical = st.select_slider("Interactions habituelles par post",
                               options=[10, 20, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000, 50000, 100000],
                               value=300, help="Réactions + commentaires + partages d'un post typique de votre page. "
                                               "Le modèle ne connaît pas la page : ce nombre ramène ses prédictions à votre échelle.")

tab_pred, tab_time, tab_text, tab_perf = st.tabs(["🔮 Prédire", "🕒 Meilleur moment", "✍️ Optimiser le texte", "📊 Performances"])


def rows(text, datetimes):
    return predictor.make_rows(text, pd.DatetimeIndex(datetimes), typical)


# ---------------------------------------------------------------- Prédiction
with tab_pred:
    c1, c2 = st.columns([3, 2])
    with c1:
        text = st.text_area("Texte de la publication", height=140,
                            value="🎁 CONCOURS Ramadan : tag 3 amis et gagne un smartphone ! Chnowa ra2yekom ? #Tunisie")
    with c2:
        d = st.date_input("Date de publication", datetime.now().date())
    r = predictor.predict(text, typical, datetime.combine(d, time(0)))   # toutes les heures du jour
    viral = "🔥 VIRAL" if r["viral"] else "Pas viral"
    st.info(f"Meilleure heure : **{r['best_hour']} h** · Période : **{r['signals']['periode']}** · "
            f"Créneau : **{r['signals']['creneau']}** · Émotion : **{r['emotion']['label']}**")
    m = st.columns(5)
    m[0].metric("Réactions", f"{r['reactions']:,.0f}".replace(",", " "))
    m[1].metric("Commentaires", f"{r['comments']:,.0f}".replace(",", " "))
    m[2].metric("Partages", f"{r['shares']:,.0f}".replace(",", " "))
    m[3].metric("Total", f"{r['interactions']:,.0f}".replace(",", " "), f"{r['ratio'] * 100 - 100:+.0f} % vs habitude", delta_color="off")
    m[4].metric("Probabilité d'être viral", f"{r['score']:.0%}", viral, delta_color="off")
    st.caption(f"Viral = au moins {K:g}× vos interactions habituelles, soit {r['viral_needed']:,.0f} interactions. "
               "Les nombres sont le résultat le plus probable (la moitié des posts semblables font mieux, la moitié moins bien).".replace(",", " "))

# ---------------------------------------------------------------- Meilleur moment
with tab_time:
    st.write("Pour **le même texte**, on évalue chaque créneau horaire des 7 prochains jours à partir de la date choisie.")
    start = datetime.combine(d, time(0, 0))
    slots = [start + timedelta(hours=h) for h in range(24 * 7)]
    ps = predictor.predict_frame(rows(text, slots), typical)
    ps["jour"] = [f"{DAYS_FR[s.weekday()]} {s:%d/%m}" for s in slots]
    ps["heure"] = [s.hour for s in slots]
    ps["datetime"] = slots
    heat = ps.pivot(index="jour", columns="heure", values="p_viral").reindex(list(dict.fromkeys(ps["jour"])))
    st.caption("Probabilité d'être viral (%) par créneau")
    st.dataframe((heat * 100).style.background_gradient(cmap="YlOrRd", axis=None).format("{:.0f}"), width="stretch")
    best = ps.nlargest(5, "p_viral")
    st.subheader("Top 5 des créneaux")
    st.table(pd.DataFrame({
        "Créneau": [f"{DAYS_FR[x.weekday()]} {x:%d/%m} à {x.hour}h" for x in best["datetime"]],
        "Période": [period_label(x) for x in best["datetime"]],
        "Interactions": best["interactions"].round(0).astype(int),
        "P(viral)": best["p_viral"].map("{:.0%}".format),
    }).reset_index(drop=True))

# ---------------------------------------------------------------- Optimisation du texte
with tab_text:
    st.write("Impact estimé de petites modifications sur la publication actuelle :")
    variants = {
        "Version actuelle": text,
        "+ question au public": text.rstrip() + " Vous en pensez quoi ?",
        "+ emojis": text + " 🔥😍",
        "+ hashtag #Tunisie": text + " #Tunisie",
        "Texte court (1ère phrase)": text.split(".")[0][:120],
        "Sans lien externe": " ".join(w for w in text.split() if not w.startswith("http")),
    }
    res = pd.concat([predictor.predict_frame(rows(txt, [when]), typical) for txt in variants.values()], ignore_index=True)
    res.insert(0, "Variante", list(variants))
    res["Écart"] = (res["interactions"] / res.loc[0, "interactions"] - 1).map("{:+.0%}".format)
    show = res[["Variante", "reactions", "comments", "shares", "interactions", "Écart", "p_viral"]].copy()
    show.columns = ["Variante", "Réactions", "Commentaires", "Partages", "Total", "Écart", "P(viral)"]
    for c in ["Réactions", "Commentaires", "Partages", "Total"]:
        show[c] = show[c].round(0).astype(int)
    show["P(viral)"] = show["P(viral)"].map("{:.0%}".format)
    st.dataframe(show, width="stretch", hide_index=True)
    st.caption("Le modèle est fiable pour classer des publications entre elles, beaucoup moins pour mesurer l'effet d'un seul mot.")

    st.subheader("Variables qui augmentent / diminuent les interactions (partie linéaire du modèle)")
    fi = feature_importance(predictor.model, 20)
    if not fi.empty:
        st.bar_chart(fi.set_index("feature")["importance"])

# ---------------------------------------------------------------- Performances
with tab_perf:
    st.write("Validation temporelle sur **4 périodes futures successives** de chaque page (moyenne ± écart-type). "
             "Le modèle ne voit que le texte, la date et le niveau habituel de la page ; les cibles sont en % de l'habitude de la page. "
             f"Viral = au moins {K:g}× les interactions habituelles.")
    tbl = pd.DataFrame({n: {k: f"{v[0]:.3f} ± {v[1]:.3f}" for k, v in m_.items() if k != "temps (s)"}
                        for n, m_ in meta["cv"].items()})
    st.dataframe(tbl, width="stretch")
    st.caption(f"Modèle retenu : **{meta['best_model']}** · verdict « viral » si P(viral) ≥ {meta['viral_threshold']:.0%}")
