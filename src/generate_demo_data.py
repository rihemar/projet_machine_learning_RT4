"""Génère un jeu de données SYNTHÉTIQUE au même format que le scraper.

But : pouvoir développer et tester tout le pipeline CRISP-DM (préparation,
modélisation, évaluation, application Streamlit) avant / en complément du
scraping réel. Les données sont simulées à partir d'hypothèses réalistes sur
le comportement des internautes tunisiens (Ramadan, Aïd, soldes, heures de pointe,
type de média, ton...). Elles ne doivent PAS être présentées comme des données réelles.

    python -m src.generate_demo_data --n 12000
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_RAW, RAW_COLUMNS, SOURCES, RANDOM_STATE  # noqa: E402
from src.calendar_tn import is_aid, is_ramadan, is_rentree, is_soldes, is_summer  # noqa: E402

DEMO_DIR = DATA_RAW / "demo"

# --- Thèmes : (gabarits de texte, boost d'engagement de base, partageabilité) ---
TOPICS = {
    "actualites": {
        "faits_divers": (["Accident grave sur l'autoroute A1 près de {ville}, plusieurs blessés",
                          "عاجل: حادث مرور خطير في {ville}",
                          "Incendie dans un dépôt à {ville} : la protection civile sur place"], 1.6, 2.5),
        "politique":    (["Conseil des ministres : nouvelles mesures sur les prix",
                          "الحكومة تعلن عن إجراءات جديدة لفائدة {ville}",
                          "Débat au parlement sur la loi de finances"], 1.1, 1.3),
        "sport":        (["L'Espérance s'impose face au Club Africain {score} ! 🔴🟡",
                          "Les Aigles de Carthage qualifiés ! 🇹🇳🦅",
                          "الترجي يفوز {score} في الدربي"], 1.8, 1.6),
        "meteo":        (["Météo : fortes pluies attendues à {ville} demain ⛈️",
                          "Alerte canicule : jusqu'à 45°C à {ville} 🔥",
                          "طقس: أمطار غزيرة متوقعة"], 1.3, 2.0),
        "feuilleton":   (["Ce soir après l'iftar : épisode {n} de votre feuilleton ramadanesque 📺",
                          "Choufli 7al ce soir, qui regarde ? 😂",
                          "مسلسل رمضان: الحلقة {n} الليلة"], 1.5, 1.2),
        "economie":     (["Prix des légumes : hausse de {pct}% au marché de gros",
                          "Le dinar recule face à l'euro",
                          "Augmentation des prix du carburant à partir de demain"], 1.3, 1.8),
    },
    "telecom": {
        "promo":        (["🔥 Offre spéciale : {pct}% de bonus sur toutes les recharges ! #Promo",
                          "Nouveau forfait Internet illimité à {prix} DT/mois 📶",
                          "Promo Aïd : smartphones à prix réduits en boutique"], 1.2, 0.8),
        "concours":     (["🎁 CONCOURS : tag 3 amis et gagne un iPhone ! #Jeu",
                          "Jeu concours : répondez en commentaire pour gagner {prix} DT 🎉",
                          "مسابقة: شارك و اربح هاتف ذكي"], 2.2, 1.0),
        "service":      (["Maintenance réseau prévue cette nuit dans la région de {ville}",
                          "Comment activer votre pass Internet ? Suivez le guide ⬇️"], 0.6, 0.4),
        "evenement":    (["Partenaire officiel des Aigles de Carthage 🇹🇳 Allez la Tunisie !",
                          "Festival de Carthage : on vous y attend ce soir 🎶"], 1.4, 1.0),
    },
    "food": {
        "recette":      (["Recette ramadan : brik à l'œuf maison 😋",
                          "Chorba frik facile pour l'iftar 🍲",
                          "Recette rapide : mloukhia comme chez mamie ❤️"], 1.6, 1.5),
        "promo":        (["Nouveau goût disponible dans tous les magasins 🍓 #Nouveauté",
                          "Promo rentrée : packs yaourts à prix réduit 🎒"], 1.0, 0.6),
        "concours":     (["🎁 Concours : partage ta recette préférée et gagne un panier gourmand !",
                          "Tag la personne avec qui tu partages ton dessert 😍"], 2.0, 1.1),
        "lifestyle":    (["Pique-nique à {ville} ce week-end ? ☀️",
                          "Les meilleurs cafés de {ville} pour l'été 🌊"], 1.2, 1.3),
    },
    "bons_plans":  {"bon_plan": (["Bon plan : {pct}% de réduction chez {magasin} jusqu'à dimanche !",
                                  "Soldes : vêtements à partir de {prix} DT à {ville} 🛍️",
                                  "Quelqu'un connaît un bon plan pour un frigo pas cher ?"], 1.3, 1.6)},
    "ecommerce":   {"vente":    (["À vendre : iPhone 13 très bon état, {prix} DT, {ville}",
                                  "Nouvel arrivage robes été 👗 livraison partout en Tunisie",
                                  "Prix ? Inbox 📩"], 0.8, 0.5)},
    "automobile":  {"auto":     (["À vendre Clio 4 année 2018, {km} km, prix {prix} DT",
                                  "Quel est le prix d'une Polo 2015 aujourd'hui ? 🤔",
                                  "Avis sur la Kia Picanto pour la ville ?"], 1.0, 0.7)},
    "entraide":    {"entraide": (["Urgent : besoin de sang O- à l'hôpital de {ville}, partagez svp 🙏",
                                  "Chat perdu à {ville}, merci de partager",
                                  "Besoin d'un bon médecin à {ville}, des conseils ?"], 1.4, 2.8)},
    "voyage":      {"voyage":   (["Coucher de soleil à Sidi Bou Saïd 🌅 #Tunisie",
                                  "Djerba en été, le paradis 🏝️ #VisitTunisia",
                                  "Les plus beaux spots de {ville} à visiter"], 1.4, 1.2)},
}
VILLES = ["Tunis", "Sfax", "Sousse", "Nabeul", "Bizerte", "Gabès", "Kairouan", "Monastir", "Djerba", "Ariana"]
MAGASINS = ["Carrefour", "Monoprix", "MyTek", "Zara", "Géant"]
EMOJIS = ["😂", "❤️", "🔥", "👏", "😍", "🇹🇳", "🙏", "😱"]
DARIJA = ["Chnowa ra2yekom ?", "3aychin !", "Barcha behi 👌", "Ya3tikom saha", "Kol 3am w entouma bekhir"]

BASE_RATE = {"page_media": 0.00045, "page_brand": 0.00020, "group": 0.0012, "instagram": 0.010}
MEDIA_MULT = {"video": 1.6, "photo": 1.25, "link": 0.7, "text": 0.85, "carousel": 1.4}
HOUR_MULT = np.array([0.55, 0.45, 0.35, 0.3, 0.3, 0.35, 0.5, 0.7, 0.85, 0.9, 0.9, 1.0,
                      1.35, 1.4, 1.1, 1.0, 1.05, 1.3, 1.45, 1.5, 1.45, 1.4, 1.2, 0.85])


def _fill(t: str, rng) -> str:
    return t.format(ville=rng.choice(VILLES), score=f"{rng.integers(0,4)}-{rng.integers(0,3)}",
                    n=rng.integers(1, 30), pct=rng.choice([10, 20, 30, 50]), prix=rng.choice([15, 29, 49, 250, 1200, 35000]),
                    magasin=rng.choice(MAGASINS), km=rng.integers(30, 200) * 1000)


def _sample_datetime(rng, start: datetime, days: int) -> datetime:
    d = start + timedelta(days=int(rng.integers(0, days)))
    if is_ramadan(d.date()):   # plus de publications la nuit pendant le Ramadan
        p = HOUR_MULT.copy(); p[19:] *= 2.0; p[:2] *= 2.5
    else:
        p = HOUR_MULT.copy()
    p[2:7] *= 0.3
    hour = int(rng.choice(24, p=p / p.sum()))
    return d.replace(hour=hour, minute=int(rng.integers(0, 60)))


def generate(n: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start, end = datetime(2023, 1, 1), datetime(2026, 10, 31)
    days = (end - start).days
    names = list(SOURCES)
    weights = np.array([3 if SOURCES[s]["type"] == "page_media" else 1.5 if SOURCES[s]["type"] == "group" else 1 for s in names], float)
    rows = []
    for i in range(n):
        src = names[rng.choice(len(names), p=weights / weights.sum())]
        meta = SOURCES[src]
        topics = TOPICS[meta["category"]]
        dt = _sample_datetime(rng, start, days)
        d = dt.date()
        ram, aid, sol, ren, sum_ = is_ramadan(d), is_aid(d), is_soldes(d), is_rentree(d), is_summer(d)

        # choix du thème selon la période
        tnames = list(topics)
        tw = np.ones(len(tnames))
        for k, t in enumerate(tnames):
            if ram and t in ("feuilleton", "recette"): tw[k] = 4
            if not ram and t == "feuilleton": tw[k] = 0.1
            if (sol or aid or ren) and t in ("promo", "bon_plan"): tw[k] = 3
        topic = tnames[rng.choice(len(tnames), p=tw / tw.sum())]
        templates, topic_boost, shareability = topics[topic]
        text = _fill(rng.choice(templates), rng)

        # enrichissements de style
        if rng.random() < 0.25: text += " " + rng.choice(DARIJA)
        n_emo = rng.poisson(0.8)
        text += " " + "".join(rng.choice(EMOJIS, n_emo)) if n_emo else ""
        if rng.random() < 0.25: text += " #Tunisie"
        if rng.random() < 0.15: text += " Plus de détails : https://bit.ly/x" + str(rng.integers(1000, 9999))
        if rng.random() < 0.20:   # textes longs
            text += " " + " ".join(["Selon nos informations, la situation reste à suivre de près."] * int(rng.integers(1, 6)))
        if rng.random() < 0.08: text = text.upper()

        if meta["type"] == "instagram":
            media = rng.choice(["photo", "video", "carousel"], p=[0.5, 0.3, 0.2])
        else:
            media = rng.choice(["photo", "video", "link", "text"], p=[0.45, 0.2, 0.2, 0.15])

        # ---- modèle génératif de l'engagement ----
        hour_m = HOUR_MULT[dt.hour]
        if ram and (dt.hour >= 20 or dt.hour < 2): hour_m *= 1.8           # pic nocturne ramadan
        if ram and 16 <= dt.hour < 19: hour_m *= 0.7                         # creux avant l'iftar
        period_m = 1.0
        if ram and topic in ("feuilleton", "recette"): period_m *= 1.9
        if aid: period_m *= 1.3 if topic not in ("promo", "concours") else 1.6
        if sol and topic in ("promo", "bon_plan", "vente"): period_m *= 1.7
        if ren and topic in ("promo", "bon_plan"): period_m *= 1.4
        if sum_ and topic in ("voyage", "lifestyle", "meteo"): period_m *= 1.5
        if dt.weekday() >= 5: period_m *= 1.1
        n_words = len(text.split())
        length_m = 1.15 if 8 <= n_words <= 30 else (0.7 if n_words > 60 else 0.95)
        style_m = (1.1 if "?" in text else 1.0) * (1.08 if n_emo else 1.0) * (0.85 if text.isupper() else 1.0) * (0.85 if "http" in text else 1.0)

        mu = meta["followers"] * BASE_RATE[meta["type"]] * hour_m * period_m * MEDIA_MULT[media] * topic_boost * length_m * style_m
        total = mu * rng.lognormal(0, 0.75)                                   # bruit (viralité imprévisible)
        if rng.random() < 0.015: total *= rng.uniform(5, 15)                   # quelques posts ultra-viraux

        comment_ratio = 0.35 if topic == "concours" else (0.25 if "?" in text else 0.08)
        share_ratio = 0.05 * shareability
        reactions = int(total)
        comments = int(total * comment_ratio * rng.lognormal(0, 0.4))
        shares = int(total * share_ratio * rng.lognormal(0, 0.5))
        if meta["type"] == "instagram": shares = 0

        rows.append({
            "post_id": f"demo_{i:06d}", "source": src, "source_type": meta["type"], "category": meta["category"],
            "followers": meta["followers"], "published_at": dt.isoformat(), "text": text, "media_type": media,
            "reactions": reactions, "comments": comments, "shares": shares, "url": "",
            "scraped_at": (dt + timedelta(days=7)).isoformat(timespec="seconds"),
        })
    return pd.DataFrame(rows)[RAW_COLUMNS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    df = generate(args.n)
    out = DEMO_DIR / "demo_synthetic.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"{len(df)} publications synthétiques -> {out}")
