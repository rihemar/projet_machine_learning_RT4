"""Configuration globale du projet - Sujet 5 : Predicting Trends and Engagement on Social Networks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
FB_SESSION_DIR = ROOT / ".fb_session"          # profil navigateur Playwright (cookies de connexion)

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Sources à scraper (pages Facebook médias + groupes publics + Instagram)
# Les "followers" servent à normaliser l'engagement (une page de 3M d'abonnés
# n'a pas la même échelle qu'un groupe de 50k membres). Mettez-les à jour
# avec la valeur affichée sur la page au moment du scraping.
# ---------------------------------------------------------------------------
SOURCES = {
    # --- Pages Facebook médias / actualités ---
    "mosaique_fm":  {"url": "https://www.facebook.com/radiomosaiquefm",  "type": "page_media", "category": "actualites", "followers": 8_000_000},
    "shems_fm":     {"url": "https://www.facebook.com/ShemsFm",          "type": "page_media", "category": "actualites", "followers": 3_700_000},
    "nessma":       {"url": "https://www.facebook.com/nessma.tv",         "type": "page_media", "category": "actualites", "followers": 9_300_000},
    "jawhara_fm":   {"url": "https://www.facebook.com/JawharaFM",         "type": "page_media", "category": "actualites", "followers": 5_000_000},
    # --- Pages de marques (campagnes tunisiennes) ---
    "ooredoo":   {"url": "https://www.facebook.com/ooredootn",    "type": "page_brand", "category": "telecom",    "followers": 3_100_000},
    "orange":   {"url": "https://www.facebook.com/orange.tn",    "type": "page_brand", "category": "telecom",    "followers": 31_000_000},
    "tunisie_telecom": {"url": "https://www.facebook.com/TunisieTelecom", "type": "page_brand", "category": "telecom",    "followers": 3_600_000},
    "delice":       {"url": "https://www.facebook.com/delicetunisie",      "type": "page_brand", "category": "food",       "followers": 208_000},
    "zen":     {"url": "https://www.facebook.com/ZEN.Tunisie",      "type": "page_brand", "category": "clothing",       "followers": 1_500_000},
    "tom":     {"url": "https://www.facebook.com/biscuitsTomtn",      "type": "page_brand", "category": "food",       "followers": 306_000},
    "lilas":     {"url": "https://www.facebook.com/LilasProduitsDeNettoyage",      "type": "page_brand", "category": "higienne",       "followers": 120_000},
    "maestro":     {"url": "https://www.facebook.com/maestrochocolat",      "type": "page_brand", "category": "food",       "followers": 825_000},
    "Judy":     {"url": "https://www.facebook.com/JudyTunisie",      "type": "page_brand", "category": "higienne",       "followers": 514_000},
    "elmazraa":     {"url": "https://www.facebook.com/ElMazraaTN",      "type": "page_brand", "category": "food",       "followers": 1_000_000},
    # --- Groupes Facebook publics (remplacez par les URL réelles des groupes) ---
    "mauvais_plan_tunisie":  {"url": "https://www.facebook.com/groups/mauvaisplantunisieofficiel",  "type": "group", "category": "bons_plans",  "followers": 783_000},
   }

# Colonnes standard produites par le scraper et attendues par le pipeline
RAW_COLUMNS = [
    "post_id", "source", "source_type", "category", "followers",
    "published_at", "text", "media_type", "reactions", "comments", "shares", "url", "scraped_at",
]

# Définition des cibles
# Interactions = réactions + commentaires + partages (le total affiché par Facebook).
# Audience : interactions d'un post TYPIQUE de la page = médiane de ses 20 posts précédents.
# Dans l'interface, l'utilisateur saisit ce nombre pour sa propre page.
# La médiane est plus fiable que la moyenne, tirée vers le haut par quelques posts exceptionnels
# (un concours à 65 000 commentaires) : ROC AUC (viral) 0,73 avec la médiane contre 0,58 avec la moyenne.
AUDIENCE_STAT = "median"       # "median" (recommandé) ou "mean"
VIRAL_MULTIPLIER = 3.0         # viral = au moins 3x les interactions d'un post typique (~18 % des posts)
RANDOM_STATE = 42
# Le modèle peut recevoir le niveau d'interactions habituel de la page (le curseur de l'interface) comme
# variable. False : il ne voit que le texte, la date et le type de média (indépendant de la page).
# True : il voit aussi ce niveau (pas l'identité de la page). Sur les données actuelles :
# ROC AUC (viral) ≈ 0,59 sans, ≈ 0,7 avec.
USE_AUDIENCE_FEATURE = True

# Préparation des données
MIN_POST_AGE_DAYS = 3.0        # engagement considéré comme stabilisé après 3 jours
HISTORY_WINDOW = 20            # nb de posts précédents pour calculer le post typique de la page
HISTORY_LAG_DAYS = 2.0         # seul l'engagement des posts publiés il y a > 2 jours est connu (stabilisé)
