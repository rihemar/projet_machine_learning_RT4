"""Chargement, nettoyage, ingénierie des variables et construction des cibles."""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (AUDIENCE_STAT, DATA_RAW, HISTORY_LAG_DAYS, HISTORY_WINDOW, MIN_POST_AGE_DAYS,  # noqa: E402
                    USE_AUDIENCE_FEATURE, VIRAL_MULTIPLIER)
from src.calendar_tn import calendar_features  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Normalisation du texte (arabe / français / darija)
# ---------------------------------------------------------------------------
_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")   # tachkil + tatweel
_INVISIBLE = re.compile(r"[️​-‏‪-‮⁦-⁩]")             # sélecteurs emoji, marques RTL
_AR_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"})


def normalize_text(s: str) -> str:
    """Forme canonique pour comparer les mots :
    - NFKC : les lettres « stylisées » (𝙁𝙧𝙞𝙙𝙖𝙮) redeviennent des lettres normales ;
    - minuscules, suppression des voyelles courtes arabes et du tatweel ;
    - unification des variantes de lettres (أإآ→ا, ة→ه, ى→ي) ;
    - suppression des caractères invisibles (❤️ devient ❤).
    """
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = _AR_DIACRITICS.sub("", s)
    s = _INVISIBLE.sub("", s)
    return s.translate(_AR_LETTERS)


# Mots-outils (forme normalisée : minuscules, ة→ه, أ→ا, ى→ي) : sans contenu propre, jamais affichés seuls.
STOPWORDS = set("""
le la les l de des du d un une et en a à au aux pour par sur dans avec sans ce cet cette ces c est sont
qui que qu quoi vous nous on il elle ils elles je j tu ne n pas plus ou mais se s sa son ses leur leurs
votre vos notre nos mon ma mes ton ta tes y tout tous toute toutes très the and of to for in on with
w fi el l bech bch eli elli li mta3 m3a 3la ya wala walla ama kif ken
في من على الي الى عن مع هذا هذه هذي هاذا هاذي ذلك التي الذي اللي الي و او ثم كل ما لا ان انه كان قد
بعد قبل حتى هو هي هم انت انتم نحن متاع متع باش بش فيه فيها عليك عليكم ليك ليكم لكم بيك بيكم يا لل هل ولا غير شي حاجه كيف وقت كان الله شاء ان_شاء
""".split())
STOPWORDS = {normalize_text(w) for w in STOPWORDS}    # même normalisation que le texte (على -> علي)


# ---------------------------------------------------------------------------
# 1. Chargement
# ---------------------------------------------------------------------------
def load_raw(prefer_real: bool = True) -> tuple[pd.DataFrame, str]:
    """Charge les CSV scrapés (data/raw/*.csv). À défaut, charge le jeu synthétique de démo."""
    real = sorted(DATA_RAW.glob("*.csv"))
    if prefer_real and real:
        df = pd.concat([pd.read_csv(f, dtype={"post_id": str}) for f in real], ignore_index=True)
        return df, f"réel ({len(real)} fichiers scrapés)"
    demo = DATA_RAW / "demo" / "demo_synthetic.csv"
    if not demo.exists():
        from src.generate_demo_data import DEMO_DIR, generate
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        generate(12000).to_csv(demo, index=False, encoding="utf-8")
    return pd.read_csv(demo, dtype={"post_id": str}), "synthétique (démo)"


# ---------------------------------------------------------------------------
# 2. Nettoyage
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame, min_age_days: float = MIN_POST_AGE_DAYS, verbose: bool = False) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()
    df = df.drop_duplicates("post_id")
    n_id = len(df)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df["scraped_at"] = pd.to_datetime(df["scraped_at"], errors="coerce")
    df = df.dropna(subset=["published_at"])
    for c in ("reactions", "comments", "shares", "followers"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)
    # Les posts sans texte (photo / vidéo seule) sont conservés : ce sont de vraies publications.
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["media_type"] = df["media_type"].fillna("text")

    # Un post scrapé trop tôt après publication n'a pas encore son engagement final.
    age = (df["scraped_at"] - df["published_at"]).dt.total_seconds() / 86400
    df = df[age.isna() | (age >= min_age_days)]
    n_age = len(df)

    # Publicités re-diffusées : même texte publié plusieurs fois par la même page.
    # Les variables explicatives sont identiques ; si des copies se retrouvaient en
    # apprentissage ET en test, le score de test serait gonflé. On garde la 1re diffusion.
    df = df.sort_values("published_at")
    key = df["text"].map(normalize_text).str.replace(r"\s+", " ", regex=True)
    repost = key.ne("") & pd.DataFrame({"s": df["source"], "k": key}).duplicated()
    df = df[~repost]
    if verbose:
        print(f"Nettoyage : {n0} posts -> {len(df)} | doublons post_id : {n0 - n_id} | "
              f"trop récents (< {min_age_days:g} j) : {n_id - n_age} | publicités re-diffusées : {int(repost.sum())}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Variables textuelles
# ---------------------------------------------------------------------------
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
ARABIC_RE = re.compile(r"[؀-ۿ]")
DARIJA_RE = re.compile(r"\b\w*[a-z][3795]\w*\b|\b[3795][a-z]\w*\b", re.I)   # arabizi : 3aychin, ya3tik, 7al...

# Préfixes arabes collés au mot : و (et), ف, ب (avec), ل (pour), ال (le)...
_AR_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال", "و", "ف", "ب", "ل")
_AR_PFX_RE = "(?:وال|بال|فال|كال|لل|ال|و|ف|ب|ل)?"


def _kw(latin: str, arabic: str = "", arabic_prefix: str = _AR_PFX_RE) -> re.Pattern:
    """Mot-clé appliqué au texte normalisé.
    - Latin : mot entier (« tag » ne capte plus « partager », « aid » ne capte plus « aide »).
    - Arabe : début de mot, préfixes collés autorisés, suffixes libres (والربح, عروضنا...).
    """
    parts = [rf"(?<!\w)(?:{latin})(?!\w)"]
    if arabic:
        parts.append(rf"(?<!\w){arabic_prefix}(?:{arabic})")
    return re.compile("|".join(parts))


KEYWORDS = {
    "kw_concours": _kw(r"concours|jeux? concours|gagn\w*|cadeaux?|kado|quiz|giveaway|tirage au sort|"
                       r"comment(?:ez|er|aire)|tag|tague[rz]|taggez|identifie[rz]",
                       r"مسابق|اربح|تربح|يربح|ربح|كادو|هديه|هدايا|علق|تعليق|كومنت|سحب"),
    "kw_promo": _kw(r"promos?|promotions?|offres?|r[ée]ductions?|remises?|soldes?|bons? plans?|prix|"
                    r"gratuit\w*|bonus|\d+ ?%|-\d+ ?%",
                    r"تخفيض|تخفيضات|عرض|عروض|بروموسيون|برومو|مجان|بونيس|بونوس|ريميز"),
    "kw_urgent": _kw(r"urgent|alerte|breaking|flash|derni[èe]re minute", r"عاجل"),
    "kw_ramadan": _kw(r"ramadan|ramadhan|romdhane|iftar|ftour|s7our|shour|feuilletons?|choufli",
                      r"رمضان|افطار|فطور|سحور|مسلسل|سهريه"),
    "kw_sport": _kw(r"esp[ée]rance|club africain|[ée]toile du sahel|css|aigles de carthage|matchs?|derby|"
                    r"football|ligue \d|coupe|champions",
                    r"الترجي|ترجي|الافريقي|النجم الساحلي|الصفاقسي|مباراه|ماتش|كوره|منتخب|بطوله|دربي"),
    # « عيد » sans le préfixe ب ni ف : sinon « بعيد » (loin) et « سعيد » seraient captés.
    "kw_aid": _kw(r"a[iï]d|eid|3id|3ayed|kol 3am", r"عيد|اضحي|علوش", arabic_prefix="(?:وال|بال|لل|ال|و)?"),
}

def content_tokens(norm: str) -> list[str]:
    """Mots du texte normalisé, sans les mots-outils (على, في, de, la...) : utilisé par le TF-IDF.
    Les mots-outils n'ont pas de sens seuls ; leurs poids ne reflétaient que le style des pages."""
    return [t for t in re.findall(r"(?u)\b\w\w+\b", norm) if t not in STOPWORDS]


def _tokens(norm: str) -> set[str]:
    """Mots du texte normalisé + leur forme sans préfixe arabe (والحادث -> حادث)."""
    toks = set(re.findall(r"\w+", norm))
    for t in list(toks):
        for p in _AR_PREFIXES:
            if t.startswith(p) and len(t) - len(p) >= 3:
                toks.add(t[len(p):])
                break
    return toks


def text_features(text: pd.Series) -> pd.DataFrame:
    t = text.fillna("").astype(str).map(lambda s: unicodedata.normalize("NFKC", s))
    norm = t.map(normalize_text)
    n_chars = t.str.len()
    letters = t.str.count(r"[A-Za-zÀ-ÿ]")
    out = pd.DataFrame({
        "n_chars": n_chars,
        "n_words": t.str.split().str.len().fillna(0),
        "n_lines": t.str.count("\n") + (n_chars > 0),
        "n_hashtags": t.str.count(r"#\w+"),
        "n_mentions": t.str.count(r"@\w+"),
        "n_emojis": t.map(lambda s: len(EMOJI_RE.findall(s))),
        "has_url": t.str.contains(r"https?://", regex=True).astype(int),
        "has_question": t.str.contains(r"\?|؟", regex=True).astype(int),
        "has_exclamation": t.str.contains("!").astype(int),
        "upper_ratio": (t.str.count(r"[A-Z]") / letters.replace(0, np.nan)).fillna(0),
        "arabic_ratio": (t.map(lambda s: len(ARABIC_RE.findall(s))) / n_chars.replace(0, np.nan)).fillna(0),
        "has_darija": t.map(lambda s: int(bool(DARIJA_RE.search(s)))),
    }, index=text.index)
    # Émotions : lexique appris à partir des emojis des posts collectés (src/emotion_lexicon.py)
    from src.emotion_lexicon import EMOTIONS, dominant_emotion, emotion_scores
    scores = t.map(emotion_scores)
    for e in EMOTIONS:
        out[f"emo_{e}"] = scores.map(lambda d, e=e: d[e])
    out["emotion"] = scores.map(dominant_emotion)
    for k, pat in KEYWORDS.items():
        out[k] = norm.map(lambda s: int(bool(pat.search(s))))
    return out


# ---------------------------------------------------------------------------
# 4. Référence de la page : niveaux habituels (utilisés UNIQUEMENT pour normaliser les cibles)
# ---------------------------------------------------------------------------
METRICS = ["reactions", "comments", "shares"]


def interactions(df: pd.DataFrame) -> pd.Series:
    return df["reactions"] + df["comments"] + df["shares"]


def page_medians(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque post : niveau habituel de SA page juste avant lui, pour chaque mesure
    (réactions, commentaires, partages, interactions totales) = médiane (ou moyenne, voir AUDIENCE_STAT)
    des 20 posts précédents publiés depuis plus de 2 jours. NaN pour les premiers posts d'une page.

    Ces niveaux servent seulement à exprimer l'engagement d'un post en pourcentage de l'habitude de
    sa page. Le modèle ne les voit jamais : il ne connaît que le texte, la date et le type de média.
    """
    h = pd.DataFrame({"source": history["source"].to_numpy(), "t_h": pd.to_datetime(history["published_at"]).to_numpy()})
    for m in METRICS:
        h[m] = history[m].to_numpy(dtype=float)
    h["total"] = h[METRICS].sum(axis=1)
    h = h.dropna(subset=["t_h"]).sort_values("t_h", kind="stable").reset_index(drop=True)
    cols = [*METRICS, "total"]
    for c in cols:
        h[f"med_{c}"] = h.groupby("source")[c].transform(
            lambda s: getattr(s.rolling(HISTORY_WINDOW, min_periods=3), AUDIENCE_STAT)())
    q = pd.DataFrame({"source": df["source"].to_numpy(),
                      "t": pd.to_datetime(df["published_at"]).to_numpy() - np.timedelta64(int(HISTORY_LAG_DAYS * 24), "h"),
                      "_i": np.arange(len(df))}).sort_values("t", kind="stable")
    a = pd.merge_asof(q, h[["t_h", "source", *[f"med_{c}" for c in cols]]], left_on="t", right_on="t_h",
                      by="source", allow_exact_matches=False, direction="backward")
    return a.set_index("_i").sort_index()[[f"med_{c}" for c in cols]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Variables explicatives : uniquement le post lui-même (texte et date de publication)
# ---------------------------------------------------------------------------
from src.emotion_lexicon import EMOTIONS  # noqa: E402

CALENDAR_FEATURES = ["hour_sin", "hour_cos", "hour", "day_of_week", "month", "is_weekend", "is_ramadan", "is_aid",
                     "is_soldes", "is_rentree", "is_summer", "is_school_holiday", "is_exam_period", "is_national_day",
                     "is_religious_feast", "is_valentine", "is_new_year", "is_peak_hour"]
TEXT_NUMERIC = ["n_chars", "n_words", "n_lines", "n_hashtags", "n_mentions", "n_emojis", "has_url", "has_question",
                "has_exclamation", "upper_ratio", "arabic_ratio", "has_darija", *KEYWORDS, *[f"emo_{e}" for e in EMOTIONS]]
AUDIENCE_FEATURE = "log_typical"      # log des interactions habituelles (seulement si USE_AUDIENCE_FEATURE)
NUMERIC_FEATURES = [*CALENDAR_FEATURES, *TEXT_NUMERIC] + ([AUDIENCE_FEATURE] if USE_AUDIENCE_FEATURE else [])
CATEGORICAL_FEATURES = ["time_slot", "emotion"]   # le type de média n'est pas utilisé : seul le texte compte
TEXT_FEATURE = "text"


def build_features(df: pd.DataFrame, typical=None) -> pd.DataFrame:
    """Variables connues AVANT publication et indépendantes de la page : texte et date de publication.
    ``typical`` (interactions habituelles) n'est ajouté que si USE_AUDIENCE_FEATURE est activé."""
    # Variables textuelles calculées une seule fois par texte distinct (carte horaire : 168 lignes, 1 texte)
    texts = df["text"].fillna("").astype(str).reset_index(drop=True)
    uniq = pd.Series(texts.unique())
    tf = text_features(uniq).set_index(uniq).loc[texts].reset_index(drop=True)
    X = pd.concat([
        df[["text", "published_at"]].reset_index(drop=True),
        calendar_features(df["published_at"]).reset_index(drop=True),
        tf,
    ], axis=1)
    if USE_AUDIENCE_FEATURE:
        X[AUDIENCE_FEATURE] = np.log1p(np.broadcast_to(np.asarray(typical, dtype=float), (len(X),)))
    return X


# ---------------------------------------------------------------------------
# 6. Cibles : engagement en pourcentage de l'habitude de la page
# ---------------------------------------------------------------------------
TARGETS = [f"rel_{m}" for m in METRICS]


def make_targets(df: pd.DataFrame, med: pd.DataFrame) -> pd.DataFrame:
    """Cibles normalisées (indépendantes de la taille de la page).

    rel_<mesure> = log((1 + valeur) / (1 + médiane de la page))   0 = comme d'habitude, +0,69 = 2x, -0,69 = /2
    pct_<mesure> = (1 + valeur) / (1 + médiane) x 100             la même chose en pourcentage
    viral        = interactions >= VIRAL_MULTIPLIER x interactions habituelles de la page
    valid        = la page a déjà un historique (sinon le post est exclu)
    Les nombres bruts restent disponibles (colonnes raw_*) pour l'évaluation, pas pour le modèle.
    """
    out = pd.DataFrame(index=range(len(df)))
    tot = interactions(df).to_numpy(dtype=float)
    for m in METRICS:
        x, md = df[m].to_numpy(dtype=float), med[f"med_{m}"].to_numpy()
        out[f"rel_{m}"] = np.log1p(x) - np.log1p(md)
        out[f"pct_{m}"] = (1 + x) / (1 + md) * 100
    md_t = med["med_total"].to_numpy()
    out["rel_interactions"] = np.log1p(tot) - np.log1p(md_t)
    out["pct_interactions"] = (1 + tot) / (1 + md_t) * 100
    out["viral"] = (tot >= VIRAL_MULTIPLIER * md_t).astype(int)
    if "followers" in df:
        out["interactions_per_1k_followers"] = tot / np.maximum(df["followers"].to_numpy(dtype=float), 1) * 1000
    out["valid"] = ~np.isnan(md_t)
    # pour l'évaluation uniquement (jamais donnés au modèle)
    for m in METRICS:
        out[f"raw_{m}"] = df[m].to_numpy(dtype=float)
        out[f"med_{m}"] = med[f"med_{m}"].to_numpy()
    out["raw_interactions"] = tot
    out["med_interactions"] = md_t
    return out
