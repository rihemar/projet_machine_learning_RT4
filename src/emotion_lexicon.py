"""Lexique d'émotions appris à partir des emojis des publications collectées.

    python -m src.emotion_lexicon            # construit data/processed/emotion_lexicon.json

Principe (supervision faible)
-----------------------------
1. Chaque emoji « graine » est associé à une émotion (😢 -> tristesse, 😡 -> colère, 😱 -> peur...).
2. Une publication qui contient ces emojis reçoit les émotions correspondantes.
3. Pour chaque mot (texte normalisé : arabe, français, darija), on mesure s'il apparaît plus souvent
   dans les publications d'une émotion que dans les autres : log-odds ratio avec prior de Dirichlet
   informatif (Monroe, Colaresi & Quinn, 2008), exprimé en z-score. Un mot est retenu pour une
   émotion si z >= Z_MIN.
4. Le lexique (emojis + mots appris + quelques mots-graines écrits à la main) sert ensuite à
   détecter l'émotion de n'importe quel texte, même sans emoji (``emotion_scores``).

Le lexique n'utilise que le texte (jamais l'engagement) : il ne crée pas de fuite de données.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED  # noqa: E402

LEXICON_PATH = DATA_PROCESSED / "emotion_lexicon.json"
EMOTIONS = ["joie", "amour", "tristesse", "colere", "peur", "surprise"]
EMOTION_LABELS = {"joie": "Joie", "amour": "Amour", "tristesse": "Tristesse", "colere": "Colère",
                  "peur": "Peur / inquiétude", "surprise": "Surprise", "neutre": "Neutre"}

# Emojis graines (forme sans sélecteur de variante U+FE0F). 🎁 est volontairement absent :
# c'est un marqueur de promotion, pas d'émotion.
SEED_EMOJIS = {
    "joie": "😀😃😄😁😆😂🤣😊🙂😉🥳🎉🎊👏🙌👍✨🔥💪🤩😎☺😋😜😝🤗💯✌",
    "amour": "❤😍🥰😘💕💖💗💓💞💘💝♥🌹💐😻🤍💙💚💛💜🧡",
    "tristesse": "😢😭😔😞😟🥺💔😿🙁☹😪🥀😩😫",
    "colere": "😡😠🤬👿💢😤👎",
    "peur": "😨😰😱😧😦😬⚠🚨😥😓🆘",
    "surprise": "😮😯😲🤯😳😵‼⁉👀🫢😱",
}
# Mots graines (déjà normalisés par normalize_text au chargement) : français, arabe, darija.
SEED_WORDS = {
    "joie": "bravo felicitations félicitations mabrouk mabrouuk super génial genial top heureux joie fête victoire "
            "gagnant behi barcha bnin saha sa7a مبروك مبارك تهانينا فرحه فرحة رائع روعه ممتاز برافو نجاح فوز تاهل",
    "amour": "amour love aime adore coeur cœur nhebek n7ebek حب نحبك احبك قلبي عشق",
    "tristesse": "décès deces décédé condoléances deuil triste tristesse perte regret yarhmou rahimahou "
                 "وفاه توفي توفيت رحمه يرحم يرحمه يرحمها رحمها رحمه_الله المرحوم المرحومه تعازي حزن حزين فقدان الفقيد",
    "colere": "scandale honte inacceptable colère colere révolte injustice arnaque فضيحه عيب غضب ظلم سرقه حرام",
    "peur": "alerte urgent danger accident grave attention prudence vigilance crise hausse pénurie inquiétude "
            "عاجل حادث خطير خطر تحذير انتباه حريق غرق ازمه نقص ارتفاع انقطاع",
    "surprise": "incroyable choc choquant surprise wow inédit enfin officiel exclusif مفاجاه صدمه رسميا حصري اخيرا",
}
Z_MIN = 2.0           # seuil de significativité (≈ 95 %)
MIN_DOCS = 5          # un mot doit apparaître dans au moins 5 publications
MAX_WORDS = 150       # mots appris retenus par émotion
MIN_SOURCES = 3       # ... et chez au moins 3 pages différentes (sinon c'est le style d'une page, pas une émotion)
_URL = re.compile(r"https?://\S+|www\.\S+")

_EMOJI_SPLIT = re.compile(r"️")


def _norm():
    from src.features import normalize_text
    return normalize_text


def _tokens(norm_text: str) -> set[str]:
    from src.features import STOPWORDS
    norm_text = _URL.sub(" ", norm_text)
    return {t for t in re.findall(r"\w+", norm_text)
            if len(t) >= 2 and not t.isdigit() and t not in STOPWORDS}


def emoji_emotions(text: str) -> Counter:
    """Nombre d'emojis graines de chaque émotion présents dans le texte."""
    s = _EMOJI_SPLIT.sub("", str(text))
    c = Counter()
    for emo, chars in SEED_EMOJIS.items():
        n = sum(s.count(ch) for ch in set(chars))
        if n:
            c[emo] = n
    return c


def _log_odds_z(counts_e: Counter, counts_rest: Counter, prior: Counter, a0: float) -> dict[str, float]:
    """z-score du log-odds ratio avec prior de Dirichlet informatif (Monroe et al., 2008)."""
    n_e, n_r = sum(counts_e.values()), sum(counts_rest.values())
    out = {}
    for w, aw in prior.items():
        ye, yr = counts_e.get(w, 0), counts_rest.get(w, 0)
        d = (np.log((ye + aw) / (n_e + a0 - ye - aw)) - np.log((yr + aw) / (n_r + a0 - yr - aw)))
        var = 1.0 / (ye + aw) + 1.0 / (yr + aw)
        out[w] = float(d / np.sqrt(var))
    return out


def build(texts: pd.Series, sources: pd.Series, verbose: bool = True) -> dict:
    norm = _norm()
    docs = []
    for t, src in zip(texts.fillna("").astype(str), sources):
        docs.append((emoji_emotions(t), _tokens(norm(t)), src))
    labeled = [(e, toks, src) for e, toks, src in docs if e]
    df_all = Counter(w for _, toks, _ in docs for w in toks)
    vocab = {w for w, n in df_all.items() if n >= MIN_DOCS}
    prior = Counter({w: df_all[w] for w in vocab})
    a0 = float(sum(prior.values())) * 0.01
    prior = Counter({w: n * 0.01 for w, n in prior.items()})        # prior faible proportionnel aux fréquences

    lexicon = {"emojis": {e: sorted(set(c)) for e, c in SEED_EMOJIS.items()}, "words": {}, "stats": {}}
    for emo in EMOTIONS:
        ce, cr = Counter(), Counter()
        srcs: dict[str, set] = {}
        n_docs = 0
        for e, toks, src in labeled:
            inside = emo in e
            target = ce if inside else cr
            n_docs += inside
            kept = [w for w in toks if w in vocab]
            target.update(kept)
            if inside:
                for w in kept:
                    srcs.setdefault(w, set()).add(src)
        z = _log_odds_z(ce, cr, prior, a0) if n_docs else {}
        learned = {w: round(v, 2) for w, v in sorted(z.items(), key=lambda kv: -kv[1])
                   if v >= Z_MIN and ce.get(w, 0) >= 3 and len(srcs.get(w, ())) >= MIN_SOURCES}
        learned = dict(list(learned.items())[:MAX_WORDS])
        seeds = {norm(w): 3.0 for w in SEED_WORDS[emo].split()}
        lexicon["words"][emo] = {**learned, **{w: max(learned.get(w, 0), v) for w, v in seeds.items()}}
        lexicon["stats"][emo] = {"posts_with_emoji": n_docs, "learned_words": len(learned)}
    lexicon["stats"]["_total"] = {"posts": len(docs), "posts_with_emotion_emoji": len(labeled)}
    if verbose:
        print(f"{len(docs)} publications, dont {len(labeled)} avec au moins un emoji d'émotion")
        for emo in EMOTIONS:
            st = lexicon["stats"][emo]
            top = [w for w in list(lexicon["words"][emo])[:12]]
            print(f"  {EMOTION_LABELS[emo]:<18} {st['posts_with_emoji']:>5} posts · {st['learned_words']:>3} mots appris · {', '.join(top)}")
    return lexicon


@lru_cache(maxsize=1)
def load_lexicon() -> dict:
    if LEXICON_PATH.exists():
        return json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    norm = _norm()   # pas encore construit : emojis + mots graines seulement
    return {"emojis": {e: sorted(set(c)) for e, c in SEED_EMOJIS.items()},
            "words": {e: {norm(w): 3.0 for w in SEED_WORDS[e].split()} for e in EMOTIONS}}


def emotion_scores(text: str) -> dict[str, float]:
    """Score de chaque émotion pour un texte : emojis (poids 3 chacun) + mots du lexique (z-score)."""
    lex = load_lexicon()
    norm = _norm()(text)
    toks = _tokens(norm)
    from src.features import _tokens as with_prefix_variants   # ajoute les formes sans préfixe arabe (والحادث -> حادث)
    toks |= with_prefix_variants(norm)
    emo_e = emoji_emotions(text)
    return {e: round(3.0 * emo_e.get(e, 0) + sum(lex["words"][e].get(w, 0.0) for w in toks), 2) for e in EMOTIONS}


def dominant_emotion(scores: dict[str, float], min_score: float = 3.0) -> str:
    e, v = max(scores.items(), key=lambda kv: kv[1])
    return e if v >= min_score else "neutre"


def rebuild(df: pd.DataFrame, verbose: bool = True) -> dict:
    """Reconstruit et sauvegarde le lexique à partir des publications ``df`` (appelé par src.train)."""
    lex = build(df["text"], df["source"], verbose=verbose)
    LEXICON_PATH.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
    load_lexicon.cache_clear()
    return lex


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from src.features import clean, load_raw
    df = clean(load_raw(True)[0])
    rebuild(df)
    # Émotion détectée pour chaque publication (pour vérifier à la main)
    scores = df["text"].map(emotion_scores)
    out = pd.DataFrame(scores.tolist())
    out.insert(0, "emotion", [dominant_emotion(s) for s in scores])
    out.insert(0, "text", df["text"].str.slice(0, 200))
    out.insert(0, "source", df["source"])
    path = DATA_PROCESSED / "post_emotions.csv"
    out.to_csv(path, index=False, encoding="utf-8")
    print(f"\nLexique -> {LEXICON_PATH}\nÉmotion de chaque publication -> {path}")
    print("Répartition :", out["emotion"].map(EMOTION_LABELS).value_counts().to_dict())


if __name__ == "__main__":
    main()
