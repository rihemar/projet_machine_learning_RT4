"""Prédiction d'un brouillon de publication à partir du modèle entraîné (models/engagement.joblib).

Utilisé par l'interface temps réel (app/live_server.py) et l'application Streamlit.
N'importe quelle page peut l'utiliser : il suffit d'indiquer les interactions d'un post typique.
"""
from __future__ import annotations

import json
import sys
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR  # noqa: E402
from src.calendar_tn import period_label  # noqa: E402
from src.emotion_lexicon import EMOTION_LABELS, EMOTIONS  # noqa: E402
from src.features import KEYWORDS, METRICS, STOPWORDS, build_features  # noqa: E402
from src.modeling import linear_part, outputs  # noqa: E402

MODEL_FILE = "engagement.joblib"
KW_LABELS = {"kw_concours": "Concours / cadeau", "kw_promo": "Promo / offre", "kw_urgent": "Urgent",
             "kw_ramadan": "Ramadan", "kw_sport": "Sport", "kw_aid": "Aïd"}


def _meaningful(term: str) -> bool:
    """Un mot (ou une paire de mots) est affiché s'il contient au moins un mot porteur de sens."""
    return any(t not in STOPWORDS and not t.isdigit() for t in term.split())


class Predictor:
    """Charge le modèle et le recharge automatiquement après un nouvel entraînement."""

    def __init__(self):
        self._lock = threading.Lock()
        self._mtime = None
        self.reload_if_needed()

    def reload_if_needed(self) -> None:
        meta_path = MODELS_DIR / "metadata.json"
        if not meta_path.exists():
            raise SystemExit("Aucun modèle entraîné. Lancez d'abord : python -m src.train")
        mtime = meta_path.stat().st_mtime
        if mtime == self._mtime:
            return
        with self._lock:
            if mtime == self._mtime:
                return
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if "residuals" not in meta:
                    raise SystemExit("Modèle d'une ancienne version. Relancez : python -m src.train")
                model = joblib.load(MODELS_DIR / MODEL_FILE)
            except SystemExit:
                raise
            except Exception as e:   # entraînement en cours d'écriture : on garde l'ancien modèle
                if self._mtime is None:
                    raise
                print(f"[predictor] rechargement reporté : {e}")
                return
            self.model, self.meta, self._mtime = model, meta, mtime
            self.residuals = np.array(meta["residuals"])
            self._linear = linear_part(model)
            print(f"[predictor] modèle chargé : {meta['best_model']}")

    # ------------------------------------------------------------------ prédiction
    def make_rows(self, text, when, typical=None) -> pd.DataFrame:
        """Le modèle ne voit que le texte et la date (et le niveau habituel si USE_AUDIENCE_FEATURE)."""
        when = pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(when)))
        df = pd.DataFrame({"published_at": when, "text": text}, index=range(len(when)))
        return build_features(df, typical=typical)

    def predict_frame(self, X: pd.DataFrame, typical) -> pd.DataFrame:
        """Prédictions pour plusieurs lignes, ramenées à une page de ``typical`` interactions par post."""
        typical = np.broadcast_to(np.asarray(typical, dtype=float), (len(X),))
        split = np.array([self.meta["metric_split"][m] for m in METRICS])
        base = typical[:, None] * split[None, :]            # réactions / commentaires / partages habituels
        o = outputs(self.model, X, base, typical, self.residuals)
        out = pd.DataFrame(o["counts"], columns=METRICS)
        out[[f"pct_{m}" for m in METRICS]] = o["pct"]
        out["interactions"] = o["total"]
        out["ratio"] = o["total"] / np.maximum(typical, 1)
        out["p_viral"] = o["p_viral"]
        return out

    def low_data_hours(self) -> list[int]:
        """Heures avec moins de 30 posts dans les données : prédiction peu fiable."""
        return [h for h, n in enumerate(self.meta.get("hour_counts", [99] * 24)) if n < 30]

    def predict(self, text: str, typical: float, when: datetime | None = None, **_) -> dict:
        """Prédit pour les 24 heures du jour ``when`` et renvoie le résultat à la meilleure heure
        (hors heures peu représentées dans les données)."""
        self.reload_if_needed()
        day = pd.Timestamp(when or datetime.now()).normalize()
        slots = pd.date_range(day, periods=24, freq="h")
        typical = max(float(typical), 1.0)
        # Petites entrées : le multi-thread (OpenMP du Gradient Boosting) coûte plus qu'il ne rapporte.
        with threadpool_limits(1):
            X_all = self.make_rows(text, slots, typical)
            preds = self.predict_frame(X_all, typical)
            low = set(self.low_data_hours())
            ok = [h for h in range(24) if h not in low] or list(range(24))
            best = max(ok, key=lambda h: preds["interactions"].iat[h])
            X = X_all.iloc[[best]].reset_index(drop=True)
            r = preds.iloc[best]
            words = self.explain(X)
        when = slots[best]
        row = X.iloc[0]
        emotions = {e: float(row[f"emo_{e}"]) for e in EMOTIONS}
        return {
            "reactions": float(r.reactions), "comments": float(r.comments), "shares": float(r.shares),
            "pct": {m: float(r[f"pct_{m}"]) for m in METRICS},
            "interactions": float(r.interactions), "typical": typical, "ratio": float(r.ratio),
            "score": float(r.p_viral), "viral": bool(r.p_viral >= self.meta["viral_threshold"]),
            "decision_threshold": self.meta["viral_threshold"], "viral_rate": self.meta["viral_rate"],
            "viral_multiplier": self.meta["viral_multiplier"],
            "viral_needed": self.meta["viral_multiplier"] * typical,
            "emotion": {"dominant": row["emotion"], "label": EMOTION_LABELS[row["emotion"]],
                        "scores": {EMOTION_LABELS[e]: v for e, v in emotions.items() if v > 0}},
            "signals": {
                "mots": int(row["n_words"]), "emojis": int(row["n_emojis"]), "hashtags": int(row["n_hashtags"]),
                "question": bool(row["has_question"]), "lien": bool(row["has_url"]),
                "darija": bool(row["has_darija"]), "arabe": float(row["arabic_ratio"]),
                "creneau": row["time_slot"].replace("_", " "), "periode": period_label(pd.Timestamp(when)),
                "mots_cles": [KW_LABELS[k] for k in KEYWORDS if row[k]],
            },
            "words": words,
            "best_hour": int(best),
            # les 24 heures du jour : l'interface change d'heure sans nouvel appel au serveur
            "hours": {
                **{m: preds[m].round(1).tolist() for m in METRICS},
                "pct": {m: preds[f"pct_{m}"].round(1).tolist() for m in METRICS},
                "interactions": preds["interactions"].round(1).tolist(),
                "ratio": preds["ratio"].round(4).tolist(),
                "p_viral": preds["p_viral"].round(3).tolist(),
                "viral": (preds["p_viral"] >= self.meta["viral_threshold"]).tolist(),
                "creneau": X_all["time_slot"].str.replace("_", " ").tolist(),
                "low_data": sorted(low),
            },
        }

    def time_map(self, text: str, typical: float, start, days: int = 7) -> dict:
        """Interactions estimées et probabilité de viralité pour chaque heure de ``days`` jours
        à partir de ``start`` (même texte) : alimente la carte horaire de l'interface."""
        self.reload_if_needed()
        start = pd.Timestamp(start).normalize()
        slots = pd.date_range(start, periods=24 * days, freq="h")
        typical = max(float(typical), 1.0)
        with threadpool_limits(1):
            r = self.predict_frame(self.make_rows(text, slots, typical), typical)
        jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
        return {
            "days": [f"{jours[d.weekday()]} {d:%d/%m}" for d in slots[::24]],
            "dates": [f"{d:%Y-%m-%d}" for d in slots[::24]],
            "periods": [period_label(d) for d in slots[::24]],
            "interactions": r["interactions"].to_numpy().reshape(days, 24).round(1).tolist(),
            "p_viral": r["p_viral"].to_numpy().reshape(days, 24).round(3).tolist(),
            "viral_needed": self.meta["viral_multiplier"] * typical,
            "low_data_hours": self.low_data_hours(),
        }

    def explain(self, X: pd.DataFrame, top: int = 6) -> dict:
        """Mots porteurs de sens du texte qui augmentent les interactions prédites (partie linéaire).

        Seules les contributions positives sont affichées, sans les mots-outils (de, la, في, و...).
        Le modèle utilise toujours tous les mots : ce filtre ne concerne que l'affichage.
        """
        if self._linear is None:
            return {"plus": []}
        prep, est = self._linear.named_steps["prep"], self._linear.named_steps["model"]
        z = prep.transform(X)
        z = z.toarray()[0] if hasattr(z, "toarray") else np.asarray(z)[0]
        names = self._names(prep)
        contrib = z * est.coef_.mean(axis=0)      # effet moyen sur l'engagement relatif (réactions, commentaires, partages)
        words = [(n[5:], float(c)) for n, c, v in zip(names, contrib, z)
                 if n.startswith("txt__") and v != 0 and c > 0 and _meaningful(n[5:])]
        words.sort(key=lambda w: w[1], reverse=True)
        return {"plus": words[:top]}

    @staticmethod
    @lru_cache(maxsize=4)
    def _names(prep) -> np.ndarray:
        return prep.get_feature_names_out()

    def info(self) -> dict:
        self.reload_if_needed()
        cv = self.meta["cv"][self.meta["best_model"]]
        return {
            "data_origin": self.meta["data_origin"], "n_posts": self.meta["n_posts"],
            "n_pages": self.meta["n_pages"], "best_model": self.meta["best_model"],
            "viral_multiplier": self.meta["viral_multiplier"], "typical_range": self.meta["typical_range"],
            "cv": {k: v for k, v in cv.items() if k != "temps (s)"},
        }
