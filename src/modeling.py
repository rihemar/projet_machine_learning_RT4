"""Modélisation indépendante de la page.

1. Le modèle prédit, à partir du texte et de la date de publication (+ niveau habituel de la page), l'engagement en
   pourcentage de l'habitude d'une page : rel_<mesure> = log((1 + valeur) / (1 + médiane de la page))
   pour les réactions, les commentaires et les partages.
2. Pour une page donnée, l'utilisateur indique ses interactions habituelles par post. On les répartit
   en réactions / commentaires / partages selon la répartition typique observée dans les données,
   puis on applique les pourcentages prédits : on obtient des nombres pour SA page.
3. Viral = interactions >= VIRAL_MULTIPLIER x interactions habituelles. La probabilité vient de la
   dispersion réelle des résultats autour des prédictions sur les périodes passées (résidus hors échantillon).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, f1_score, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RANDOM_STATE, VIRAL_MULTIPLIER  # noqa: E402
from src.features import (CATEGORICAL_FEATURES, METRICS, NUMERIC_FEATURES, TARGETS, TEXT_FEATURE,  # noqa: E402
                          content_tokens, normalize_text)

N_FOLDS = 4
FIRST_TRAIN = 0.60     # 1er pli : 60 % les plus anciens de chaque page -> test sur les 10 % suivants


# ---------------------------------------------------------------------------
# Prétraitements
# ---------------------------------------------------------------------------
def _char_tfidf(max_features: int = 3000) -> TfidfVectorizer:
    # n-grammes de caractères : robustes au mélange arabe / français / arabizi (ya3tik, 3aychin),
    # aux préfixes arabes collés (والعرض) et aux fautes d'orthographe.
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=max_features,
                           sublinear_tf=True, preprocessor=normalize_text)


def make_preprocessor() -> ColumnTransformer:
    """Modèle linéaire : numériques imputés + standardisés, one-hot, TF-IDF mots et caractères (creux)."""
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        # mots + paires de mots, sans les mots-outils (على, في, de, la...)
        ("txt", TfidfVectorizer(max_features=1500, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                preprocessor=normalize_text, tokenizer=content_tokens, token_pattern=None), TEXT_FEATURE),
        ("chr", _char_tfidf(), TEXT_FEATURE),
    ])


def make_tree_preprocessor(n_text_dims: int = 64) -> ColumnTransformer:
    """Arbres : le texte (4 500 colonnes TF-IDF) est compressé en 64 dimensions (SVD), sinon les arbres
    sur-apprennent des n-grammes rares avec seulement ~3 500 posts."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ("txt", make_pipeline(_char_tfidf(), TruncatedSVD(n_text_dims, random_state=RANDOM_STATE)), TEXT_FEATURE),
    ], sparse_threshold=0)


# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------
class RateModel(BaseEstimator, RegressorMixin):
    """Prédit les 3 cibles rel_réactions, rel_commentaires, rel_partages.

    kind = "ridge" (linéaire, 1 modèle multi-sorties), "gb" (Gradient Boosting, 1 modèle par cible)
    ou "ensemble" (moyenne des deux).
    """

    def __init__(self, kind: str = "ensemble", ridge_alpha: float = 10.0):
        self.kind = kind
        self.ridge_alpha = ridge_alpha

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=float)
        if self.kind in ("ridge", "ensemble"):
            self.ridge_ = Pipeline([("prep", make_preprocessor()), ("model", Ridge(alpha=self.ridge_alpha))]).fit(X, Y)
        if self.kind in ("gb", "ensemble"):
            self.tree_prep_ = make_tree_preprocessor().fit(X)
            Z = self.tree_prep_.transform(X)
            self.gbs_ = [HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                       min_samples_leaf=40, l2_regularization=1.0,
                                                       random_state=RANDOM_STATE).fit(Z, Y[:, j])
                         for j in range(Y.shape[1])]
        return self

    def predict(self, X) -> np.ndarray:
        preds = []
        if hasattr(self, "ridge_"):
            preds.append(self.ridge_.predict(X))
        if hasattr(self, "gbs_"):
            Z = self.tree_prep_.transform(X)
            preds.append(np.column_stack([g.predict(Z) for g in self.gbs_]))
        return np.mean(preds, axis=0)


class TypicalPost(BaseEstimator, RegressorMixin):
    """Référence : prédit toujours « comme d'habitude » (médiane des écarts de l'apprentissage),
    quel que soit le contenu. L'écart avec le vrai modèle mesure ce qu'apporte le contenu."""

    def fit(self, X, Y):
        self.med_ = np.median(np.asarray(Y, dtype=float), axis=0)
        return self

    def predict(self, X) -> np.ndarray:
        return np.tile(self.med_, (len(X), 1))


def make_models() -> dict[str, object]:
    return {"Ridge (linéaire)": RateModel("ridge"), "Gradient Boosting": RateModel("gb"),
            "Ensemble (Ridge + GB)": RateModel("ensemble")}


def baseline_models() -> dict[str, object]:
    return {"Post typique (sans contenu)": TypicalPost()}


# ---------------------------------------------------------------------------
# Découpage temporel
# ---------------------------------------------------------------------------
def time_folds(sources: pd.Series, dates: pd.Series, n_folds: int = N_FOLDS, first_train: float = FIRST_TRAIN):
    """Validation temporelle glissante PAR PAGE (fenêtre d'apprentissage croissante).

    Pli k : apprentissage = posts de chaque page jusqu'au rang a_k, test = la tranche suivante.
    Avec 4 plis : test sur 60-70 %, 70-80 %, 80-90 %, 90-100 % de l'historique de chaque page.
    La page ne sert qu'à découper (chaque page est testée sur son futur) ; le modèle ne la voit pas.
    """
    rank = pd.Series(pd.to_datetime(dates).to_numpy()).groupby(np.asarray(sources)).rank(method="first", pct=True).to_numpy()
    step = (1 - first_train) / n_folds
    for k in range(n_folds):
        a, b = first_train + k * step, first_train + (k + 1) * step
        yield np.flatnonzero(rank <= a + 1e-9), np.flatnonzero((rank > a + 1e-9) & (rank <= b + 1e-9))


# ---------------------------------------------------------------------------
# Sorties et évaluation
# ---------------------------------------------------------------------------
def viral_probability(pred_log_total, typical, residuals) -> np.ndarray:
    """P(interactions réelles >= VIRAL_MULTIPLIER x habituelles), d'après les résidus passés
    (log réel - log prédit)."""
    need = np.log1p(VIRAL_MULTIPLIER * np.asarray(typical, dtype=float)) - np.asarray(pred_log_total, dtype=float)
    res = np.sort(np.asarray(residuals, dtype=float))
    return 1.0 - np.searchsorted(res, need, side="left") / len(res)


def outputs(model, X: pd.DataFrame, base: np.ndarray, typical, residuals) -> dict:
    """``base`` : niveaux habituels (n, 3) de réactions, commentaires, partages de la page ;
    ``typical`` : interactions habituelles (n,). Renvoie les nombres prédits pour cette page."""
    rel = model.predict(X)
    counts = np.expm1(np.clip(rel + np.log1p(np.asarray(base, dtype=float)), 0, None))
    total = counts.sum(axis=1)
    lt = np.log1p(total)
    return {"rel": rel, "pct": np.exp(rel) * 100, "counts": counts, "total": total, "log_total": lt,
            "p_viral": viral_probability(lt, typical, residuals)}


def decision_threshold(p_viral, rate: float) -> float:
    """Seuil du verdict « viral » : on signale autant de posts que la proportion réelle de posts viraux."""
    return float(np.quantile(np.asarray(p_viral, dtype=float), 1 - rate))


def evaluate(out: dict, y: pd.DataFrame, threshold: float | None) -> dict:
    v = y["viral"].to_numpy()
    real, typ = y["raw_interactions"].to_numpy(), y["med_interactions"].to_numpy()
    met = {f"R2 {n}": r2_score(y[t], out["rel"][:, j])
           for j, (t, n) in enumerate(zip(TARGETS, ["réactions (%)", "commentaires (%)", "partages (%)"]))}
    met["R2 interactions (%)"] = r2_score(y["rel_interactions"], out["log_total"] - np.log1p(typ))
    met["Erreur médiane relative"] = float(np.median(np.abs(out["total"] - real) / np.maximum(real, 1)))
    met["Biais médian (prédit / réel)"] = float(np.median(out["total"] / np.maximum(typ, 1))
                                                / np.median(real / np.maximum(typ, 1)))
    # AUC sur l'écart prédit au seuil viral (même ordre que P(viral), défini même sans résidus passés)
    met["ROC AUC (viral)"] = roc_auc_score(v, out["log_total"] - np.log1p(VIRAL_MULTIPLIER * typ))
    met["Brier (viral)"] = brier_score_loss(v, out["p_viral"]) if threshold is not None else np.nan
    met["F1 (viral)"] = f1_score(v, out["p_viral"] >= threshold, zero_division=0) if threshold is not None else np.nan
    return met


def linear_part(model):
    if isinstance(model, RateModel) and hasattr(model, "ridge_"):
        return model.ridge_
    return None


def feature_importance(model, top: int = 25) -> pd.DataFrame:
    """Effet moyen de chaque variable sur l'engagement relatif (partie linéaire, signé)."""
    lin = linear_part(model)
    if lin is None:
        return pd.DataFrame()
    prep, est = lin.named_steps["prep"], lin.named_steps["model"]
    names = [n.replace("num__", "").replace("cat__", "").replace("txt__", "mot: ").replace("chr__", "n-gramme: ")
             for n in prep.get_feature_names_out()]
    fi = pd.DataFrame({"feature": names, "importance": est.coef_.mean(axis=0)})
    return fi.reindex(fi["importance"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)


__all__ = ["RateModel", "TypicalPost", "make_models", "baseline_models", "time_folds", "outputs", "METRICS",
           "viral_probability", "decision_threshold", "evaluate", "feature_importance", "linear_part", "clone"]
