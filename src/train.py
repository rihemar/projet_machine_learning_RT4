"""Validation temporelle, choix du meilleur modèle et entraînement final.

    python -m src.train            # utilise les données scrapées si présentes, sinon la démo
    python -m src.train --demo     # force le jeu synthétique
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, MODELS_DIR, VIRAL_MULTIPLIER  # noqa: E402
from src.features import METRICS, TARGETS, build_features, clean, load_raw, make_targets, page_medians  # noqa: E402
from src.modeling import (baseline_models, decision_threshold, evaluate, make_models, outputs,  # noqa: E402
                          time_folds, viral_probability)

PRIMARY_METRIC = "ROC AUC (viral)"
MODEL_FILE = "engagement.joblib"
BASE_COLS = [f"med_{m}" for m in METRICS]
# Données traitées exportées : uniquement ce qui décrit le post + engagement normalisé (rien sur la page)
EXPORT_TARGETS = [*TARGETS, "rel_interactions", *[f"pct_{m}" for m in METRICS], "pct_interactions", "viral",
                  "interactions_per_1k_followers"]


def prepare(prefer_real: bool = True):
    """Renvoie (pages, X, y, origine). ``pages`` (source + date) sert uniquement au découpage temporel."""
    raw, origin = load_raw(prefer_real)
    df = clean(raw, verbose=True)
    from src.emotion_lexicon import rebuild
    rebuild(df, verbose=False)            # lexique d'émotions réappris sur les publications actuelles
    med = page_medians(df, df)            # habitude de chaque page juste avant chaque post
    X = build_features(df, typical=med["med_total"].to_numpy())   # texte et date (+ niveau habituel si activé)
    y = make_targets(df, med)             # engagement en % de l'habitude de la page
    keep = y["valid"].to_numpy()          # premiers posts d'une page : habitude inconnue
    pages = df.loc[keep, ["source", "published_at"]].reset_index(drop=True)
    return pages, X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), origin


def cross_validate(pages, X, y, models: dict, verbose: bool = True):
    """Évalue chaque modèle sur 4 périodes de test successives de chaque page.

    La probabilité « viral » du pli k utilise les résidus des plis précédents (jamais ceux du pli
    évalué) : Brier et F1 (viral) sont mesurés sur les plis 2 à 4. Le ROC AUC, qui ne dépend que de
    l'ordre des posts, est mesuré sur les 4 plis.
    """
    folds = list(time_folds(pages["source"], pages["published_at"]))
    per_fold = {n: [] for n in models}
    oof = {n: [] for n in models}
    for k, (tr, te) in enumerate(folds):
        for name, model in models.items():
            t0 = time.time()
            m = clone(model).fit(X.iloc[tr], y[TARGETS].iloc[tr])
            prev = oof[name]
            res = np.concatenate([o["residuals"] for o in prev]) if prev else np.array([0.0])
            out = outputs(m, X.iloc[te], y[BASE_COLS].iloc[te].to_numpy(), y["med_interactions"].iloc[te], res)
            thr = None
            if prev:
                p_prev = np.concatenate([o["out"]["p_viral"] for o in prev[1:]] or [np.array([])])
                rate = float(np.mean(np.concatenate([o["y"]["viral"] for o in prev])))
                thr = decision_threshold(p_prev if len(p_prev) else out["p_viral"], rate)
            met = evaluate(out, y.iloc[te], thr)
            met["temps (s)"] = time.time() - t0
            per_fold[name].append(met)
            oof[name].append({"idx": te, "out": out, "y": y.iloc[te],
                              "residuals": np.log1p(y["raw_interactions"].iloc[te].to_numpy()) - out["log_total"]})
        if verbose:
            print(f"  pli {k + 1}/{len(folds)} : apprentissage {len(tr)}, test {len(te)}", flush=True)
    summary = {n: {m: [float(np.nanmean([f[m] for f in fs])), float(np.nanstd([f[m] for f in fs]))] for m in fs[0]}
               for n, fs in per_fold.items()}
    return summary, per_fold, oof


def summary_table(summary: dict) -> pd.DataFrame:
    return pd.DataFrame({n: {m: f"{v[0]:.3f} ± {v[1]:.3f}" for m, v in met.items()} for n, met in summary.items()}).T


def run(prefer_real: bool = True, verbose: bool = True) -> dict:
    pages, X, y, origin = prepare(prefer_real)
    if verbose:
        print(f"Données : {origin} - {len(X)} posts (avec historique de page) | "
              f"viral = au moins {VIRAL_MULTIPLIER:g}x les interactions habituelles : {y['viral'].mean():.1%} des posts")
        print("Le modèle ne voit que le texte, la date et le type de média ; les cibles sont en % de l'habitude de la page.")
    candidates = make_models()
    summary, per_fold, oof = cross_validate(pages, X, y, {**baseline_models(), **candidates}, verbose)
    if verbose:
        print("\n" + summary_table(summary).drop(columns="temps (s)").T.to_string())

    # Meilleur ROC AUC (viral) ; en cas de quasi-égalité (< 0,01), le meilleur R2 sur les interactions.
    top = max(summary[n][PRIMARY_METRIC][0] for n in candidates)
    close = [n for n in candidates if summary[n][PRIMARY_METRIC][0] >= top - 0.01]
    best = max(close, key=lambda n: summary[n]["R2 interactions (%)"][0])

    residuals = np.concatenate([o["residuals"] for o in oof[best]])
    p_all = np.concatenate([viral_probability(o["out"]["log_total"], o["y"]["med_interactions"], residuals)
                            for o in oof[best]])
    rate = float(y["viral"].mean())
    threshold = decision_threshold(p_all, rate)
    # Répartition typique des interactions habituelles entre réactions / commentaires / partages
    shares = np.array([np.median(y[f"med_{m}"] / np.maximum(y["med_interactions"], 1)) for m in METRICS])
    split = (shares / shares.sum()).tolist()

    model = clone(candidates[best]).fit(X, y[TARGETS])
    joblib.dump(model, MODELS_DIR / MODEL_FILE)
    for old in ("binary", "multiclass", "regression"):   # modèles d'anciennes versions
        (MODELS_DIR / f"{old}.joblib").unlink(missing_ok=True)
    pd.concat([X, y[EXPORT_TARGETS]], axis=1).to_csv(DATA_PROCESSED / "dataset.csv", index=False, encoding="utf-8")

    meta = {
        "data_origin": origin, "n_posts": len(X), "n_pages": int(pages["source"].nunique()), "best_model": best,
        "viral_multiplier": VIRAL_MULTIPLIER, "viral_rate": rate, "viral_threshold": threshold,
        "metric_split": dict(zip(METRICS, split)),
        "hour_counts": X["hour"].value_counts().reindex(range(24), fill_value=0).astype(int).tolist(),
        "typical_range": [float(np.quantile(y["med_interactions"], q)) for q in (0.05, 0.5, 0.95)],
        "residuals": np.quantile(residuals, np.linspace(0, 1, 401)).tolist(),
        "cv": summary, "cv_per_fold": {n: [{k: float(v) for k, v in f.items()} for f in fs] for n, fs in per_fold.items()},
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"\nMeilleur modèle : {best} | verdict viral si P(viral) >= {threshold:.2f}")
        print("Répartition habituelle : " + ", ".join(f"{m} {s:.0%}" for m, s in zip(METRICS, split)))
        print(f"Modèle final entraîné sur les {len(X)} posts -> {MODELS_DIR / MODEL_FILE}")
    return meta


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="Forcer le jeu synthétique")
    run(prefer_real=not ap.parse_args().demo)
