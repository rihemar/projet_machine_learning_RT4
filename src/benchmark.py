"""Étude des données et comparaison de modèles pour la présentation (reports/presentation.html).

    python -m src.benchmark          -> reports/benchmark.json  (tous les chiffres de la présentation)
    python -m src.presentation       -> reports/presentation.html

Tout est mesuré avec la même validation que src/train.py : 4 périodes de test successives par page
(60-70 %, 70-80 %, 80-90 %, 90-100 % de l'historique), apprentissage sur ce qui précède.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import MIN_POST_AGE_DAYS, RANDOM_STATE, SOURCES, VIRAL_MULTIPLIER  # noqa: E402
from src.features import (METRICS, TARGETS, build_features, clean, load_raw, make_targets, normalize_text,  # noqa: E402
                          page_medians)
from src.modeling import (decision_threshold, evaluate, make_preprocessor, make_tree_preprocessor, outputs,  # noqa: E402
                          time_folds, viral_probability)

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "benchmark.json"
BASE_COLS = [f"med_{m}" for m in METRICS]
RS = RANDOM_STATE


# --------------------------------------------------------------------------- données
def load_all():
    """Comme src.train.prepare, mais garde aussi le tableau nettoyé (page, type de média...) et la trace du nettoyage."""
    raw, origin = load_raw(True)
    trace = [("Posts collectés (15 sources)", len(raw))]
    d = raw.drop_duplicates("post_id")
    trace.append(("Doublons d'identifiant", len(d)))
    age = (pd.to_datetime(d["scraped_at"], errors="coerce") - pd.to_datetime(d["published_at"], errors="coerce")
           ).dt.total_seconds() / 86400
    trace.append((f"Scrapés moins de {MIN_POST_AGE_DAYS:g} jours après publication (compteurs non stabilisés)",
                  int((age.isna() | (age >= MIN_POST_AGE_DAYS)).sum())))
    df = clean(raw)
    trace.append(("Même texte re-publié par la même page (publicités re-diffusées)", len(df)))
    from src.emotion_lexicon import rebuild
    rebuild(df, verbose=False)
    med = page_medians(df, df)
    X = build_features(df, typical=med["med_total"].to_numpy())
    y = make_targets(df, med)
    keep = y["valid"].to_numpy()
    trace.append(("Premiers posts d'une page (pas encore d'historique)", int(keep.sum())))
    return raw, df, df[keep].reset_index(drop=True), X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), trace


# --------------------------------------------------------------------------- étude des données
def _q(s, qs=(0.25, 0.5, 0.75)):
    return [float(np.quantile(s, q)) for q in qs]


def _hist(v, bins):
    c, e = np.histogram(v, bins=bins)
    return {"counts": c.tolist(), "edges": [float(x) for x in e]}


def data_study(raw, df_all, df, X, y) -> dict:
    from src.feature_analysis import GROUP_OF, binary_effects, lab, univariate, wilson
    tot_raw = (raw["reactions"] + raw["comments"] + raw["shares"]).astype(float)
    tot = y["raw_interactions"].to_numpy()
    rel = y["rel_interactions"].to_numpy()
    out = {"n_raw": len(raw), "n_clean": len(df_all), "n_model": len(df), "n_sources": int(raw["source"].nunique())}

    # sources
    r = raw.assign(tot=tot_raw, t=pd.to_datetime(raw["published_at"]))
    g = r.groupby("source").agg(n=("tot", "size"), type=("source_type", "first"), cat=("category", "first"),
                                first=("t", "min"), last=("t", "max"), median=("tot", "median"), mean=("tot", "mean"),
                                max=("tot", "max"))
    kept = df.groupby("source").size()
    out["sources"] = [{"source": s, "n": int(v["n"]), "kept": int(kept.get(s, 0)), "type": v["type"], "cat": v["cat"],
                       "followers": int(SOURCES.get(s, {}).get("followers", 0)),
                       "first": f"{v['first']:%Y-%m}", "last": f"{v['last']:%Y-%m}",
                       "median": float(v["median"]), "mean": float(v["mean"]), "max": float(v["max"])}
                      for s, v in g.sort_values("median", ascending=False).iterrows()]
    out["types"] = {t: int(n) for t, n in raw.groupby("source_type").size().items()}
    out["media"] = {t: int(n) for t, n in raw["media_type"].fillna("text").value_counts().items()}
    out["period"] = [f"{r['t'].min():%Y-%m-%d}", f"{r['t'].max():%Y-%m-%d}"]
    out["empty_text"] = float((raw["text"].fillna("").str.strip() == "").mean())

    # distributions
    lt = np.log10(1 + tot)
    out["dist"] = {
        "raw": {"mean": float(tot.mean()), "median": float(np.median(tot)), "q": _q(tot), "max": float(tot.max()),
                "std": float(tot.std()), "skew": float(skew(tot)), "zero": float((tot == 0).mean()),
                "top1_share": float(np.sort(tot)[-max(1, len(tot) // 100):].sum() / tot.sum()),
                "hist": _hist(np.clip(tot, 0, np.quantile(tot, 0.97)), 40)},
        "log": {"skew": float(skew(np.log1p(tot))), "hist": _hist(lt, 40)},
        "rel": {"skew": float(skew(rel)), "std": float(rel.std()), "median": float(np.median(rel)),
                "q": _q(np.exp(rel) * 100, (0.1, 0.25, 0.5, 0.75, 0.9)),
                "hist": _hist(np.clip(rel / np.log(10), -1.5, 1.5), 40)},
        "metrics": {m: {"mean": float(df[m].mean()), "median": float(df[m].median()), "q": _q(df[m]),
                        "max": float(df[m].max()), "zero": float((df[m] == 0).mean()),
                        "share": float(df[m].sum() / tot.sum())} for m in METRICS},
    }
    out["viral_rate"] = float(y["viral"].mean())

    # la page explique l'essentiel de l'engagement brut
    l = np.log1p(tot)
    page_mean = pd.Series(l).groupby(df["source"].to_numpy()).transform("mean").to_numpy()
    out["page_effect"] = {
        "r2_page": float(r2_score(l, page_mean)),
        "r2_typical": float(r2_score(l, np.log1p(y["med_interactions"].to_numpy()))),
        "r2_page_rel": float(max(0.0, r2_score(rel, pd.Series(rel).groupby(df["source"].to_numpy()).transform("mean")))),
        "ratio_pages": float(g["median"].max() / max(g["median"].min(), 1)),
    }
    # boîtes par page : brut et relatif
    out["by_page"] = [{"source": s, "type": df.loc[df["source"] == s, "source_type"].iloc[0],
                       "raw": _q(tot[(df["source"] == s).to_numpy()], (0.1, 0.25, 0.5, 0.75, 0.9)),
                       "rel": _q(np.exp(rel[(df["source"] == s).to_numpy()]) * 100, (0.1, 0.25, 0.5, 0.75, 0.9)),
                       "viral": float(y["viral"][(df["source"] == s).to_numpy()].mean()),
                       "n": int((df["source"] == s).sum())}
                      for s in df.groupby("source").size().index]

    def seg(mask_series, order=None, min_n=1):
        rows = []
        cats = order or list(pd.unique(mask_series))
        for c in cats:
            m = (mask_series == c).to_numpy()
            if m.sum() < min_n:
                continue
            p, lo, hi = wilson(y["viral"].to_numpy()[m].sum(), m.sum())
            rows.append({"label": str(c), "n": int(m.sum()), "median_pct": float(np.exp(np.median(rel[m])) * 100),
                         "mean_pct": float(np.exp(rel[m]).mean() * 100),
                         "median_raw": float(np.median(tot[m])), "viral": float(p), "lo": float(lo), "hi": float(hi)})
        return rows

    out["by_type"] = seg(df["source_type"], ["page_media", "page_brand", "group"])
    out["by_media"] = seg(df["media_type"].fillna("text"), ["photo", "video", "text"])
    out["by_hour"] = seg(X["hour"].astype(int), list(range(24)))
    out["by_day"] = seg(X["day_of_week"].astype(int), list(range(7)))
    out["by_slot"] = seg(X["time_slot"].astype(str))
    nw = pd.cut(X["n_words"], [0, 1, 10, 20, 40, 70, 120, 1e9], right=False,
                labels=["0", "1-9", "10-19", "20-39", "40-69", "70-119", "120+"]).astype(str)
    out["by_words"] = seg(nw, ["0", "1-9", "10-19", "20-39", "40-69", "70-119", "120+"])
    ne = pd.cut(X["n_emojis"], [0, 1, 2, 4, 8, 1e9], right=False, labels=["0", "1", "2-3", "4-7", "8+"]).astype(str)
    out["by_emojis"] = seg(ne, ["0", "1", "2-3", "4-7", "8+"])
    lang = pd.cut(X["arabic_ratio"], [0, .05, .35, .65, 1.01], right=False,
                  labels=["latin", "surtout latin", "mixte", "surtout arabe"]).astype(str)
    out["by_lang"] = seg(lang, ["latin", "surtout latin", "mixte", "surtout arabe"])
    typ = pd.cut(np.expm1(X["log_typical"]), [0, 50, 200, 1000, 1e12], right=False,
                 labels=["< 50", "50-199", "200-999", "1 000 +"]).astype(str)
    out["by_typical"] = seg(typ, ["< 50", "50-199", "200-999", "1 000 +"])
    from src.emotion_lexicon import EMOTION_LABELS
    out["by_emotion"] = sorted(seg(X["emotion"].map(lambda e: EMOTION_LABELS.get(e, e))), key=lambda r: -r["n"])

    # variables oui/non
    b = binary_effects(X, y)
    med_all = float(np.median(rel))
    rows = []
    for r_ in b.itertuples():
        m = X[r_.variable].astype(bool).to_numpy()
        rows.append({"var": r_.variable, "label": lab(r_.variable), "group": r_.groupe, "n": int(r_.n),
                     "viral": float(r_.taux_viral) if r_.n else None, "lo": float(r_.ic_bas) if r_.n else None,
                     "hi": float(r_.ic_haut) if r_.n else None,
                     "median_pct": float(np.exp(np.median(rel[m])) * 100) if m.sum() else None})
    out["binary"] = rows
    out["median_rel_all"] = med_all

    # corrélations
    u = univariate(X, y)
    out["univariate"] = [{"var": r_.variable, "label": lab(r_.variable), "group": r_.groupe,
                          "mi": float(r_.info_mutuelle_viral), "rho": None if pd.isna(r_.spearman_engagement) else float(r_.spearman_engagement),
                          "p": None if pd.isna(r_.p_value) else float(r_.p_value), "support": int(r_.support)}
                         for r_ in u.itertuples()]
    cols = ["log_typical", "hour", "n_words", "n_emojis", "n_hashtags", "arabic_ratio", "kw_concours", "kw_promo"]
    C = pd.concat([X[cols].astype(float), y[["rel_reactions", "rel_comments", "rel_shares", "rel_interactions"]]], axis=1)
    out["corr"] = {"labels": [lab(c) for c in cols] + ["réactions (rel.)", "commentaires (rel.)", "partages (rel.)", "interactions (rel.)"],
                   "matrix": C.corr(method="spearman").round(3).values.tolist()}
    # redondance : paires de variables très corrélées
    num = [c for c in X.columns if c in GROUP_OF and c not in ("text", "time_slot", "emotion") and X[c].astype(float).nunique() > 1]
    R = X[num].astype(float).corr(method="spearman")
    pairs = [(lab(a), lab(b_), float(R.loc[a, b_])) for i, a in enumerate(num) for b_ in num[i + 1:] if abs(R.loc[a, b_]) >= 0.7]
    out["redundant"] = sorted(pairs, key=lambda p: -abs(p[2]))[:8]
    out["n_features"] = {"numeric": len(num), "calendar": sum(GROUP_OF[c] == "Calendrier" for c in num)}
    return out


# --------------------------------------------------------------------------- modèles
def _lgbm(**kw):
    from lightgbm import LGBMRegressor
    p = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=RS, verbose=-1, n_jobs=4)
    p.update(kw)
    return LGBMRegressor(**p)


def _xgb(**kw):
    from xgboost import XGBRegressor
    p = dict(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=20, subsample=0.8,
             colsample_bytree=0.7, reg_lambda=1.0, random_state=RS, n_jobs=4, verbosity=0)
    p.update(kw)
    return XGBRegressor(**p)


def _hgb(**kw):
    p = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
             random_state=RS)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


# nom -> (famille, matrice utilisée, fabrique). Matrices : "lin" = creuse (numériques standardisés + one-hot + TF-IDF),
# "tree" = dense (numériques + one-hot + 64 dimensions SVD du texte), "tree_std" = la même, standardisée.
MODELS = {
    "Ridge": ("Linéaires", "lin", lambda: Ridge(alpha=10.0)),
    "Lasso": ("Linéaires", "lin", lambda: Lasso(alpha=0.002, max_iter=5000)),
    "ElasticNet": ("Linéaires", "lin", lambda: ElasticNet(alpha=0.004, l1_ratio=0.5, max_iter=5000)),
    "Huber": ("Linéaires", "tree_std", lambda: HuberRegressor(alpha=10.0, max_iter=300)),
    "SVR (noyau RBF)": ("Noyau, voisins, réseau", "lin", lambda: SVR(C=1.0, epsilon=0.1, gamma="scale")),
    "KNN (20 voisins)": ("Noyau, voisins, réseau", "tree_std", lambda: KNeighborsRegressor(20, weights="distance")),
    "MLP (64 neurones)": ("Noyau, voisins, réseau", "tree_std",
                          lambda: MLPRegressor(hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True, max_iter=400, random_state=RS)),
    "Arbre de décision": ("Arbres et boosting", "tree", lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=40, random_state=RS)),
    "Random Forest": ("Arbres et boosting", "tree",
                      lambda: RandomForestRegressor(300, min_samples_leaf=10, max_features=0.33, n_jobs=4, random_state=RS)),
    "ExtraTrees": ("Arbres et boosting", "tree",
                   lambda: ExtraTreesRegressor(300, min_samples_leaf=10, max_features=0.33, n_jobs=4, random_state=RS)),
    "HistGradientBoosting": ("Arbres et boosting", "tree", _hgb),
    "XGBoost": ("Arbres et boosting", "tree", _xgb),
    "LightGBM": ("Arbres et boosting", "tree", _lgbm),
}
ENSEMBLES = {
    "Ridge + HistGB": ["Ridge", "HistGradientBoosting"],
    "Ridge + LightGBM": ["Ridge", "LightGBM"],
    "Ridge + LightGBM + XGBoost": ["Ridge", "LightGBM", "XGBoost"],
}
BASELINE = "Post typique (référence)"


def fit_predict(make, Ztr, Ytr, Zte) -> np.ndarray:
    """Un modèle par cible (réactions, commentaires, partages)."""
    return np.column_stack([make().fit(Ztr, Ytr[:, j]).predict(Zte) for j in range(Ytr.shape[1])])


def matrices(X, tr, te):
    lin = make_preprocessor().fit(X.iloc[tr])
    tree = make_tree_preprocessor().fit(X.iloc[tr])
    Z = {"lin": (lin.transform(X.iloc[tr]), lin.transform(X.iloc[te])),
         "tree": (tree.transform(X.iloc[tr]), tree.transform(X.iloc[te]))}
    sc = StandardScaler().fit(Z["tree"][0])
    Z["tree_std"] = (sc.transform(Z["tree"][0]), sc.transform(Z["tree"][1]))
    names = {"lin": lin.get_feature_names_out(), "tree": tree.get_feature_names_out()}
    return Z, names


class _Fixed:
    def __init__(self, p):
        self.p = p

    def predict(self, X):
        return self.p


def score(pred, yte, residuals=None, thr=None) -> tuple[dict, dict]:
    o = outputs(_Fixed(pred), None, yte[BASE_COLS].to_numpy(), yte["med_interactions"],
                residuals if residuals is not None else np.zeros(1))
    met = evaluate(o, yte, thr)
    rel_pred = o["log_total"] - np.log1p(yte["med_interactions"].to_numpy())
    met["MAE log"] = float(np.mean(np.abs(yte["rel_interactions"].to_numpy() - rel_pred)))
    met["Spearman"] = float(spearmanr(yte["rel_interactions"], rel_pred)[0]) if np.std(rel_pred) > 0 else 0.0
    return met, o


KEYS = ["R2 interactions (%)", "ROC AUC (viral)", "MAE log", "Spearman", "Erreur médiane relative",
        "R2 réactions (%)", "R2 commentaires (%)", "R2 partages (%)"]


def summarize(per_fold: list[dict]) -> dict:
    return {k: {"mean": float(np.mean([f[k] for f in per_fold])), "std": float(np.std([f[k] for f in per_fold])),
                "folds": [float(f[k]) for f in per_fold]} for k in KEYS} | {
        "time": float(np.sum([f.get("time", 0) for f in per_fold]))}


def benchmark(pages, X, y, verbose=True):
    folds = list(time_folds(pages["source"], pages["published_at"]))
    Y = y[TARGETS].to_numpy()
    per = {n: [] for n in [BASELINE, *MODELS, *ENSEMBLES, "Stacking (poids appris sur le passé)"]}
    preds = {n: [] for n in per}
    cache = []
    for k, (tr, te) in enumerate(folds):
        Z, names = matrices(X, tr, te)
        cache.append((tr, te, Z, names))
        yte = y.iloc[te]
        fp = {BASELINE: np.tile(np.median(Y[tr], axis=0), (len(te), 1))}
        times = {BASELINE: 0.0}
        for name, (_, kind, make) in MODELS.items():
            t0 = time.time()
            fp[name] = fit_predict(make, Z[kind][0], Y[tr], Z[kind][1])
            times[name] = time.time() - t0
            if verbose:
                print(f"  pli {k + 1} {name:<24} {times[name]:5.1f}s", flush=True)
        for name, parts in ENSEMBLES.items():
            fp[name] = np.mean([fp[p] for p in parts], axis=0)
            times[name] = sum(times[p] for p in parts)
        # Stacking temporel : poids du méta-modèle appris sur les prédictions des périodes de test PRÉCÉDENTES.
        base = ["Ridge", "LightGBM", "XGBoost", "MLP (64 neurones)"]
        if k == 0:
            fp["Stacking (poids appris sur le passé)"] = np.mean([fp[b] for b in base], axis=0)
        else:
            cols = []
            for j in range(Y.shape[1]):
                A = np.column_stack([np.concatenate([p[:, j] for p in preds[b]]) for b in base])
                t = np.concatenate([Y[f[1]][:, j] for f in folds[:k]])
                meta = Ridge(alpha=1.0, positive=True).fit(A, t)
                cols.append(meta.predict(np.column_stack([fp[b][:, j] for b in base])))
            fp["Stacking (poids appris sur le passé)"] = np.column_stack(cols)
        times["Stacking (poids appris sur le passé)"] = sum(times[b] for b in base)
        for name, p in fp.items():
            met, _ = score(p, yte)
            met["time"] = times[name]
            per[name].append(met)
            preds[name].append(p)
    return folds, cache, per, preds


# --------------------------------------------------------------------------- réglage (validation interne temporelle)
def tune(pages, X, y, folds, cache, verbose=True):
    """Pour chaque période de test : les hyperparamètres sont choisis sur une validation INTERNE
    (les 20 % les plus récents de l'apprentissage de chaque page), jamais sur la période de test."""
    rng = np.random.default_rng(RS)
    grids = {
        "Ridge": ("lin", lambda p: Ridge(**p), [{"alpha": a} for a in (1, 3, 10, 30, 100, 300)]),
        "LightGBM": ("tree", lambda p: _lgbm(**p),
                     [{"num_leaves": int(rng.choice([4, 7, 15, 31])), "learning_rate": float(rng.choice([0.02, 0.05, 0.1])),
                       "n_estimators": int(rng.choice([150, 300, 600])), "min_child_samples": int(rng.choice([20, 40, 80])),
                       "colsample_bytree": float(rng.choice([0.4, 0.7, 1.0])), "reg_lambda": float(rng.choice([0, 1, 10]))}
                      for _ in range(10)]),
        "XGBoost": ("tree", lambda p: _xgb(**p),
                    [{"max_depth": int(rng.choice([2, 3, 4, 6])), "learning_rate": float(rng.choice([0.02, 0.05, 0.1])),
                      "n_estimators": int(rng.choice([150, 300, 600])), "min_child_weight": int(rng.choice([5, 20, 50])),
                      "colsample_bytree": float(rng.choice([0.4, 0.7, 1.0])), "reg_lambda": float(rng.choice([1, 10, 30]))}
                     for _ in range(6)]),
        "HistGradientBoosting": ("tree", lambda p: _hgb(**p),
                                 [{"max_leaf_nodes": int(rng.choice([4, 7, 15, 31])), "learning_rate": float(rng.choice([0.02, 0.05, 0.1])),
                                   "max_iter": int(rng.choice([150, 300, 600])), "min_samples_leaf": int(rng.choice([20, 40, 80])),
                                   "l2_regularization": float(rng.choice([0, 1, 10]))} for _ in range(6)]),
    }
    Y = y[TARGETS].to_numpy()
    per = {n: [] for n in [*grids, "Ridge + HistGB", "Ridge + LightGBM", "Ridge + LightGBM + XGBoost"]}
    preds = {n: [] for n in per}
    chosen = {n: [] for n in grids}
    n_trials = sum(len(g[2]) for g in grids.values())
    for k, (tr, te, Z, _) in enumerate(cache):
        itr, iva = next(time_folds(pages["source"].iloc[tr], pages["published_at"].iloc[tr], n_folds=1, first_train=0.8))
        Zi, _ = matrices(X.iloc[tr].reset_index(drop=True), itr, iva)
        Yi = Y[tr]
        fp = {}
        for name, (kind, make, grid) in grids.items():
            errs = []
            for p in grid:
                pv = fit_predict(lambda p=p: make(p), Zi[kind][0], Yi[itr], Zi[kind][1])
                errs.append(float(np.mean((pv - Yi[iva]) ** 2)))
            best = grid[int(np.argmin(errs))]
            chosen[name].append(best)
            fp[name] = fit_predict(lambda: make(best), Z[kind][0], Y[tr], Z[kind][1])
            if verbose:
                print(f"  pli {k + 1} réglage {name:<22} -> {best}", flush=True)
        fp["Ridge + HistGB"] = (fp["Ridge"] + fp["HistGradientBoosting"]) / 2
        fp["Ridge + LightGBM"] = (fp["Ridge"] + fp["LightGBM"]) / 2
        fp["Ridge + LightGBM + XGBoost"] = (fp["Ridge"] + fp["LightGBM"] + fp["XGBoost"]) / 3
        for name, p in fp.items():
            met, _ = score(p, y.iloc[te])
            per[name].append(met)
            preds[name].append(p)
    return per, preds, chosen, n_trials


# --------------------------------------------------------------------------- apport de chaque groupe de variables
def ablation(y, cache, verbose=True):
    """Retire un groupe de variables, ré-entraîne (Ridge + LightGBM), mesure la perte sur les 4 périodes de test."""
    from src.feature_analysis import GROUP_COLUMNS
    Y = y[TARGETS].to_numpy()

    def cols_of(names, group):
        keep = np.ones(len(names), bool)
        for i, n in enumerate(names):
            block, _, col = n.partition("__")
            if group == "Mots (TF-IDF)":
                drop = block == "txt" and "truncatedsvd" not in col
            elif group == "N-grammes de caractères":
                drop = block == "chr" or (block == "txt" and "truncatedsvd" in col)
            else:
                drop = block in ("num", "cat") and any(col == c or col.startswith(c + "_") for c in GROUP_COLUMNS[group])
            keep[i] = not drop
        return keep

    def run(k, mask=None):
        tr, te, Z, names = cache[k]
        ml = np.ones(len(names["lin"]), bool) if mask is None else cols_of(names["lin"], mask)
        mt = np.ones(len(names["tree"]), bool) if mask is None else cols_of(names["tree"], mask)
        a = fit_predict(lambda: Ridge(alpha=10.0), Z["lin"][0][:, ml], Y[tr], Z["lin"][1][:, ml])
        b = fit_predict(_lgbm, Z["tree"][0][:, mt], Y[tr], Z["tree"][1][:, mt])
        return score((a + b) / 2, y.iloc[te])[0]

    ref = [run(k) for k in range(len(cache))]
    groups = ["Niveau habituel", "N-grammes de caractères", "Mots (TF-IDF)", "Calendrier", "Statistiques du texte",
              "Mots-clés", "Émotions"]
    rows = []
    for g in groups:
        f = [run(k, g) for k in range(len(cache))]
        d_auc = [r["ROC AUC (viral)"] - x["ROC AUC (viral)"] for r, x in zip(ref, f)]
        d_r2 = [r["R2 interactions (%)"] - x["R2 interactions (%)"] for r, x in zip(ref, f)]
        rows.append({"group": g, "d_auc": float(np.mean(d_auc)), "d_r2": float(np.mean(d_r2)),
                     "auc_folds": [float(v) for v in d_auc], "r2_folds": [float(v) for v in d_r2],
                     "won": int(sum(v > 0 for v in d_auc))})
        if verbose:
            print(f"  sans {g:<26} ΔAUC {np.mean(d_auc):+.4f}  ΔR² {np.mean(d_r2):+.4f}", flush=True)
    return {"ref_auc": float(np.mean([r["ROC AUC (viral)"] for r in ref])),
            "ref_r2": float(np.mean([r["R2 interactions (%)"] for r in ref])), "rows": rows}


# --------------------------------------------------------------------------- évaluation détaillée du modèle retenu
def evaluation(df, X, y, folds, fold_preds) -> dict:
    from src.feature_analysis import wilson
    te_all = np.concatenate([f[1] for f in folds])
    pred = np.concatenate(fold_preds)
    yy, dd, XX = y.iloc[te_all].reset_index(drop=True), df.iloc[te_all].reset_index(drop=True), X.iloc[te_all].reset_index(drop=True)
    typ = yy["med_interactions"].to_numpy()
    o = outputs(_Fixed(pred), None, yy[BASE_COLS].to_numpy(), typ, np.zeros(1))
    real, est = yy["raw_interactions"].to_numpy(), o["total"]
    rel_real, rel_pred = yy["rel_interactions"].to_numpy(), o["log_total"] - np.log1p(typ)
    res = np.log1p(real) - o["log_total"]
    factor = np.exp(np.abs(res))
    ape = np.abs(est - real) / np.maximum(real, 1)
    ape_typ = np.abs(typ - real) / np.maximum(real, 1)
    v = yy["viral"].to_numpy()

    # probabilité virale honnête : résidus des périodes précédentes uniquement (périodes 2 à 4)
    p_viral = np.full(len(te_all), np.nan)
    start = 0
    bounds = []
    for f in folds:
        bounds.append((start, start + len(f[1])))
        start += len(f[1])
    for k in range(1, len(folds)):
        a, b = bounds[k]
        p_viral[a:b] = viral_probability(o["log_total"][a:b], typ[a:b], res[:a])
    ok = ~np.isnan(p_viral)
    thr = decision_threshold(p_viral[ok], float(v[ok].mean()))
    flag = p_viral[ok] >= thr
    tp, fp_, fn = int((flag & (v[ok] == 1)).sum()), int((flag & (v[ok] == 0)).sum()), int((~flag & (v[ok] == 1)).sum())
    order = np.argsort(-p_viral[ok])
    deciles = [float(v[ok][order][int(i * ok.sum() / 10):int((i + 1) * ok.sum() / 10)].mean()) for i in range(10)]
    calib = []
    edges = [0, 0.1, 0.2, 0.3, 0.45, 1.01]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p_viral[ok] >= a) & (p_viral[ok] < b)
        if m.sum():
            calib.append({"label": f"{a:.0%}-{min(b, 1):.0%}", "n": int(m.sum()), "pred": float(p_viral[ok][m].mean()),
                          "real": float(v[ok][m].mean())})
    from sklearn.metrics import roc_curve
    score_v = o["log_total"] - np.log1p(VIRAL_MULTIPLIER * typ)
    fpr, tpr, _ = roc_curve(v, score_v)
    idx = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))

    def seg(labels, order):
        rows = []
        for c in order:
            m = (np.asarray(labels) == c)
            if m.sum() < 25:
                continue
            rows.append({"label": c, "n": int(m.sum()), "ape": float(np.median(ape[m])), "factor": float(np.median(factor[m])),
                         "ape_typ": float(np.median(ape_typ[m])),
                         "auc": float(roc_auc_score(v[m], score_v[m])) if 0 < v[m].sum() < m.sum() else None})
        return rows

    nw = pd.cut(XX["n_words"], [0, 10, 40, 1e9], right=False, labels=["court (< 10 mots)", "moyen (10-39)", "long (40 +)"]).astype(str)
    tl = pd.cut(typ, [0, 50, 200, 1000, 1e12], right=False, labels=["< 50", "50-199", "200-999", "1 000 +"]).astype(str)
    tlabel = {"page_media": "médias", "page_brand": "marques", "group": "groupe"}
    mlabel = {"photo": "photo", "video": "vidéo", "text": "texte"}
    rng = np.random.default_rng(RS)
    samp = rng.choice(len(real), min(1400, len(real)), replace=False)
    return {
        "n": int(len(te_all)), "r2_rel": float(r2_score(rel_real, rel_pred)),
        "r2_log_abs": float(r2_score(np.log1p(real), o["log_total"])),
        "r2_log_abs_typ": float(r2_score(np.log1p(real), np.log1p(typ))),
        "auc": float(roc_auc_score(v, score_v)), "spearman": float(spearmanr(rel_real, rel_pred)[0]),
        "ape_median": float(np.median(ape)), "ape_median_typ": float(np.median(ape_typ)),
        "factor_median": float(np.median(factor)), "within2": float((factor <= 2).mean()),
        "within2_typ": float((np.exp(np.abs(np.log1p(real) - np.log1p(typ))) <= 2).mean()),
        "within3": float((factor <= 3).mean()), "bias": float(np.median(est / np.maximum(real, 1))),
        "mae_raw": float(np.mean(np.abs(est - real))), "mae_raw_typ": float(np.mean(np.abs(typ - real))),
        "res_q": [float(np.quantile(res, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
        "interval80": [float(np.exp(np.quantile(res, 0.1))), float(np.exp(np.quantile(res, 0.9)))],
        "scatter": {"real": np.round(real[samp], 0).tolist(), "pred": np.round(est[samp], 1).tolist(),
                    "viral": v[samp].astype(int).tolist()},
        "rel_scatter": {"real": np.round(rel_real[samp], 3).tolist(), "pred": np.round(rel_pred[samp], 3).tolist()},
        "viral": {"n": int(ok.sum()), "rate": float(v[ok].mean()), "threshold": float(thr), "tp": tp, "fp": fp_, "fn": fn,
                  "precision": tp / max(tp + fp_, 1), "recall": tp / max(tp + fn, 1), "deciles": deciles, "calib": calib,
                  "roc": {"fpr": np.round(fpr[idx], 4).tolist(), "tpr": np.round(tpr[idx], 4).tolist()}},
        "segments": {
            "Type de source": seg(dd["source_type"].map(tlabel), ["médias", "marques", "groupe"]),
            "Média": seg(dd["media_type"].fillna("text").map(mlabel), ["photo", "vidéo", "texte"]),
            "Longueur du texte": seg(nw, ["court (< 10 mots)", "moyen (10-39)", "long (40 +)"]),
            "Interactions habituelles": seg(tl, ["< 50", "50-199", "200-999", "1 000 +"]),
        },
        "by_page": sorted(seg(dd["source"], list(pd.unique(dd["source"]))), key=lambda r: r["ape"]),
    }


def importance(pages, X, y) -> dict:
    from src.feature_analysis import lab, permutation
    perm = permutation(pages, X, y)
    return {"ref_auc": float(perm["ref_auc"]), "ref_r2": float(perm["ref_r2"]), "n_train": perm["n_train"], "n_test": perm["n_test"],
            "groups": [{"group": r.groupe, "auc": float(r.perte_auc), "std": float(r.std_auc), "r2": float(r.perte_r2)}
                       for r in perm["groups"].sort_values("perte_auc", ascending=False).itertuples()],
            "variables": [{"label": lab(r.variable), "group": r.groupe, "auc": float(r.perte_auc), "std": float(r.std_auc)}
                          for r in perm["variables"].sort_values("perte_auc", ascending=False).head(12).itertuples()],
            "words": [{"mot": r.mot, "poids": float(r.poids)} for r in perm["words"].itertuples()]}


# --------------------------------------------------------------------------- classification (binaire et 3 classes)
LOW, HIGH = 0.5, 2.0      # Faible : moins de la moitié de l'habitude ; Élevé : au moins le double
CLASSES = ["Faible", "Moyen", "Élevé"]


def classification(pages, X, y, verbose=True) -> dict:
    """Les deux formulations « catégories » du sujet, sur les mêmes périodes de test :
    binaire (viral / non viral) et 3 classes (engagement faible / moyen / élevé).
    Chaque classifieur est comparé à la voie « régression » : on prédit le nombre, puis on applique les seuils."""
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score
    from xgboost import XGBClassifier

    clfs = {
        "Régression logistique": ("lin", lambda: LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        "Random Forest": ("tree", lambda: RandomForestClassifier(400, min_samples_leaf=5, max_features=0.33, n_jobs=4,
                                                                  class_weight="balanced_subsample", random_state=RS)),
        "HistGradientBoosting": ("tree", lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=RS)),
        "XGBoost": ("tree", lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=5,
                                                  subsample=0.8, colsample_bytree=0.7, random_state=RS, n_jobs=4, verbosity=0)),
        "LightGBM": ("tree", lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=RS,
                                                    verbose=-1, n_jobs=4)),
    }
    REG = "Via la régression (Ridge + HistGB)"
    ENS = "Logistique + XGBoost (moyenne)"
    rel = y["rel_interactions"].to_numpy()
    cls = np.digitize(rel, [np.log(LOW), np.log(HIGH)])          # 0 faible, 1 moyen, 2 élevé
    v = y["viral"].to_numpy()
    Y = y[TARGETS].to_numpy()
    names = ["Toujours la classe majoritaire", *clfs, ENS, REG]
    binm, mulm = {n: [] for n in names}, {n: [] for n in names}
    cm = {n: np.zeros((3, 3), int) for n in names}
    for k, (tr, te) in enumerate(time_folds(pages["source"], pages["published_at"])):
        Z, _ = matrices(X, tr, te)
        yte = y.iloc[te]
        typ = yte["med_interactions"].to_numpy()
        sb, pm = {}, {}
        for n, (kind, make) in clfs.items():
            sb[n] = make().fit(Z[kind][0], v[tr]).predict_proba(Z[kind][1])[:, 1]
            pm[n] = make().fit(Z[kind][0], cls[tr]).predict_proba(Z[kind][1])
            if verbose:
                print(f"  pli {k + 1} classification {n}", flush=True)
        sb[ENS] = (pd.Series(sb["Régression logistique"]).rank(pct=True).to_numpy()
                   + pd.Series(sb["XGBoost"]).rank(pct=True).to_numpy()) / 2
        pm[ENS] = (pm["Régression logistique"] + pm["XGBoost"]) / 2
        reg = (fit_predict(lambda: Ridge(alpha=10.0), Z["lin"][0], Y[tr], Z["lin"][1])
               + fit_predict(_hgb, Z["tree"][0], Y[tr], Z["tree"][1])) / 2
        o = outputs(_Fixed(reg), None, yte[BASE_COLS].to_numpy(), typ, np.zeros(1))
        rel_pred = o["log_total"] - np.log1p(typ)
        sb[REG] = o["log_total"] - np.log1p(VIRAL_MULTIPLIER * typ)
        # la régression est prudente (prédictions resserrées autour de 0) : seuils placés aux quantiles
        # des classes de l'apprentissage, comme pour le verdict viral
        share = np.bincount(cls[tr], minlength=3) / len(tr)
        cuts = np.quantile(rel_pred, [share[0], share[0] + share[1]])
        hard = {n: p.argmax(1) for n, p in pm.items()}
        hard[REG] = np.digitize(rel_pred, cuts)
        maj = int(np.bincount(cls[tr]).argmax())
        hard["Toujours la classe majoritaire"] = np.full(len(te), maj)
        sb["Toujours la classe majoritaire"] = np.zeros(len(te))
        rate = v[tr].mean()
        for n in names:
            s = sb[n]
            flag = s >= np.quantile(s, 1 - rate) if np.std(s) > 0 else np.zeros(len(s), bool)
            binm[n].append({"auc": roc_auc_score(v[te], s) if np.std(s) > 0 else 0.5,
                            "ap": average_precision_score(v[te], s), "f1": f1_score(v[te], flag, zero_division=0)})
            mulm[n].append({"acc": accuracy_score(cls[te], hard[n]),
                            "f1": f1_score(cls[te], hard[n], average="macro", zero_division=0)})
            cm[n] += confusion_matrix(cls[te], hard[n], labels=[0, 1, 2])

    def agg(d):
        return [{"name": n, **{k: {"mean": float(np.mean([f[k] for f in fs])), "std": float(np.std([f[k] for f in fs]))}
                               for k in fs[0]}} for n, fs in d.items()]
    best_multi = max((n for n in names if n != "Toujours la classe majoritaire"), key=lambda n: np.mean([f["f1"] for f in mulm[n]]))
    return {"binary": agg(binm), "multi": agg(mulm), "classes": CLASSES, "low": LOW, "high": HIGH,
            "class_share": (np.bincount(cls, minlength=3) / len(cls)).tolist(), "viral_rate": float(v.mean()),
            "best_multi": best_multi, "confusion": cm[best_multi].tolist(),
            "confusions": {n: c.tolist() for n, c in cm.items()}}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    raw, df_all, df, X, y, trace = load_all()
    out_file = OUT
    if "--smoke" in sys.argv:            # essai rapide sur 1 post sur 4 (vérifie que tout s'exécute)
        idx = np.arange(0, len(X), 6)
        df, X, y = (t.iloc[idx].reset_index(drop=True) for t in (df, X, y))
        out_file = OUT.with_name("benchmark_smoke.json")
    pages = df[["source", "published_at"]]
    print(f"{len(raw)} posts collectés -> {len(X)} utilisables", flush=True)
    if "--classif" in sys.argv:          # ajoute seulement la partie classification au fichier existant
        res = json.loads(OUT.read_text(encoding="utf-8"))
        res["classif"] = classification(pages, X, y)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {OUT}")
        return
    res = {"trace": trace, "data": data_study(raw, df_all, df, X, y)}
    print("Comparaison des modèles", flush=True)
    folds, cache, per, preds = benchmark(pages, X, y)
    res["folds"] = [{"train": int(len(a)), "test": int(len(b))} for a, b in folds]
    fam = {BASELINE: "Référence", **{n: m[0] for n, m in MODELS.items()}, **{n: "Ensembles" for n in ENSEMBLES},
           "Stacking (poids appris sur le passé)": "Ensembles"}
    res["models"] = [{"name": n, "family": fam[n], **summarize(f)} for n, f in per.items()]
    res["n_features"] = {"lin": int(cache[-1][2]["lin"][0].shape[1]), "tree": int(cache[-1][2]["tree"][0].shape[1])}
    print("Réglage", flush=True)
    tper, tpreds, chosen, n_trials = tune(pages, X, y, folds, cache)
    res["tuned"] = [{"name": n, **summarize(f), "before": summarize(per[n])} for n, f in tper.items()]
    res["tuning"] = {"n_trials": n_trials, "chosen": chosen}
    best = max(tper, key=lambda n: (round(np.mean([f["ROC AUC (viral)"] for f in tper[n]]), 2),
                                    np.mean([f["R2 interactions (%)"] for f in tper[n]])))
    res["best"] = best
    print(f"Modèle retenu : {best}", flush=True)
    res["eval"] = evaluation(df, X, y, folds, tpreds[best])
    res["eval_baseline_auc"] = float(np.mean([f["ROC AUC (viral)"] for f in per[BASELINE]]))
    print("Apport des groupes de variables", flush=True)
    res["ablation"] = ablation(y, cache)
    print("Importance par permutation", flush=True)
    res["importance"] = importance(pages, X, y)
    print("Classification", flush=True)
    res["classif"] = classification(pages, X, y)
    res["elapsed"] = time.time() - t0
    out_file.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out_file}  ({res['elapsed']:.0f} s)")


if __name__ == "__main__":
    main()
