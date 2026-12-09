"""Turning per-review predictions into things a merchandising team can act on.

Functions here take a DataFrame of reviews and return DataFrames; plotting and
report writing happen in scripts/run_insights.py and csa/report.py.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .absa import compile_lexicon
from .lexicons import CLOTHING
from .models import TfidfLR
from .text import clauses, sentences

ASPECTS = list(CLOTHING)
_PATS = compile_lexicon(CLOTHING)


def aspect_clauses(text):
    """[(aspect, clause)] for every clause that mentions an aspect keyword."""
    out = []
    for s in sentences(text):
        for c in clauses(s):
            for a, p in _PATS.items():
                if p.search(c):
                    out.append((a, c))
    return out


def clause_polarity(model, clause_texts):
    """P(positive) - P(negative) from a review-level 3-class model, in [-1, 1]."""
    if not clause_texts:
        return np.zeros(0)
    P = model.predict_proba(clause_texts)
    cls = list(model.classes_)
    return P[:, cls.index("positive")] - P[:, cls.index("negative")]


def extract_aspects(df, model, threshold=0.25):
    """Long table: review_id, aspect, clause, score, polarity.

    A clause counts as negative below -threshold, positive above +threshold,
    otherwise neutral (often just a size statement like "I ordered a small").
    """
    rows = [(rid, a, c) for rid, t in zip(df.review_id, df.text) for a, c in aspect_clauses(t)]
    long = pd.DataFrame(rows, columns=["review_id", "aspect", "clause"])
    long["score"] = clause_polarity(model, long.clause.tolist())
    long["polarity"] = np.select([long.score <= -threshold, long.score >= threshold],
                                 ["negative", "positive"], "neutral")
    return long


def crossfit_aspects(df, n_folds=5, C=4.0, seed=0):
    """Score every review's clauses with a model that never saw that review's
    product. Product-grouped folds, so the scores used for the driver
    analysis are out-of-sample for every row.

    Also returns out-of-fold review-level probabilities for the mismatch audit.
    """
    parts, oof = [], np.zeros((len(df), 3))
    folds = GroupKFold(n_splits=n_folds)
    for k, (tr, te) in enumerate(folds.split(df, groups=df.product_id)):
        m = TfidfLR(C=C).fit(df.text.iloc[tr].tolist(), df.label.iloc[tr].to_numpy())
        sub = df.iloc[te]
        parts.append(extract_aspects(sub, m))
        oof[te] = m.predict_proba(sub.text.tolist())
    classes = ["negative", "neutral", "positive"]
    oof = pd.DataFrame(oof, columns=[f"p_{c}" for c in classes], index=df.index)
    return pd.concat(parts, ignore_index=True), oof


def review_matrix(df, long):
    """Wide 0/1 matrix: neg_<aspect>, pos_<aspect> per review."""
    agg = long[long.polarity != "neutral"].groupby(["review_id", "aspect", "polarity"]).size()
    agg = agg.unstack(["polarity", "aspect"], fill_value=0) > 0
    agg.columns = [f"{'neg' if p == 'negative' else 'pos'}_{a}" for p, a in agg.columns]
    cols = [f"{p}_{a}" for p in ("neg", "pos") for a in ASPECTS]
    W = agg.reindex(columns=cols, fill_value=False).astype(int)
    return df[["review_id"]].merge(W, left_on="review_id", right_index=True, how="left").fillna(0).set_index("review_id")


def driver_analysis(df, W, outcome="not_recommended", n_boot=200, seed=0):
    """Logistic model of the outcome on aspect indicators + department + length.

    Reported per aspect:
      prevalence       share of reviews with a negative mention
      ame              average marginal effect of a negative mention on
                       P(outcome), i.e. the model's risk difference
      share_of_outcome share of outcome reviews that contain the mention
    CIs come from resampling whole products, since reviews of the same item
    share the same flaw.
    """
    y = (df[outcome] if outcome in df else 1 - df["recommended"]).to_numpy()
    controls = pd.get_dummies(df["department"], prefix="dept", drop_first=True).astype(float)
    controls["log_words"] = np.log1p(df["text"].str.split().str.len()).to_numpy()
    X = pd.concat([W.reset_index(drop=True), controls.reset_index(drop=True)], axis=1)
    neg_cols = [c for c in W.columns if c.startswith("neg_")]

    def fit_ame(Xs, ys):
        m = LogisticRegression(C=1.0, max_iter=3000).fit(Xs, ys)
        out = {}
        for c in neg_cols:
            X1, X0 = Xs.copy(), Xs.copy()
            X1[c], X0[c] = 1, 0
            out[c] = float((m.predict_proba(X1)[:, 1] - m.predict_proba(X0)[:, 1]).mean())
        return out, m

    point, model = fit_ame(X, y)
    groups = df["product_id"].to_numpy()
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        boots.append(fit_ame(X.iloc[idx], y[idx])[0])
    rows = []
    for c in neg_cols:
        b = np.array([d[c] for d in boots])
        has = W[c].to_numpy() == 1
        rows.append({"aspect": c[4:], "prevalence": float(has.mean()), "ame": point[c],
                     "ame_lo": float(np.percentile(b, 2.5)), "ame_hi": float(np.percentile(b, 97.5)),
                     "raw_rate_with": float(y[has].mean()) if has.any() else np.nan,
                     "raw_rate_without": float(y[~has].mean()),
                     "share_of_outcome": float(has[y == 1].mean())})
    coef = dict(zip(X.columns, model.coef_[0]))
    return pd.DataFrame(rows).sort_values("ame", ascending=False), coef


def department_heatmap(df, W):
    """Rate of negative mentions per aspect within each department."""
    neg_cols = [f"neg_{a}" for a in ASPECTS]
    t = W[neg_cols].copy()
    t["department"] = df.set_index("review_id").loc[W.index, "department"].to_numpy()
    out = t.groupby("department")[neg_cols].mean()
    out.columns = ASPECTS
    out["reviews"] = t.groupby("department").size()
    return out


def shrunk_rates(counts, totals):
    """Empirical-Bayes beta-binomial shrinkage (method of moments).

    A product with 2 fit complaints out of 3 reviews shouldn't outrank one
    with 60 out of 200. Returns posterior means and the fitted prior.
    """
    counts, totals = np.asarray(counts, float), np.asarray(totals, float)
    p = counts / totals
    m = np.average(p, weights=totals)
    v = np.average((p - m) ** 2, weights=totals)
    # moment estimate of the beta prior strength, clipped to stay sensible
    nbar = totals.mean()
    strength = max(1.0, min(500.0, (m * (1 - m) - v) / max(v - m * (1 - m) / nbar, 1e-6)))
    a, b = m * strength, (1 - m) * strength
    return (counts + a) / (totals + a + b), (a, b)


def product_watchlist(df, W, aspect, min_reviews=15, top=15):
    neg = W[f"neg_{aspect}"]
    t = pd.DataFrame({"product_id": df.set_index("review_id").loc[W.index, "product_id"].to_numpy(),
                      "department": df.set_index("review_id").loc[W.index, "department"].to_numpy(),
                      "class_name": df.set_index("review_id").loc[W.index, "class_name"].to_numpy(),
                      "neg": neg.to_numpy(),
                      "not_rec": 1 - df.set_index("review_id").loc[W.index, "recommended"].to_numpy()})
    g = t.groupby("product_id").agg(department=("department", "first"), class_name=("class_name", "first"),
                                    reviews=("neg", "size"), complaints=("neg", "sum"),
                                    not_recommended=("not_rec", "mean"))
    g = g[g.reviews >= min_reviews].copy()
    g["raw_rate"] = g.complaints / g.reviews
    g["shrunk_rate"], prior = shrunk_rates(g.complaints, g.reviews)
    base = g.complaints.sum() / g.reviews.sum()
    g["vs_catalog"] = g.shrunk_rate / base
    return g.sort_values("shrunk_rate", ascending=False).head(top), {"prior_a": prior[0], "prior_b": prior[1],
                                                                      "catalog_rate": float(base)}


def mismatch_audit(df, oof, hi=0.6):
    """Reviews whose text disagrees with their stars, checked against the
    independent 'recommended' flag the customer also ticked."""
    d = df[["review_id", "rating", "recommended", "text"]].copy().reset_index(drop=True)
    d = pd.concat([d, oof.reset_index(drop=True)], axis=1)
    groups = {
        "4-5 stars, text reads negative": (d.rating >= 4) & (d.p_negative >= hi),
        "4-5 stars, all": d.rating >= 4,
        "1-2 stars, text reads positive": (d.rating <= 2) & (d.p_positive >= hi),
        "1-2 stars, all": d.rating <= 2,
    }
    rows = [{"group": k, "reviews": int(m.sum()), "recommended_rate": float(d.recommended[m].mean())}
            for k, m in groups.items()]
    examples = {
        "high_stars_negative_text": d[groups["4-5 stars, text reads negative"]]
        .sort_values("p_negative", ascending=False).head(8)[["rating", "recommended", "p_negative", "text"]],
        "low_stars_positive_text": d[groups["1-2 stars, text reads positive"]]
        .sort_values("p_positive", ascending=False).head(8)[["rating", "recommended", "p_positive", "text"]],
    }
    return pd.DataFrame(rows), examples
