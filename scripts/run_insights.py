"""Experiment 3: what drives "would not recommend" in the clothing reviews.

All aspect scores are cross-fitted (5 product-grouped folds), so no review is
scored by a model that was trained on its own product.

    python scripts/run_insights.py
"""
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from csa.data import ROOT, load_clothing
from csa.insights import (ASPECTS, crossfit_aspects, department_heatmap, driver_analysis,
                          mismatch_audit, product_watchlist, review_matrix)

OUT = ROOT / "reports" / "insights"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_clothing()
    df["not_recommended"] = 1 - df["recommended"]
    print("cross-fitting aspect scores ...")
    long, oof = crossfit_aspects(df)
    long.to_csv(OUT / "aspect_mentions.csv.gz", index=False, compression="gzip")
    W = review_matrix(df, long)
    res = {}

    # sanity check: does the average aspect score track the star rating?
    per_review = long.groupby("review_id").score.mean()
    r = df.set_index("review_id").loc[per_review.index, "rating"]
    rho = spearmanr(per_review.to_numpy(), r.to_numpy())
    res["aspect_score_vs_rating_spearman"] = float(rho.statistic)
    res["reviews_with_any_aspect"] = float(df.review_id.isin(long.review_id).mean())
    res["mentions"] = long.groupby(["aspect", "polarity"]).size().unstack(fill_value=0).to_dict()
    print("spearman(aspect score, rating) =", round(rho.statistic, 3))

    drivers, coef = driver_analysis(df, W)
    drivers.to_csv(OUT / "drivers.csv", index=False)
    res["drivers"] = drivers.to_dict(orient="records")
    print(drivers[["aspect", "prevalence", "ame", "ame_lo", "ame_hi", "share_of_outcome"]].round(3).to_string(index=False))

    heat = department_heatmap(df, W)
    heat.to_csv(OUT / "department_aspects.csv")
    res["department_aspects"] = heat.round(4).to_dict(orient="index")

    res["watchlists"] = {}
    for aspect in ["fit", "quality", "fabric"]:
        wl, prior = product_watchlist(df, W, aspect)
        wl.to_csv(OUT / f"watchlist_{aspect}.csv")
        res["watchlists"][aspect] = {"prior": prior, "top": wl.reset_index().round(4).to_dict(orient="records")}

    audit, ex = mismatch_audit(df, oof)
    audit.to_csv(OUT / "mismatch_audit.csv", index=False)
    res["mismatch_audit"] = audit.to_dict(orient="records")
    res["mismatch_examples"] = {k: v.round(3).to_dict(orient="records") for k, v in ex.items()}
    print(audit.round(3).to_string(index=False))

    # coverage: what do negative reviews talk about when no aspect fires?
    neg = df[df.label == "negative"]
    has_neg_aspect = W.reindex(neg.review_id)[[f"neg_{a}" for a in ASPECTS]].sum(axis=1) > 0
    res["negative_reviews_with_negative_aspect"] = float(has_neg_aspect.mean())
    missed = neg[~has_neg_aspect.to_numpy()]
    # of the misses, how many mention an aspect that the clause model did not score negative?
    res["missed_with_some_aspect_mention"] = float(missed.review_id.isin(long.review_id).mean())
    print("missed reviews that still mention an aspect:", round(res["missed_with_some_aspect_mention"], 3))
    vec = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.5)
    X = vec.fit_transform(missed.text)
    nmf = NMF(n_components=6, random_state=0, init="nndsvd").fit(X)
    terms = vec.get_feature_names_out()
    res["missed_topics"] = [[terms[i] for i in comp.argsort()[::-1][:8]] for comp in nmf.components_]
    print("negative reviews with a negative aspect:", round(has_neg_aspect.mean(), 3))
    for t in res["missed_topics"]:
        print("  missed topic:", ", ".join(t))

    # out-of-fold review-level quality, a second check on the cross-fitted models
    pred = np.array(["negative", "neutral", "positive"])[oof.to_numpy().argmax(1)]
    res["oof_accuracy"] = float((pred == df.label.to_numpy()).mean())

    (ROOT / "reports" / "insights.json").write_text(json.dumps(res, indent=2, default=float))
    print("wrote reports/insights.json")


if __name__ == "__main__":
    main()
