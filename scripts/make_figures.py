"""Draw every figure in reports/figures/ from the JSON/CSV results.

    python scripts/make_figures.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from csa.data import ROOT, load_clothing_with_splits
from csa.metrics import onehot, reliability_curve

REP = ROOT / "reports"
FIG = REP / "figures"
# fixed categorical order, never cycled
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})
NICE = {"vader_rule": "VADER (rules)", "vader_lr": "VADER + LR", "tfidf_lr": "TF-IDF + LR",
        "nbsvm": "NB-SVM", "vectors_lr": "word vectors + LR", "bigru_att": "BiGRU + attention",
        "avg_ensemble": "average of 3", "sentence_lr": "sentence LR", "clause_lr": "clause LR (ours)",
        "vader_sentence": "VADER sentence", "vader_clause": "VADER clause", "majority": "majority class"}


def models_fig(s):
    order = sorted(s["models"], key=lambda m: s["models"][m]["macro_f1"][0])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, m in enumerate(order):
        p, lo, hi = s["models"][m]["macro_f1"]
        ax.plot([lo, hi], [i, i], color=C[0], lw=2, solid_capstyle="round")
        ax.plot(p, i, "o", color=C[0], ms=7, mec="white", mew=1.5)
        ms = s["models"][m].get("ms_per_1k")
        lab = f"{p:.3f}" + (f"   {ms:.0f} ms / 1k reviews" if ms else "")
        ax.text(hi + 0.006, i, lab, va="center", color=MUTED, fontsize=8.5)
    ax.set_yticks(range(len(order)), [NICE[m] for m in order], color=INK)
    ax.set_xlim(0.38, 0.82)
    ax.set_xlabel("macro-F1 on held-out products (95% CI, product bootstrap)")
    ax.grid(axis="y", visible=False)
    ax.set_title("3-class review sentiment, clothing test set (3,830 reviews)", loc="left", color=INK)
    fig.savefig(FIG / "models.png")


def cross_domain_fig(cd):
    r = cd["results"]
    doms = list(next(iter(r.values())).keys())
    show = ["tfidf_lr", "nbsvm", "vader_rule"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(doms))
    for k, m in enumerate(show):
        y = [r[m][d]["accuracy"][0] for d in doms]
        ax.plot(x, y, "-o", color=C[k], lw=2, ms=7, mec="white", mew=1.5, label=NICE[m])
    ax.set_xticks(x, ["clothing\n(in-domain)", "Amazon\nphones", "Yelp\nrestaurants", "IMDB\nmovies"])
    ax.set_xlim(-0.2, len(doms) - 0.8)
    ax.set_ylabel("accuracy, binary")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Trained on clothing reviews, tested elsewhere", loc="left", color=INK)
    fig.savefig(FIG / "cross_domain.png")


def reliability_fig():
    df = load_clothing_with_splits()
    te = df[df.split == "test"]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    s = json.loads((REP / "sentiment.json").read_text())["models"]
    shown = [m for m in ["tfidf_lr", "nbsvm", "bigru_att"]
             if m in s and (ROOT / "runs" / "sentiment" / f"{m}.npz").exists()]
    for k, m in enumerate(shown):
        d = np.load(ROOT / "runs" / "sentiment" / f"{m}.npz", allow_pickle=True)
        lab = dict(zip(d["review_id"], range(len(d["review_id"]))))
        y = te.set_index("review_id").loc[list(lab), "label"].to_numpy()
        pts = reliability_curve(onehot(y, list(d["classes"])), d["proba"])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=C[k], lw=2, ms=6, mec="white",
                label=f"{NICE[m]}  (ECE {s[m]['ece']:.3f})")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_xlim(0.3, 1.01)
    ax.set_ylim(0.3, 1.01)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Calibration (test set)", loc="left", color=INK)
    fig.savefig(FIG / "reliability.png")


def learning_curve_fig(s):
    lc = s["learning_curve"]
    fr = sorted(lc, key=lambda k: lc[k]["n_reviews"])
    n = [lc[f]["n_reviews"] for f in fr]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for k, m in enumerate(["tfidf_lr", "nbsvm", "vader_lr"]):
        y = [lc[f][m] for f in fr]
        ax.plot(n, y, "-o", color=C[k], lw=2, ms=6, mec="white", label=NICE[m])
    ax.set_xscale("log")
    ax.set_xlabel("training reviews (log scale)")
    ax.set_ylabel("test macro-F1")
    ax.legend(fontsize=8.5)
    ax.set_title("How much labelled data is enough?", loc="left", color=INK)
    fig.savefig(FIG / "learning_curve.png")


def absa_fig(a):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    for ax, (name, key, ms) in zip(axes, [("SemEval-2016 restaurants", "semeval16",
                                           ["vader_sentence", "sentence_lr", "clause_lr"]),
                                          ("MAMS (every sentence is mixed)", "mams",
                                           ["vader_sentence", "sentence_lr", "clause_lr"])]):
        pol = a[key]["polarity"]
        x = np.arange(len(ms))
        if key == "semeval16":
            single = [pol[m]["accuracy_single"] for m in ms]
            mixed = [pol[m]["accuracy_mixed"] for m in ms]
            ax.bar(x - 0.19, single, 0.36, color=C[0], label="single-polarity sentences")
            ax.bar(x + 0.19, mixed, 0.36, color=C[1], label="mixed-polarity sentences")
            ax.legend(fontsize=8, loc="upper left")
        else:
            acc = [pol[m]["accuracy"][0] for m in ms]
            ax.bar(x, acc, 0.5, color=C[1])
            ceil = a["mams"]["sentence_level_ceiling"]
            ax.axhline(ceil, color=MUTED, ls="--", lw=1)
            ax.text(-0.35, ceil + 0.03, f"best possible for an aspect-blind model ({ceil:.2f})",
                    fontsize=8, color=MUTED)
        ax.set_xticks(x, [NICE[m] for m in ms], fontsize=8.5)
        ax.set_title(name, loc="left", color=INK, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("polarity accuracy (gold aspects)")
    axes[0].set_ylim(0, 1)
    fig.savefig(FIG / "absa_mixed.png")


def drivers_fig():
    d = pd.read_csv(REP / "insights" / "drivers.csv").sort_values("ame")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(d))
    ax.barh(y, d.ame, height=0.55, color=C[0])
    ax.errorbar(d.ame, y, xerr=[d.ame - d.ame_lo, d.ame_hi - d.ame], fmt="none", ecolor=INK, lw=1, capsize=2)
    for yi, (a, p) in enumerate(zip(d.ame_hi, d.prevalence)):
        ax.text(a + 0.004, yi, f"in {p:.1%} of reviews", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y, d.aspect, color=INK)
    ax.set_xlabel("added probability of 'would not recommend' (average marginal effect)")
    ax.set_xlim(-0.03, 0.25)
    ax.grid(axis="y", visible=False)
    ax.set_title("What a negative mention of each aspect costs", loc="left", color=INK)
    fig.savefig(FIG / "drivers.png")


def heatmap_fig():
    h = pd.read_csv(REP / "insights" / "department_aspects.csv", index_col=0)
    h = h[h.reviews >= 500].drop(columns="reviews")
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.imshow(h.to_numpy(), cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(h.shape[1]), h.columns)
    ax.set_yticks(range(h.shape[0]), h.index)
    ax.grid(False)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.iat[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > h.to_numpy().max() * 0.55 else INK)
    fig.colorbar(im, ax=ax, fraction=0.03, format=lambda v, _: f"{v:.0%}")
    ax.set_title("Share of reviews with a negative mention, by department", loc="left", color=INK)
    fig.savefig(FIG / "department_aspects.png")


def confusion_fig():
    df = load_clothing_with_splits()
    te = df[df.split == "test"].set_index("review_id")
    d = np.load(ROOT / "runs" / "sentiment" / "nbsvm.npz", allow_pickle=True)
    cls = list(d["classes"])
    y = te.loc[d["review_id"], "label"].to_numpy()
    p = np.array(cls)[d["proba"].argmax(1)]
    cm = confusion_matrix(y, p, labels=cls, normalize="true")
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", BLUES), vmin=0, vmax=1)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), cls)
    ax.set_yticks(range(3), cls)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (from stars)")
    ax.set_title("NB-SVM, row-normalised", loc="left", color=INK)
    fig.savefig(FIG / "confusion_nbsvm.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    s = json.loads((REP / "sentiment.json").read_text())
    models_fig(s)
    learning_curve_fig(s)
    reliability_fig()
    confusion_fig()
    cross_domain_fig(json.loads((REP / "cross_domain.json").read_text()))
    absa_fig(json.loads((REP / "absa.json").read_text()))
    drivers_fig()
    heatmap_fig()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
