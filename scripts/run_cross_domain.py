"""Experiment 1b: does a model trained on clothing reviews carry over to other
domains? Binary task (3-star reviews dropped), tested on the Kotzias et al.
sentences from Amazon (phones), Yelp (restaurants) and IMDB (movies).

VADER needs no training, so it is the natural yardstick for "out of domain".

    python scripts/run_cross_domain.py
"""
import json

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from csa.data import ROOT, load_clothing_with_splits, load_uci
from csa.metrics import bootstrap_ci
from csa.models import NBSVM, TfidfLR, VaderLR, VaderRule, VectorLR

OUT = ROOT / "reports" / "cross_domain.json"


def main():
    df = load_clothing_with_splits()
    df = df[df.label != "neutral"]
    tr, te = df[df.split == "train"], df[df.split == "test"]
    sets = {"clothing (in-domain)": te[["text", "label"]]}
    for d in ["amazon", "yelp", "imdb"]:
        sets[d] = load_uci(d)
    sent = json.loads((ROOT / "reports" / "sentiment.json").read_text())["models"]
    models = {
        "vader_rule": VaderRule(),
        "vader_lr": VaderLR(),
        "tfidf_lr": TfidfLR(C=sent["tfidf_lr"]["C"]),
        "nbsvm": NBSVM(C=sent["nbsvm"]["C"]),
        "vectors_lr": VectorLR(C=sent["vectors_lr"]["C"]),
    }
    res = {}
    for name, m in models.items():
        m.fit(tr.text.tolist(), tr.label.to_numpy())
        res[name] = {}
        for dname, d in sets.items():
            p = m.predict_proba(d.text.tolist())[:, list(m.classes_).index("positive")]
            y = (d.label == "positive").to_numpy().astype(int)
            # threshold 0.5, except VADER-rule which uses compound >= 0.05
            thr = 0.525 if name == "vader_rule" else 0.5
            acc = bootstrap_ci(y, (p >= thr).astype(int), accuracy_score)
            res[name][dname] = {"accuracy": acc, "auroc": float(roc_auc_score(y, p))}
        print(name.ljust(11), "  ".join(f"{k[:8]} {v['accuracy'][0]:.3f}/{v['auroc']:.3f}"
                                        for k, v in res[name].items()))
    # how much of each domain's vocabulary the clothing model has seen
    vocab = set(models["tfidf_lr"].vec_.vocabulary_)
    cover = {}
    for dname, d in sets.items():
        toks = [w for t in d.text for w in t.lower().split()]
        cover[dname] = float(np.mean([w.strip(".,!?\"'()") in vocab for w in toks]))
    OUT.write_text(json.dumps({"results": res, "token_coverage_of_clothing_vocab": cover}, indent=2))
    print("coverage", {k: round(v, 3) for k, v in cover.items()})


if __name__ == "__main__":
    main()
