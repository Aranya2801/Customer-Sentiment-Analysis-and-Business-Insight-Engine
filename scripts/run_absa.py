"""Experiment 2: aspect-category sentiment on SemEval-2016 restaurants and MAMS,
plus a restaurants -> hotels transfer check.

Reference numbers for SemEval-2016 English restaurants (Pontiki et al., 2016,
Table 4): slot 1 F1 baseline 59.93, best constrained 71.49, best overall 73.03;
slot 3 accuracy baseline 76.48, best 88.13.

    python scripts/run_absa.py
"""
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from csa.absa import (ClausePolarity, KeywordDetector, LinearDetector, SentencePolarity,
                      VaderPolarity, micro_f1)
from csa.data import ROOT, explode_opinions, load_mams, load_semeval15_hotels, load_semeval16
from csa.lexicons import MAMS, RESTAURANT_ENTITIES
from csa.metrics import bootstrap_ci

OUT = ROOT / "reports" / "absa.json"


def gold_sets(df):
    return [set(c for c, _ in ops) for ops in df.opinions]


def detection_ci(gold, pred, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    point = micro_f1(gold, pred)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(gold), len(gold))
        stats.append(micro_f1([gold[i] for i in idx], [pred[i] for i in idx])["f1"])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {**point, "f1_ci": [float(lo), float(hi)]}


def mixed_mask(pairs):
    """Pairs whose sentence has more than one polarity across its categories."""
    n_pol = pairs.groupby("sid")["polarity"].transform("nunique")
    return (n_pol > 1).to_numpy()


def eval_polarity(models, tr_pairs, te_pairs, tuple_weights=None):
    y = te_pairs.polarity.to_numpy()
    mixed = mixed_mask(te_pairs)
    out = {"n_pairs": int(len(te_pairs)), "n_mixed_pairs": int(mixed.sum())}
    majority = tr_pairs.polarity.value_counts().idxmax()
    preds = {"majority": np.array([majority] * len(te_pairs))}
    for m in models:
        m.fit(tr_pairs.text.tolist(), tr_pairs.category.tolist(), tr_pairs.polarity.to_numpy())
        preds[m.name] = np.asarray(m.predict(te_pairs.text.tolist(), te_pairs.category.tolist()))
    for name, p in preds.items():
        r = {"accuracy": bootstrap_ci(y, p, accuracy_score),
             "macro_f1": float(f1_score(y, p, average="macro")),
             "accuracy_mixed": float(accuracy_score(y[mixed], p[mixed])) if mixed.any() else None,
             "accuracy_single": float(accuracy_score(y[~mixed], p[~mixed])) if (~mixed).any() else None}
        if tuple_weights is not None:
            # official slot-3 style: every gold tuple counts once
            r["accuracy_tuples"] = float(np.average(y == p, weights=tuple_weights))
        out[name] = r
        print(f"   {name:15s} acc {r['accuracy'][0]:.3f}  mixed {r['accuracy_mixed'] or 0:.3f}  macroF1 {r['macro_f1']:.3f}")
    return out, preds


def tuple_counts(df, pairs):
    counts = {}
    for r in df.itertuples():
        for c, _ in r.opinions:
            counts[(r.sid, c)] = counts.get((r.sid, c), 0) + 1
    return np.array([counts[(s, c)] for s, c in zip(pairs.sid, pairs.category)])


def end_to_end(detector, polarity, te_df):
    """Detect categories, then classify each; score (category, polarity) pairs."""
    pred_sets = detector.predict(te_df.text.tolist())
    rows = [(t, c) for t, s in zip(te_df.text, pred_sets) for c in sorted(s)]
    pols = polarity.predict([r[0] for r in rows], [r[1] for r in rows]) if rows else []
    it = iter(pols)
    pred = [{(c, next(it)) for c in sorted(s)} for s in pred_sets]
    gold = []
    for ops in te_df.opinions:
        d = {}
        for c, p in ops:
            d.setdefault(c, []).append(p)
        # same tie rule as explode_opinions: most frequent, then first seen
        gold.append({(c, max(set(ps), key=lambda p: (ps.count(p), -ps.index(p)))) for c, ps in d.items()})
    return micro_f1(gold, pred)


def semeval():
    print("SemEval-2016 restaurants")
    tr, te = load_semeval16("train"), load_semeval16("test")
    res = {}
    det_kw = KeywordDetector(RESTAURANT_ENTITIES, semeval_attributes=True)
    det_lin = LinearDetector().fit(tr.text.tolist(), gold_sets(tr))
    g = gold_sets(te)
    res["detection"] = {"keyword": detection_ci(g, det_kw.predict(te.text.tolist())),
                        "linear": detection_ci(g, det_lin.predict(te.text.tolist()))}
    for k, v in res["detection"].items():
        print(f"   detection {k:8s} F1 {v['f1']:.3f} P {v['precision']:.3f} R {v['recall']:.3f}")
    # entity-level (coarse) detection is what the business dashboard uses
    trc, tec = load_semeval16("train", coarse=True), load_semeval16("test", coarse=True)
    det_lin_c = LinearDetector().fit(trc.text.tolist(), gold_sets(trc))
    res["detection_entity_level"] = {
        "keyword": detection_ci(gold_sets(tec), KeywordDetector(RESTAURANT_ENTITIES).predict(tec.text.tolist())),
        "linear": detection_ci(gold_sets(tec), det_lin_c.predict(tec.text.tolist()))}

    trp, tep = explode_opinions(tr), explode_opinions(te)
    models = [VaderPolarity(), VaderPolarity(RESTAURANT_ENTITIES), SentencePolarity(),
              ClausePolarity(det_lin)]
    res["polarity"], preds = eval_polarity(models, trp, tep, tuple_counts(te, tep))
    res["end_to_end"] = {"linear+clause_lr": end_to_end(det_lin, models[-1], te),
                         "linear+sentence_lr": end_to_end(det_lin, models[2], te)}
    print("   end-to-end", {k: round(v["f1"], 3) for k, v in res["end_to_end"].items()})
    # examples where the clause model fixes the sentence model on mixed sentences
    mixed = mixed_mask(tep)
    y = tep.polarity.to_numpy()
    fixed = np.flatnonzero(mixed & (preds["clause_lr"] == y) & (preds["sentence_lr"] != y))
    broke = np.flatnonzero(mixed & (preds["clause_lr"] != y) & (preds["sentence_lr"] == y))
    _, foci = models[-1].predict(tep.text.tolist(), tep.category.tolist(), return_focus=True)
    res["examples_fixed"] = [{"text": tep.text.iloc[i], "category": tep.category.iloc[i], "gold": y[i],
                              "sentence_lr": preds["sentence_lr"][i], "focus": foci[i]} for i in fixed[:6]]
    res["examples_broken"] = [{"text": tep.text.iloc[i], "category": tep.category.iloc[i], "gold": y[i],
                               "clause_lr": preds["clause_lr"][i], "focus": foci[i]} for i in broke[:6]]
    res["n_fixed_vs_broken_on_mixed"] = [int(len(fixed)), int(len(broke))]

    print("Hotels (SemEval-2015 test), trained on restaurants only")
    ho = explode_opinions(load_semeval15_hotels())
    hmodels = [VaderPolarity(), SentencePolarity(), ClausePolarity(det_lin)]
    res["hotels_transfer"], _ = eval_polarity(hmodels, trp, ho)
    return res


def mams():
    print("MAMS-ACSA")
    tr = load_mams("train")
    te = load_mams("test")
    res = {}
    det_lin = LinearDetector().fit(tr.text.tolist(), gold_sets(tr))
    g = gold_sets(te)
    res["detection"] = {"keyword": detection_ci(g, KeywordDetector(MAMS).predict(te.text.tolist())),
                        "linear": detection_ci(g, det_lin.predict(te.text.tolist()))}
    for k, v in res["detection"].items():
        print(f"   detection {k:8s} F1 {v['f1']:.3f}")
    trp, tep = explode_opinions(tr), explode_opinions(te)
    # best a model could do if it gave every aspect in a sentence the same label
    best_const = tep.groupby("sid")["polarity"].agg(lambda s: s.value_counts().iloc[0]).sum()
    res["sentence_level_ceiling"] = float(best_const / len(tep))
    print(f"   ceiling for any aspect-blind model: {res['sentence_level_ceiling']:.3f}")
    models = [VaderPolarity(), VaderPolarity(MAMS), SentencePolarity(), ClausePolarity(det_lin)]
    res["polarity"], _ = eval_polarity(models, trp, tep)
    res["end_to_end"] = {"linear+clause_lr": end_to_end(det_lin, models[-1], te)}
    return res


def main():
    out = {"semeval16": semeval(), "mams": mams(),
           "reference_semeval16_en_rest": {"slot1_f1": {"baseline": 59.928, "best_constrained": 71.494,
                                                        "best": 73.031},
                                          "slot3_acc": {"baseline": 76.484, "best": 88.126},
                                          "source": "Pontiki et al. 2016, SemEval-2016 Task 5, Table 4"}}
    OUT.write_text(json.dumps(out, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
