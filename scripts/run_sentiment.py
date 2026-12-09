"""Experiment 1: review-level sentiment on the clothing reviews.

What it does
  * fits every model in csa.models plus the BiGRU on the product-level split,
    tuning C on the validation products
  * reports macro-F1 / accuracy / negative-review AUROC with product-level
    bootstrap CIs, ECE, and CPU latency
  * paired bootstrap of each model against the best one
  * leakage check: same models on a random split
  * learning curve for the cheap models (--only-curve to redo just that)

    python scripts/run_sentiment.py            # everything (~10 min on 2 CPU cores)
    python scripts/run_sentiment.py --no-gru   # skip the neural model
"""
import argparse
import json
import time

import numpy as np
from sklearn.metrics import f1_score

from csa.data import ROOT, load_clothing_with_splits
from csa.metrics import macro_f1, paired_bootstrap, summary
from csa.models import NBSVM, TfidfLR, VaderLR, VaderRule, VectorLR

RUNS = ROOT / "runs" / "sentiment"
OUT = ROOT / "reports" / "sentiment.json"
C_GRID = [0.25, 1.0, 4.0, 16.0]


def tune_and_fit(cls, tr, va, grid=C_GRID):
    """Pick C on validation macro-F1, then refit on train only (val stays clean
    for early stopping elsewhere, and test is never touched)."""
    if grid is None:
        return cls().fit(tr.text.tolist(), tr.label.to_numpy()), None
    scores = {}
    for C in grid:
        m = cls(C=C).fit(tr.text.tolist(), tr.label.to_numpy())
        scores[C] = macro_f1(va.label, m.predict(va.text.tolist()))
    best = max(scores, key=scores.get)
    return cls(C=best).fit(tr.text.tolist(), tr.label.to_numpy()), {str(k): v for k, v in scores.items()}


def latency_ms_per_1k(model, texts, reps=2):
    from csa import models
    texts = list(texts)[:1000]
    best = np.inf
    for _ in range(reps):
        models._VEC_CACHE.clear()  # otherwise the vector model gets timed on a cache hit
        t0 = time.perf_counter()
        model.predict_proba(texts)
        best = min(best, time.perf_counter() - t0)
    return 1000 * best * (1000 / len(texts))


def learning_curve(tr, te, results, targets=(500, 1000, 2000, 4000, 8000), reps=3):
    """Macro-F1 vs number of training reviews. Whole products are added in
    random order until the target count is reached, so the product-level
    separation from the test set still holds."""
    y = te.label.to_numpy()
    counts = tr.groupby("product_id").size()
    curve = {}
    for n in list(targets) + [len(tr)]:
        row = {}
        for rep in range(reps if n < len(tr) else 1):
            order = counts.sample(frac=1.0, random_state=rep)
            keep = order.index[: int(np.searchsorted(order.cumsum().to_numpy(), n)) + 1]
            sub = tr[tr.product_id.isin(keep)]
            for name, cls in [("vader_lr", VaderLR), ("tfidf_lr", TfidfLR), ("nbsvm", NBSVM)]:
                kw = {} if name == "vader_lr" else {"C": results[name]["C"]}
                m = cls(**kw).fit(sub.text.tolist(), sub.label.to_numpy())
                row.setdefault(name, []).append(f1_score(y, m.predict(te.text.tolist()), average="macro"))
            row.setdefault("n_reviews", []).append(len(sub))
        curve[str(n)] = {k: float(np.mean(v)) for k, v in row.items()}
        print("curve", n, {k: round(v, 3) for k, v in curve[str(n)].items()})
    return curve


def main(args):
    RUNS.mkdir(parents=True, exist_ok=True)
    df = load_clothing_with_splits()
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}")
    results, preds = {}, {}

    specs = [("vader_rule", VaderRule, None), ("vader_lr", VaderLR, None),
             ("tfidf_lr", TfidfLR, C_GRID), ("nbsvm", NBSVM, C_GRID),
             ("vectors_lr", VectorLR, C_GRID)]
    for name, cls, grid in specs:
        t0 = time.time()
        model, tuning = tune_and_fit(cls, tr, va, grid)
        fit_s = time.time() - t0
        proba = model.predict_proba(te.text.tolist())
        res = summary(te.label.to_numpy(), proba, model.classes_, groups=te.product_id.to_numpy())
        res.update(fit_seconds=fit_s, ms_per_1k=latency_ms_per_1k(model, te.text),
                   tuning=tuning, C=getattr(model, "C", None))
        results[name], preds[name] = res, proba
        np.savez_compressed(RUNS / f"{name}.npz", proba=proba, classes=model.classes_,
                            review_id=te.review_id.to_numpy())
        print(f"{name:11s} macroF1 {res['macro_f1'][0]:.3f} [{res['macro_f1'][1]:.3f},{res['macro_f1'][2]:.3f}]"
              f"  negAUROC {res['neg_auroc'][0]:.3f}  ECE {res['ece']:.3f}  {res['ms_per_1k']:.0f} ms/1k")

    if not args.no_gru:
        from csa.neural import BiGRUClassifier
        t0 = time.time()
        gru = BiGRUClassifier(epochs=args.gru_epochs)
        gru.fit(tr.text.tolist(), tr.label.to_numpy(), va.text.tolist(), va.label.to_numpy())
        fit_s = time.time() - t0
        proba = gru.predict_proba(te.text.tolist())
        res = summary(te.label.to_numpy(), proba, gru.classes_, groups=te.product_id.to_numpy())
        res.update(fit_seconds=fit_s, ms_per_1k=latency_ms_per_1k(gru, te.text, reps=1),
                   history=gru.history_, vocab=len(gru.vocab_), vector_coverage=gru.coverage_)
        results["bigru_att"], preds["bigru_att"] = res, proba
        np.savez_compressed(RUNS / "bigru_att.npz", proba=proba, classes=gru.classes_,
                            review_id=te.review_id.to_numpy())
        print(f"bigru_att   macroF1 {res['macro_f1'][0]:.3f}  negAUROC {res['neg_auroc'][0]:.3f}  ECE {res['ece']:.3f}")
        # a few attention examples for the error analysis
        results["bigru_att"]["attention_examples"] = [
            {"text": t, "top": sorted(gru.explain(t), key=lambda x: -x[1])[:6]}
            for t in te.text.sample(8, random_state=1)]

    # simple average of the two best sparse models and the GRU, if present
    members = [m for m in ("nbsvm", "tfidf_lr", "bigru_att") if m in preds]
    classes = np.array(["negative", "neutral", "positive"])
    avg = np.mean([preds[m] for m in members], axis=0)
    res = summary(te.label.to_numpy(), avg, classes, groups=te.product_id.to_numpy())
    res["members"] = members
    results["avg_ensemble"], preds["avg_ensemble"] = res, avg
    print(f"ensemble    macroF1 {res['macro_f1'][0]:.3f}")

    # paired comparisons against the best single model
    y = te.label.to_numpy()
    best = max((m for m in results if m != "avg_ensemble"), key=lambda m: results[m]["macro_f1"][0])
    lab = {m: classes[p.argmax(1)] for m, p in preds.items()}
    comps = {m: paired_bootstrap(y, lab[m], lab[best], macro_f1, groups=te.product_id.to_numpy())
             for m in lab if m != best}

    # leakage: random split, same recipe, for the two models that matter
    leak = {}
    rtr, rte = df[df.split_random == "train"], df[df.split_random == "test"]
    for name, cls in [("tfidf_lr", TfidfLR), ("nbsvm", NBSVM)]:
        C = results[name]["C"]
        m = cls(C=C).fit(rtr.text.tolist(), rtr.label.to_numpy())
        r = summary(rte.label.to_numpy(), m.predict_proba(rte.text.tolist()), m.classes_)
        shared = rte.product_id.isin(rtr.product_id).mean()
        leak[name] = {"random_macro_f1": r["macro_f1"], "product_macro_f1": results[name]["macro_f1"],
                      "test_reviews_whose_product_is_in_train": float(shared)}
        print(f"leakage {name}: random {r['macro_f1'][0]:.3f} vs product {results[name]['macro_f1'][0]:.3f}")

    curve = learning_curve(tr, te, results)

    OUT.write_text(json.dumps({"test_size": int(len(te)), "best_single": best, "models": results,
                               "vs_best": comps, "leakage": leak, "learning_curve": curve},
                              indent=2, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gru", action="store_true")
    ap.add_argument("--gru-epochs", type=int, default=6)
    ap.add_argument("--only-curve", action="store_true", help="recompute the learning curve only")
    args = ap.parse_args()
    if args.only_curve:
        df = load_clothing_with_splits()
        saved = json.loads(OUT.read_text())
        saved["learning_curve"] = learning_curve(df[df.split == "train"], df[df.split == "test"], saved["models"])
        OUT.write_text(json.dumps(saved, indent=2, default=float))
    else:
        main(args)
