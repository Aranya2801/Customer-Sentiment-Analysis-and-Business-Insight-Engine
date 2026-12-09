"""The piece the API, CLI and dashboard share: one trained TF-IDF model plus
the clothing aspect lists, wrapped so a caller can pass raw text or a CSV.

TF-IDF + LR is the shipped model on purpose. In reports/RESULTS.md it is tied
with NB-SVM and the BiGRU on accuracy, it is the best calibrated of the three,
and it is the fastest, which matters more than 0.007 macro-F1 for a service.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .insights import ASPECTS, aspect_clauses, clause_polarity
from .models import TfidfLR

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "sentiment_tfidf.joblib"
NEG_T = 0.25


def train_default(path=MODEL_PATH, C=None):
    """Fit on the training products only, so test numbers stay valid."""
    import json

    from .data import ROOT, load_clothing_with_splits
    if C is None:
        res = ROOT / "reports" / "sentiment.json"
        C = json.loads(res.read_text())["models"]["tfidf_lr"]["C"] if res.exists() else 4.0
    df = load_clothing_with_splits()
    tr = df[df.split == "train"]
    model = TfidfLR(C=C).fit(tr.text.tolist(), tr.label.to_numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return model


class Analyzer:
    def __init__(self, model=None, path=MODEL_PATH):
        if model is None:
            if not Path(path).exists():
                raise FileNotFoundError(f"{path} not found, run `python -m csa train`")
            model = joblib.load(path)
        self.model = model
        self.classes = list(model.classes_)

    def predict(self, texts):
        P = self.model.predict_proba(list(texts))
        return [{"label": self.classes[i], "probs": dict(zip(self.classes, map(float, p)))}
                for i, p in zip(P.argmax(1), P)]

    def aspects(self, text):
        found = aspect_clauses(text)
        if not found:
            return []
        scores = clause_polarity(self.model, [c for _, c in found])
        out = []
        for (a, c), s in zip(found, scores):
            pol = "negative" if s <= -NEG_T else "positive" if s >= NEG_T else "neutral"
            out.append({"aspect": a, "clause": c, "score": round(float(s), 3), "polarity": pol})
        return out

    def analyze(self, text):
        res = self.predict([text])[0]
        res["aspects"] = self.aspects(text)
        return res

    def analyze_frame(self, df, text_col="text", group_col=None, rating_col=None):
        """Batch analysis behind `python -m csa report` and POST /report."""
        df = df.copy().reset_index(drop=True)
        df[text_col] = df[text_col].fillna("").astype(str)
        df = df[df[text_col].str.strip().str.len() > 0].reset_index(drop=True)
        P = self.model.predict_proba(df[text_col].tolist())
        for i, c in enumerate(self.classes):
            df[f"p_{c}"] = P[:, i]
        df["predicted"] = np.array(self.classes)[P.argmax(1)]

        rows = [(i, a, c) for i, t in enumerate(df[text_col]) for a, c in aspect_clauses(t)]
        long = pd.DataFrame(rows, columns=["row", "aspect", "clause"])
        if len(long):
            long["score"] = clause_polarity(self.model, long.clause.tolist())
        else:
            long["score"] = []
        long["polarity"] = np.select([long.score <= -NEG_T, long.score >= NEG_T], ["negative", "positive"], "neutral")

        n = len(df)
        neg = long[long.polarity == "negative"]
        pos = long[long.polarity == "positive"]
        aspect_rows = []
        for a in ASPECTS:
            n_neg = neg[neg.aspect == a].row.nunique()
            n_pos = pos[pos.aspect == a].row.nunique()
            if n_neg + n_pos == 0:
                continue
            ex = neg[neg.aspect == a].sort_values("score").clause.head(3).tolist()
            aspect_rows.append({"aspect": a, "negative_share": n_neg / n, "positive_share": n_pos / n,
                                "net": (n_pos - n_neg) / max(1, n_pos + n_neg), "examples": ex})
        aspect_rows.sort(key=lambda r: -r["negative_share"])

        out = {"reviews": n,
               "sentiment": df.predicted.value_counts(normalize=True).reindex(self.classes, fill_value=0).to_dict(),
               "aspects": aspect_rows}
        if group_col and group_col in df:
            g = {}
            for key, sub in df.groupby(group_col):
                idx = set(sub.index)
                sneg = neg[neg.row.isin(idx)]
                g[str(key)] = {"reviews": len(sub), "negative_rate": float((sub.predicted == "negative").mean()),
                               "top_complaint": (sneg.aspect.value_counts().index[0] if len(sneg) else None)}
            out["groups"] = g
        if rating_col and rating_col in df:
            r = pd.to_numeric(df[rating_col], errors="coerce")
            flag = ((r >= 4) & (df.p_negative >= 0.6)) | ((r <= 2) & (df.p_positive >= 0.6))
            out["rating_text_mismatch"] = df.loc[flag, [rating_col, text_col, "predicted"]].head(20).to_dict(orient="records")
        return out
