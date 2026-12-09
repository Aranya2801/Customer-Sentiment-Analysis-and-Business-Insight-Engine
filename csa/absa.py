"""Aspect-category sentiment.

Two sub-problems, evaluated separately like SemEval does:
  detection  which categories does a sentence talk about (multi-label)
  polarity   given a sentence and one of its categories, pos / neg / neutral

The idea tested in run_absa.py: polarity models that read the whole sentence
can't separate "the food was great but the service was awful". Picking the
clause that the category detector thinks is about that category, and
classifying that clause, should help, and MAMS (mixed-polarity sentences
only) is where it shows.
"""
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from .lexicons import MISC_WORDS, OPTION_WORDS, PRICE_WORDS, RESTAURANT_ENTITIES
from .text import clauses, normalize


def compile_lexicon(lex):
    return {k: re.compile(r"\b(?:" + "|".join(v) + r")\b", re.I) for k, v in lex.items()}


def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


# ------------------------------------------------------------------ detection

class KeywordDetector:
    """Category = any keyword match. For SemEval's ENTITY#ATTRIBUTE labels the
    attribute is guessed from price / options / misc words, else GENERAL for
    RESTAURANT, SERVICE, AMBIENCE, LOCATION and QUALITY for FOOD, DRINKS."""

    def __init__(self, lexicon, semeval_attributes=False, default=None):
        self.pats = compile_lexicon(lexicon)
        self.semeval = semeval_attributes
        self.default = default
        self.price = compile_lexicon({"p": PRICE_WORDS})["p"]
        self.opt = compile_lexicon({"o": OPTION_WORDS})["o"]
        self.misc = compile_lexicon({"m": MISC_WORDS})["m"]

    def fit(self, texts, label_sets):
        return self

    def _attr(self, ent, text):
        if self.price.search(text) and ent in {"FOOD", "DRINKS", "RESTAURANT"}:
            return "PRICES"
        if self.opt.search(text) and ent in {"FOOD", "DRINKS"}:
            return "STYLE_OPTIONS"
        if ent == "RESTAURANT" and self.misc.search(text):
            return "MISCELLANEOUS"
        return "QUALITY" if ent in {"FOOD", "DRINKS"} else "GENERAL"

    def predict(self, texts):
        out = []
        for t in texts:
            hits = {k for k, p in self.pats.items() if p.search(t)}
            if self.semeval:
                hits = {f"{h}#{self._attr(h, t)}" for h in hits}
            if not hits and self.default:
                hits = {self.default}
            out.append(hits)
        return out


def _features(fit_texts=None):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    return word, char


class LinearDetector:
    """One-vs-rest logistic regression on word + char n-gram TF-IDF.

    Each category gets its own decision threshold, chosen by 5-fold
    cross-validation on the training set (no test data involved). Thresholds
    matter a lot for rare categories like DRINKS#PRICES.
    """

    def __init__(self, C=8.0, seed=0):
        self.C = C
        self.seed = seed

    def _X(self, texts, fit=False):
        texts = [normalize(t).lower() for t in texts]
        if fit:
            self.word_, self.char_ = _features()
            return sparse.hstack([self.word_.fit_transform(texts), self.char_.fit_transform(texts)]).tocsr()
        return sparse.hstack([self.word_.transform(texts), self.char_.transform(texts)]).tocsr()

    def _fit_models(self, X, Y):
        models = []
        for j in range(Y.shape[1]):
            if Y[:, j].sum() == 0:
                models.append(None)
                continue
            m = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
            models.append(m.fit(X, Y[:, j]))
        return models

    @staticmethod
    def _scores(models, X):
        return np.column_stack([m.predict_proba(X)[:, 1] if m is not None else np.zeros(X.shape[0])
                                for m in models])

    def fit(self, texts, label_sets):
        self.cats_ = sorted({c for s in label_sets for c in s})
        Y = np.array([[c in s for c in self.cats_] for s in label_sets], dtype=int)
        texts = list(texts)
        # out-of-fold scores for threshold tuning
        oof = np.zeros(Y.shape, dtype=float)
        for tr, va in KFold(5, shuffle=True, random_state=self.seed).split(texts):
            Xtr = self._X([texts[i] for i in tr], fit=True)
            models = self._fit_models(Xtr, Y[tr])
            oof[va] = self._scores(models, self._X([texts[i] for i in va]))
        grid = np.linspace(0.1, 0.9, 33)
        self.thresholds_ = np.array([
            grid[np.argmax([_f1(Y[:, j], oof[:, j] >= t) for t in grid])] for j in range(Y.shape[1])])
        X = self._X(texts, fit=True)
        self.models_ = self._fit_models(X, Y)
        return self

    def scores(self, texts):
        return self._scores(self.models_, self._X(texts))

    def predict(self, texts):
        S = self.scores(texts) >= self.thresholds_
        return [{c for c, on in zip(self.cats_, row) if on} for row in S]


def _f1(y, p):
    tp = int((y & p).sum())
    fp = int((~y.astype(bool) & p).sum())
    fn = int((y.astype(bool) & ~p).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def micro_f1(gold_sets, pred_sets):
    tp = sum(len(g & p) for g, p in zip(gold_sets, pred_sets))
    fp = sum(len(p - g) for g, p in zip(gold_sets, pred_sets))
    fn = sum(len(g - p) for g, p in zip(gold_sets, pred_sets))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


# ------------------------------------------------------------------ polarity

class SentencePolarity:
    """Ignores the aspect: TF-IDF of the whole sentence -> polarity."""
    name = "sentence_lr"

    def __init__(self, C=4.0):
        self.C = C

    def fit(self, texts, cats, y):
        self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X = self.vec_.fit_transform([normalize(t) for t in texts])
        self.clf_ = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(X, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict(self, texts, cats):
        return self.clf_.predict(self.vec_.transform([normalize(t) for t in texts]))


class VaderPolarity:
    """No training. compound of the sentence (or of the matching clauses if a
    lexicon is given) with the standard +-0.05 thresholds."""

    def __init__(self, lexicon=None):
        self.sia = _vader()
        self.pats = compile_lexicon(lexicon) if lexicon else None
        self.name = "vader_clause" if lexicon else "vader_sentence"

    def fit(self, texts, cats, y):
        return self

    def _text_for(self, text, cat):
        if self.pats is None:
            return text
        key = cat.split("#")[0] if cat not in self.pats else cat
        pat = self.pats.get(key)
        hits = [c for c in clauses(text) if pat is not None and pat.search(c)]
        return " ".join(hits) if hits else text

    def predict(self, texts, cats):
        out = []
        for t, c in zip(texts, cats):
            s = self.sia.polarity_scores(self._text_for(normalize(t), c))["compound"]
            out.append("positive" if s >= 0.05 else "negative" if s <= -0.05 else "neutral")
        return np.array(out)


class ClausePolarity:
    """Aspect-aware polarity.

    For each (sentence, category):
      1. split the sentence into clauses (on "but", "however", ";", ...)
      2. score each clause with the category detector, keep a softmax-weighted
         mix of clauses (sharp temperature, so in practice the best clause)
      3. features = TF-IDF(focus text) + TF-IDF(sentence) * 0.5 + category
         one-hot + VADER scores of the focus text
    A detector trained on the same training data provides step 2, so nothing
    outside the training set is used.
    """
    name = "clause_lr"

    def __init__(self, detector, C=4.0, temperature=0.05, sentence_weight=0.5):
        self.detector = detector
        self.C = C
        self.temperature = temperature
        self.sentence_weight = sentence_weight
        self.sia = _vader()

    def focus(self, text, cat):
        parts = clauses(normalize(text))
        if len(parts) <= 1 or cat not in self.detector.cats_:
            return normalize(text)
        j = self.detector.cats_.index(cat)
        s = self.detector.scores(parts)[:, j]
        w = np.exp((s - s.max()) / self.temperature)
        w /= w.sum()
        # keep clauses that carry at least 20% of the weight
        return " ".join(p for p, wi in zip(parts, w) if wi >= 0.2)

    def _X(self, texts, cats, fit=False):
        foci = [self.focus(t, c) for t, c in zip(texts, cats)]
        sents = [normalize(t) for t in texts]
        if fit:
            self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            self.vec_.fit(foci + sents)
            self.cats_ = sorted(set(cats))
        F = self.vec_.transform(foci)
        S = self.vec_.transform(sents) * self.sentence_weight
        onehot = sparse.csr_matrix(np.array([[c == k for k in self.cats_] for c in cats], dtype=float))
        v = np.array([[d["neg"], d["neu"], d["pos"], d["compound"]]
                      for d in map(self.sia.polarity_scores, foci)])
        return sparse.hstack([F, S, onehot, sparse.csr_matrix(v)]).tocsr(), foci

    def fit(self, texts, cats, y):
        X, _ = self._X(texts, cats, fit=True)
        self.clf_ = LogisticRegression(C=self.C, max_iter=4000, class_weight="balanced").fit(X, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict(self, texts, cats, return_focus=False):
        X, foci = self._X(texts, cats)
        pred = self.clf_.predict(X)
        return (pred, foci) if return_focus else pred
