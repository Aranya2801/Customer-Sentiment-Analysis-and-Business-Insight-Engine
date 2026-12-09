"""Review-level sentiment classifiers.

All of them follow the sklearn shape: fit(texts, labels), predict_proba(texts)
with columns in `classes_` order. The neural model lives in neural.py so that
importing this module doesn't pull in torch.
"""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .text import normalize


def _clean(texts):
    return [normalize(t) for t in texts]


class VaderRule:
    """VADER with the thresholds from Hutto & Gilbert (2014): compound >= 0.05
    positive, <= -0.05 negative, neutral in between. No training at all.
    """
    name = "vader_rule"

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self._sia = SentimentIntensityAnalyzer()
        self.classes_ = None

    def scores(self, texts):
        return np.array([[s["neg"], s["neu"], s["pos"], s["compound"]]
                         for s in map(self._sia.polarity_scores, _clean(texts))])

    def fit(self, texts, y):
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict_proba(self, texts):
        c = self.scores(texts)[:, 3]
        # Not a real probability. Map compound to a one-hot-ish score so the
        # same metric code works; AUROC uses the compound directly anyway.
        p = np.zeros((len(c), len(self.classes_)))
        idx = {k: i for i, k in enumerate(self.classes_)}
        pos = (c + 1) / 2
        if "neutral" in idx:
            lab = np.where(c >= 0.05, "positive", np.where(c <= -0.05, "negative", "neutral"))
            for i, l in enumerate(lab):
                p[i, idx[l]] = 1.0
        else:
            p[:, idx["positive"]] = pos
            p[:, idx["negative"]] = 1 - pos
        return p

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]


class VaderLR(VaderRule):
    """VADER's four scores fed to a logistic regression fitted on the training
    split. Same lexicon, but the decision boundary is learned for the domain.
    """
    name = "vader_lr"

    def fit(self, texts, y):
        X = self.scores(texts)
        self._lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
        self.classes_ = self._lr.classes_
        return self

    def predict_proba(self, texts):
        return self._lr.predict_proba(self.scores(texts))


class TfidfLR:
    """Word 1-2 gram TF-IDF + logistic regression. The workhorse baseline."""
    name = "tfidf_lr"

    def __init__(self, C=4.0, class_weight="balanced"):
        self.C = C
        self.class_weight = class_weight

    def _vec(self):
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w[\w']*\b")

    def fit(self, texts, y):
        self.vec_ = self._vec()
        X = self.vec_.fit_transform(_clean(texts))
        self.clf_ = LogisticRegression(C=self.C, max_iter=3000, class_weight=self.class_weight)
        self.clf_.fit(X, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, texts):
        return self.clf_.predict_proba(self.vec_.transform(_clean(texts)))

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]

    def top_features(self, label, k=20):
        names = self.vec_.get_feature_names_out()
        coef = self.clf_.coef_
        if coef.shape[0] == 1:
            row = coef[0] if label == self.classes_[1] else -coef[0]
        else:
            row = coef[list(self.classes_).index(label)]
        order = np.argsort(row)[::-1][:k]
        return [(names[i], float(row[i])) for i in order]


class NBSVM:
    """NB-weighted logistic regression (Wang & Manning, 2012), one-vs-rest.

    Binarized uni+bigram counts are scaled by the log-count ratio of each
    class before the linear model. It tends to beat plain TF-IDF on longer
    reviews.
    """
    name = "nbsvm"

    def __init__(self, C=1.0, alpha=1.0):
        self.C = C
        self.alpha = alpha

    def fit(self, texts, y):
        y = np.asarray(y)
        self.vec_ = CountVectorizer(ngram_range=(1, 2), min_df=2, binary=True,
                                    token_pattern=r"(?u)\b\w[\w']*\b")
        X = self.vec_.fit_transform(_clean(texts)).tocsr()
        self.classes_ = np.array(sorted(set(y)))
        self.r_, self.clfs_ = [], []
        for c in self.classes_:
            pos = (y == c)
            p = self.alpha + X[pos].sum(0)
            q = self.alpha + X[~pos].sum(0)
            r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
            Xr = X.multiply(r).tocsr()
            clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
            clf.fit(Xr, pos.astype(int))
            self.r_.append(r)
            self.clfs_.append(clf)
        return self

    def predict_proba(self, texts):
        X = self.vec_.transform(_clean(texts)).tocsr()
        s = np.column_stack([clf.decision_function(X.multiply(r).tocsr())
                             for r, clf in zip(self.r_, self.clfs_)])
        if len(self.classes_) == 2:
            # two one-vs-rest models are mirror images, use the positive one
            z = (s[:, 1] - s[:, 0]) / 2
            p1 = 1 / (1 + np.exp(-z))
            return np.column_stack([1 - p1, p1])
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]


_NLP = None


def spacy_vectors(texts):
    """Mean of en_core_web_md word vectors (GloVe-style, 300-d), stopwords kept
    because "not" and "too" carry sentiment in reviews."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_md", exclude=["parser", "ner", "lemmatizer",
                                                      "attribute_ruler", "tagger", "senter"])
    texts = _clean(texts)
    todo = [t for t in dict.fromkeys(texts) if t not in _VEC_CACHE]
    for t, doc in zip(todo, _NLP.tokenizer.pipe(todo, batch_size=256)):
        vecs = [tok.vector for tok in doc if tok.has_vector and not tok.is_punct]
        _VEC_CACHE[t] = np.mean(vecs, 0) if vecs else np.zeros(300, dtype=np.float32)
    return np.vstack([_VEC_CACHE[t] for t in texts]).astype(np.float32)


_VEC_CACHE = {}  # the C grid search would otherwise re-embed the same reviews 4 times


class VectorLR:
    """Averaged pretrained word vectors + logistic regression. Word order is
    lost, so "not good" and "good, not" look the same."""
    name = "vectors_lr"

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, texts, y):
        X = spacy_vectors(texts)
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        self.clf_.fit(self.scaler_.transform(X), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, texts):
        return self.clf_.predict_proba(self.scaler_.transform(spacy_vectors(texts)))

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]


REGISTRY = {
    "vader_rule": VaderRule,
    "vader_lr": VaderLR,
    "tfidf_lr": TfidfLR,
    "nbsvm": NBSVM,
    "vectors_lr": VectorLR,
}
