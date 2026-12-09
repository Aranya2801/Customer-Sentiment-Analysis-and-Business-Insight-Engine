"""BiGRU with additive attention, word embeddings initialised from spaCy's
en_core_web_md vectors. Small enough to train on a laptop CPU in a few
minutes, which was the constraint for this project.

The attention weights are returned by `explain()` and used in the error
analysis to see which words the model looked at.
"""
import re
import time
from collections import Counter

import numpy as np
import torch
from torch import nn

from .text import normalize

_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")
PAD, UNK = 0, 1


def tokenize(text):
    return _TOK.findall(normalize(text).lower())


class _Net(nn.Module):
    def __init__(self, emb, n_classes, hidden=96, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=False, padding_idx=PAD)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(emb.shape[1], hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        mask = x != PAD
        h, _ = self.gru(self.drop(self.emb(x)))
        a = self.att(torch.tanh(h)).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(a, dim=1)
        ctx = (w.unsqueeze(-1) * h).sum(1)
        return self.out(self.drop(ctx)), w


class BiGRUClassifier:
    name = "bigru_att"

    def __init__(self, max_len=160, epochs=6, batch_size=64, lr=2e-3, min_count=2,
                 seed=13, patience=2, verbose=True):
        self.max_len = max_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.min_count = min_count
        self.seed = seed
        self.patience = patience
        self.verbose = verbose

    def _encode(self, texts):
        X = np.zeros((len(texts), self.max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.vocab_.get(w, UNK) for w in tokenize(t)][: self.max_len]
            X[i, : len(ids)] = ids
        return torch.from_numpy(X)

    def _build_vocab(self, texts):
        import spacy
        counts = Counter(w for t in texts for w in tokenize(t))
        words = [w for w, c in counts.most_common() if c >= self.min_count]
        self.vocab_ = {w: i + 2 for i, w in enumerate(words)}
        vectors = spacy.load("en_core_web_md", exclude=["parser", "ner", "tagger", "lemmatizer",
                                                        "attribute_ruler", "senter"]).vocab
        rng = np.random.default_rng(self.seed)
        emb = rng.normal(0, 0.1, (len(self.vocab_) + 2, 300)).astype(np.float32)
        emb[PAD] = 0
        hits = 0
        for w, i in self.vocab_.items():
            lex = vectors[w]
            if lex.has_vector:
                emb[i] = lex.vector / 6.0  # md vectors have norm ~6, keep the scale near init
                hits += 1
        self.coverage_ = hits / max(1, len(self.vocab_))
        return emb

    def fit(self, texts, y, val_texts=None, val_y=None):
        torch.manual_seed(self.seed)
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y)))
        cidx = {c: i for i, c in enumerate(self.classes_)}
        emb = self._build_vocab(texts)
        self.net_ = _Net(emb, len(self.classes_))
        X = self._encode(texts)
        Y = torch.tensor([cidx[v] for v in y])
        freq = np.bincount(Y.numpy(), minlength=len(self.classes_))
        weight = torch.tensor(len(Y) / (len(freq) * np.maximum(freq, 1)), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = -1.0, None, 0
        self.history_ = []
        for ep in range(self.epochs):
            self.net_.train()
            t0, total = time.time(), 0.0
            perm = torch.randperm(len(X), generator=g)
            for b in range(0, len(X), self.batch_size):
                idx = perm[b: b + self.batch_size]
                xb = X[idx]
                xb = xb[:, : max(1, int((xb != PAD).sum(1).max()))]
                logits, _ = self.net_(xb)
                loss = loss_fn(logits, Y[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 5.0)
                opt.step()
                total += loss.item() * len(idx)
            row = {"epoch": ep + 1, "train_loss": total / len(X), "secs": time.time() - t0}
            if val_texts is not None:
                from sklearn.metrics import f1_score
                pred = self.predict(val_texts)
                row["val_macro_f1"] = f1_score(val_y, pred, average="macro")
                if row["val_macro_f1"] > best:
                    best, bad = row["val_macro_f1"], 0
                    best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
                else:
                    bad += 1
            self.history_.append(row)
            if self.verbose:
                print("   ", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
            if bad >= self.patience:
                break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=256):
        self.net_.eval()
        X = self._encode(list(texts))
        out = []
        for b in range(0, len(X), batch_size):
            xb = X[b: b + batch_size]
            xb = xb[:, : max(1, int((xb != PAD).sum(1).max()))]
            logits, _ = self.net_(xb)
            out.append(torch.softmax(logits, -1).numpy())
        return np.vstack(out)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]

    @torch.no_grad()
    def explain(self, text):
        """(token, attention weight) pairs for one text."""
        self.net_.eval()
        toks = tokenize(text)[: self.max_len]
        x = self._encode([text])[:, : max(1, len(toks))]
        _, w = self.net_(x)
        return list(zip(toks, w[0, : len(toks)].tolist()))
