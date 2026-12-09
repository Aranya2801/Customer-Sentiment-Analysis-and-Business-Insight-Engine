"""Loaders for every dataset in data/raw/ (see scripts/fetch_data.py).

Each loader returns a plain pandas DataFrame so the experiment scripts
don't depend on any of the classes here.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

LABELS3 = ["negative", "neutral", "positive"]


def _need(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run `python scripts/fetch_data.py` first")
    return path


# ---------------------------------------------------------------- clothing

def rating_to_label(r):
    """1-2 stars negative, 3 neutral, 4-5 positive."""
    return np.select([r <= 2, r == 3], ["negative", "neutral"], "positive")


def load_clothing(path=None):
    """Women's E-Commerce Clothing Reviews (23,486 rows, CC0 on Kaggle).

    Title and body are joined because a lot of the sentiment sits in the
    title ("Runs small", "Love it!"). Rows with no text are dropped and
    exact duplicate texts are collapsed to their first occurrence.
    """
    df = pd.read_csv(_need(path or RAW / "clothing_reviews.csv"), index_col=0)
    df = df.rename(columns={
        "Clothing ID": "product_id", "Age": "age", "Title": "title",
        "Review Text": "body", "Rating": "rating", "Recommended IND": "recommended",
        "Positive Feedback Count": "helpful_votes", "Division Name": "division",
        "Department Name": "department", "Class Name": "class_name",
    })
    df = df[df["body"].notna()].copy()
    df["title"] = df["title"].fillna("")
    df["text"] = np.where(df["title"].str.len() > 0,
                          df["title"].str.strip() + ". " + df["body"].str.strip(),
                          df["body"].str.strip())
    df = df.drop_duplicates("body").reset_index(drop=True)
    df["label"] = rating_to_label(df["rating"].to_numpy())
    df["review_id"] = np.arange(len(df))
    for col in ["division", "department", "class_name"]:
        df[col] = df[col].fillna("Unknown")
    return df


def product_split(df, seed=13, test_size=0.2, val_size=0.1):
    """Split by product so no item appears in two splits.

    A random split puts reviews of the same dress in train and test, and
    reviewers of one item repeat the same complaints ("runs small"). The
    leakage experiment in scripts/run_sentiment.py measures how much that
    inflates scores.
    """
    groups = df["product_id"].to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trval, test = next(outer.split(df, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    tr, va = next(inner.split(df.iloc[trval], groups=groups[trval]))
    split = np.empty(len(df), dtype=object)
    split[trval[tr]] = "train"
    split[trval[va]] = "val"
    split[test] = "test"
    return split


def random_split(df, seed=13, test_size=0.2, val_size=0.1):
    rng = np.random.default_rng(seed)
    u = rng.random(len(df))
    return np.where(u < test_size, "test", np.where(u < test_size + val_size, "val", "train"))


def load_clothing_with_splits():
    """Clothing reviews plus the frozen split columns from data/processed/splits.csv."""
    df = load_clothing()
    splits = PROCESSED / "clothing_splits.csv"
    if splits.exists():
        s = pd.read_csv(splits)
        df = df.merge(s, on="review_id", how="left", validate="1:1")
    else:
        df["split"] = product_split(df)
        df["split_random"] = random_split(df)
    return df


# ---------------------------------------------------------------- UCI sentences

def load_uci(domain):
    """Kotzias et al. (2015) labelled sentences: amazon, yelp or imdb, 1000 each."""
    rows = []
    with open(_need(RAW / f"uci_{domain}.txt"), encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n").rstrip()
            if not line:
                continue
            text, _, lab = line.rpartition("\t")
            if lab.strip() in {"0", "1"}:
                rows.append((text.strip(), int(lab)))
    df = pd.DataFrame(rows, columns=["text", "y"])
    df["label"] = np.where(df["y"] == 1, "positive", "negative")
    df["domain"] = domain
    return df


# ---------------------------------------------------------------- aspect data

def _semeval_rows(path, coarse):
    tree = ET.parse(_need(path))
    rows = []
    for sent in tree.iter("sentence"):
        if sent.get("OutOfScope") == "TRUE":
            continue
        text = sent.findtext("text")
        ops = sent.find("Opinions")
        opinions = []
        if ops is not None:
            for op in ops.findall("Opinion"):
                cat = op.get("category")
                if coarse:
                    cat = cat.split("#")[0]
                opinions.append((cat, op.get("polarity")))
        rows.append({"sid": sent.get("id"), "text": text, "opinions": opinions})
    return pd.DataFrame(rows)


def load_semeval16(split, coarse=False):
    """SemEval-2016 Task 5, English restaurants, subtask 1 (sentence level).

    Out-of-scope sentences are dropped, as in the official evaluation.
    `opinions` holds every (category, polarity) tuple; the same category
    can appear twice in one sentence with different targets.
    """
    name = {"train": "se16_rest_train.xml", "test": "se16_rest_test.xml"}[split]
    return _semeval_rows(RAW / name, coarse)


def load_semeval15_hotels(coarse=False):
    """SemEval-2015 hotels test set. There is no hotel training data, so it
    is only used to test transfer from restaurants."""
    return _semeval_rows(RAW / "se15_hotels_test.xml", coarse)


def load_mams(split):
    """MAMS aspect-category data (Jiang et al., 2019).

    Every sentence has at least two aspects with different polarities, so
    a model that just predicts the sentence's overall sentiment cannot do
    well here. That is the point of using it.
    """
    tree = ET.parse(_need(RAW / f"mams_{split}.xml"))
    rows = []
    for i, sent in enumerate(tree.iter("sentence")):
        cats = sent.find("aspectCategories")
        opinions = [(c.get("category"), c.get("polarity")) for c in cats.findall("aspectCategory")]
        rows.append({"sid": f"mams-{split}-{i}", "text": sent.findtext("text"), "opinions": opinions})
    return pd.DataFrame(rows)


def explode_opinions(df):
    """One row per unique (sentence, category) with its polarity.

    If a sentence has the same category twice with different polarities
    (rare, ~1% in SemEval-16), the more frequent polarity wins and ties
    keep the first. This mirrors how most papers score slot 3 per pair.
    """
    rows = []
    for r in df.itertuples():
        seen = {}
        for cat, pol in r.opinions:
            seen.setdefault(cat, []).append(pol)
        for cat, pols in seen.items():
            pol = max(set(pols), key=lambda p: (pols.count(p), -pols.index(p)))
            rows.append({"sid": r.sid, "text": r.text, "category": cat, "polarity": pol})
    return pd.DataFrame(rows)
