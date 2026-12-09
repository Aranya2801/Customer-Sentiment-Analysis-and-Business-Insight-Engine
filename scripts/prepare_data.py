"""Freeze the clothing train/val/test split and write dataset stats.

The split file is committed (data/processed/clothing_splits.csv) so every
experiment and every rerun uses the same rows.
"""
import json

import pandas as pd

from csa.data import (PROCESSED, ROOT, explode_opinions, load_clothing, load_mams,
                      load_semeval15_hotels, load_semeval16, load_uci, product_split,
                      random_split)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = load_clothing()
    df["split"] = product_split(df)
    df["split_random"] = random_split(df)
    df[["review_id", "split", "split_random"]].to_csv(PROCESSED / "clothing_splits.csv", index=False)

    stats = {"clothing": {
        "reviews": int(len(df)),
        "products": int(df["product_id"].nunique()),
        "label_counts": df["label"].value_counts().to_dict(),
        "rating_counts": {int(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        "recommended_rate": float(df["recommended"].mean()),
        "rating_vs_recommended": pd.crosstab(df["rating"], df["recommended"]).to_dict(),
        "splits": {s: {"reviews": int((df.split == s).sum()),
                       "products": int(df.loc[df.split == s, "product_id"].nunique())}
                   for s in ["train", "val", "test"]},
        "median_words": float(df["text"].str.split().str.len().median()),
    }}
    stats["uci"] = {d: int(len(load_uci(d))) for d in ["amazon", "yelp", "imdb"]}
    for name, frame in [("semeval16_train", load_semeval16("train")),
                        ("semeval16_test", load_semeval16("test")),
                        ("semeval15_hotels", load_semeval15_hotels()),
                        ("mams_train", load_mams("train")), ("mams_val", load_mams("val")),
                        ("mams_test", load_mams("test"))]:
        pairs = explode_opinions(frame)
        stats[name] = {"sentences": int(len(frame)),
                       "sentences_without_opinion": int((frame.opinions.str.len() == 0).sum()),
                       "category_pairs": int(len(pairs)),
                       "polarity": pairs["polarity"].value_counts().to_dict()}
    out = ROOT / "reports" / "dataset_stats.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
