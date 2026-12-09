"""Command line.

    python -m csa train
    python -m csa predict "Love the color but it runs two sizes small"
    python -m csa report reviews.csv --text-col text --group-col department --rating-col rating -o report.md
"""
import argparse
import json
import sys

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="csa")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="fit the shipped TF-IDF model on the training split")
    p = sub.add_parser("predict", help="sentiment and aspects for one or more texts")
    p.add_argument("texts", nargs="+")
    r = sub.add_parser("report", help="markdown report for a CSV of reviews")
    r.add_argument("csv")
    r.add_argument("--text-col", default="text")
    r.add_argument("--group-col")
    r.add_argument("--rating-col")
    r.add_argument("--title", default="Review report")
    r.add_argument("-o", "--out")
    args = ap.parse_args(argv)

    if args.cmd == "train":
        from .analyzer import MODEL_PATH, train_default
        train_default()
        print("saved", MODEL_PATH)
        return

    from .analyzer import Analyzer
    an = Analyzer()
    if args.cmd == "predict":
        for t in args.texts:
            print(json.dumps({"text": t, **an.analyze(t)}, indent=2))
        return

    from .report import to_markdown
    df = pd.read_csv(args.csv)
    if args.text_col not in df:
        sys.exit(f"column {args.text_col!r} not in {list(df.columns)}")
    md = to_markdown(an.analyze_frame(df, args.text_col, args.group_col, args.rating_col), args.title)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print("wrote", args.out)
    else:
        print(md)


if __name__ == "__main__":
    main()
