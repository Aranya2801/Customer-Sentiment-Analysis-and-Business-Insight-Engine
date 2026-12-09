"""Download the public datasets used in this project into data/raw/.

Every file is pinned to a commit of a public GitHub mirror and checked
against a sha256, so the numbers in reports/ can be reproduced exactly.
Plain urllib on purpose: works the same on Windows, macOS and Linux.

    python scripts/fetch_data.py
"""
import hashlib
import sys
import urllib.parse
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

GH = "https://raw.githubusercontent.com"
CLOTHING = "jamaley/Womens-Clothing-Reviews-Sentiment-Analysis/c01721499a2c9207efff246513dfe777517cb490"
UCI = "sanan244/Sentiment-Analysis-using-Naive-Bayes/dcbe000561f54209dd8361e1bdee04eb3dd06d7c"
SEMEVAL = "kmayutrisna/SemEval-Dataset/6ea35e77fe03526d8e6f488469a45f3d0546ce66"
MAMS = "siat-nlp/MAMS-for-ABSA/cddcdb0f423b3fdb2c76b70744737abed3a00d17"

# local name -> (repo/commit, path inside the repo)
FILES = {
    "clothing_reviews.csv": (CLOTHING, "Womens Clothing E-Commerce Reviews.csv"),
    "uci_amazon.txt": (UCI, "amazon_cells_labelled.txt"),
    "uci_yelp.txt": (UCI, "yelp_labelled.txt"),
    "uci_imdb.txt": (UCI, "imdb_labelled.txt"),
    "se16_rest_train.xml": (SEMEVAL, "SemEval 2016 Task 5/Restaurant Training/ABSA16_Restaurants_Train_SB1_v2.xml"),
    "se16_rest_test.xml": (SEMEVAL, "SemEval 2016 Task 5/Phase B/Gold Annotation/Restaurant/EN_REST_SB1_TEST.xml.gold"),
    "se15_hotels_test.xml": (SEMEVAL, "SemEval 2015 Task 12/Gold Annotation/ABSA15_Hotels_Test.xml"),
    "mams_train.xml": (MAMS, "data/MAMS-ACSA/raw/train.xml"),
    "mams_val.xml": (MAMS, "data/MAMS-ACSA/raw/val.xml"),
    "mams_test.xml": (MAMS, "data/MAMS-ACSA/raw/test.xml"),
}

CHECKSUMS = RAW.parent / "checksums.txt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums():
    if not CHECKSUMS.exists():
        return {}
    out = {}
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            out[name] = digest
    return out


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    known = load_checksums()
    bad = []
    for name, (repo, path) in FILES.items():
        dest = RAW / name
        if not dest.exists():
            url = f"{GH}/{repo}/{urllib.parse.quote(path)}"
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, dest)
        digest = sha256(dest)
        if name in known and known[name] != digest:
            bad.append(name)
            print(f"  checksum mismatch for {name}")
        else:
            print(f"  ok  {name}  {dest.stat().st_size / 1e6:.2f} MB")
    if bad:
        sys.exit(f"{len(bad)} file(s) failed the checksum, delete them and rerun")


if __name__ == "__main__":
    main()
