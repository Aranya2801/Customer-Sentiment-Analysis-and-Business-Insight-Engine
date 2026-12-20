"""Write the shipped TF-IDF model and the clothing aspect lists to JSON so the
demo page (web/) can score reviews in the browser with no server.

    python scripts/export_web_model.py [out_dir]

The page re-implements the same steps: normalize, lowercase, word 1-2 grams,
sublinear tf, idf, L2 norm, multinomial logistic regression. Coefficients are
rounded to 5 decimals; tests/test_web_export.py checks that this moves no
probability by more than 1e-3.
"""
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from csa.analyzer import MODEL_PATH, NEG_T  # noqa: E402
from csa.lexicons import CLOTHING  # noqa: E402

DIGITS = 5


def export(out_dir):
    model = joblib.load(MODEL_PATH)
    vec, clf = model.vec_, model.clf_
    terms = [None] * len(vec.vocabulary_)
    for t, i in vec.vocabulary_.items():
        terms[i] = t
    payload = {
        "classes": [str(c) for c in model.classes_],
        "terms": terms,
        "idf": [round(float(x), DIGITS) for x in vec.idf_],
        "coef": [[round(float(x), DIGITS) for x in row] for row in clf.coef_],
        "intercept": [round(float(x), DIGITS) for x in clf.intercept_],
        "neg_threshold": NEG_T,
        "aspects": CLOTHING,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path


if __name__ == "__main__":
    p = export(sys.argv[1] if len(sys.argv) > 1 else ROOT / "web")
    print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")
