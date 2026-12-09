import numpy as np
import pandas as pd
import pytest

from csa.absa import ClausePolarity, KeywordDetector, LinearDetector, micro_f1
from csa.data import RAW, explode_opinions, rating_to_label
from csa.insights import aspect_clauses, shrunk_rates
from csa.lexicons import RESTAURANT_ENTITIES
from csa.metrics import bootstrap_ci, ece, macro_f1, onehot, paired_bootstrap
from csa.models import NBSVM, TfidfLR
from csa.text import clauses, sentences


def test_sentences_keep_decimals_and_split_on_punctuation():
    s = sentences("Fits like a 3.5 shoe. Love it!Great price")
    assert s == ["Fits like a 3.5 shoe.", "Love it!", "Great price"]


def test_clauses_split_on_contrast():
    assert clauses("the color is lovely but it runs small") == ["the color is lovely", "it runs small"]
    assert clauses("soft; however, it pills") == ["soft", "it pills"]


def test_rating_to_label():
    assert list(rating_to_label(np.array([1, 2, 3, 4, 5]))) == ["negative", "negative", "neutral",
                                                                "positive", "positive"]


def test_explode_opinions_dedups_category_and_takes_majority():
    df = pd.DataFrame({"sid": ["a"], "text": ["x"],
                       "opinions": [[("FOOD#QUALITY", "positive"), ("FOOD#QUALITY", "negative"),
                                     ("FOOD#QUALITY", "negative"), ("SERVICE#GENERAL", "neutral")]]})
    out = explode_opinions(df).set_index("category").polarity.to_dict()
    assert out == {"FOOD#QUALITY": "negative", "SERVICE#GENERAL": "neutral"}


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.8, y, 1 - y)
    point, lo, hi = bootstrap_ci(y, p, macro_f1, n=200)
    assert lo <= point <= hi


def test_group_bootstrap_is_wider_when_groups_are_correlated():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(20), 30)
    # each group is all right or all wrong
    right = np.repeat(rng.random(20) < 0.7, 30)
    y = rng.integers(0, 2, 600)
    p = np.where(right, y, 1 - y)
    _, lo1, hi1 = bootstrap_ci(y, p, macro_f1, n=300)
    _, lo2, hi2 = bootstrap_ci(y, p, macro_f1, n=300, groups=groups)
    assert (hi2 - lo2) > 2 * (hi1 - lo1)


def test_paired_bootstrap_of_identical_predictions_is_zero():
    y = np.array([0, 1, 1, 0, 1] * 20)
    r = paired_bootstrap(y, y, y, macro_f1, n=50)
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0


def test_ece_zero_for_perfect_confident_predictions():
    y = ["a", "b", "a"]
    assert ece(onehot(y, ["a", "b"]), onehot(y, ["a", "b"])) == 0


@pytest.mark.parametrize("cls", [TfidfLR, NBSVM])
def test_linear_models_fit_and_return_probabilities(cls, toy):
    texts, labels = toy
    m = cls(C=4.0).fit(texts, labels)
    P = m.predict_proba(["terrible cheap fabric", "love it, perfect fit"])
    assert P.shape == (2, 3)
    np.testing.assert_allclose(P.sum(1), 1, atol=1e-6)
    assert list(m.predict(["terrible cheap fabric, returning"])) == ["negative"]


def test_micro_f1():
    gold = [{"A", "B"}, {"C"}]
    pred = [{"A"}, {"C", "D"}]
    r = micro_f1(gold, pred)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)


def test_keyword_detector_semeval_attributes():
    det = KeywordDetector(RESTAURANT_ENTITIES, semeval_attributes=True)
    (out,) = det.predict(["The sushi was way too expensive"])
    assert "FOOD#PRICES" in out


def _toy_absa():
    texts = ["the food was great", "the food was awful", "service was slow and rude",
             "our waiter was friendly", "great food", "terrible service"] * 4
    cats = [{"FOOD"}, {"FOOD"}, {"SERVICE"}, {"SERVICE"}, {"FOOD"}, {"SERVICE"}] * 4
    return texts, cats


def test_linear_detector_learns_toy_categories():
    texts, cats = _toy_absa()
    det = LinearDetector(C=10).fit(texts, cats)
    assert det.predict(["the food here"])[0] == {"FOOD"}


def test_clause_polarity_focuses_on_the_right_clause():
    texts, cats = _toy_absa()
    det = LinearDetector(C=10).fit(texts, cats)
    cp = ClausePolarity(det)
    focus = cp.focus("the food was great but the service was terrible", "SERVICE")
    assert "service" in focus and "food" not in focus


def test_aspect_clauses_on_clothing_text():
    found = aspect_clauses("Love the color but it runs small. Fabric feels cheap.")
    aspects = {a for a, _ in found}
    assert {"color", "fit", "fabric"} <= aspects


def test_shrinkage_ranks_large_evidence_above_tiny_samples():
    post, _ = shrunk_rates([2, 60, 10], [3, 200, 100])
    # 2/3 raw beats 60/200 raw, but after shrinkage 60/200 should be close or ahead
    assert post[0] < 2 / 3
    assert post[1] > post[2]


@pytest.mark.skipif(not (RAW / "clothing_reviews.csv").exists(), reason="data not downloaded")
def test_product_split_has_no_shared_products():
    from csa.data import load_clothing_with_splits
    df = load_clothing_with_splits()
    sets = {s: set(df.loc[df.split == s, "product_id"]) for s in ("train", "val", "test")}
    assert not sets["train"] & sets["test"]
    assert not sets["train"] & sets["val"]
    assert not sets["val"] & sets["test"]
