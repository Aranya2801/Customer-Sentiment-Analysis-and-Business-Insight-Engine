import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOY = [
    ("Love this dress, fits perfectly and the fabric is soft", "positive"),
    ("Beautiful color and great quality, so happy", "positive"),
    ("Gorgeous, flattering and comfortable", "positive"),
    ("Perfect fit, love it", "positive"),
    ("Runs huge and the material is cheap, returning it", "negative"),
    ("Terrible quality, fell apart after one wash", "negative"),
    ("Awful fit, way too tight, disappointed", "negative"),
    ("Cheap fabric and poor stitching, sending back", "negative"),
    ("It is okay, nothing special, a bit boxy", "neutral"),
    ("Nice color but the fit is just average", "neutral"),
    ("Fine for the price, not great not bad", "neutral"),
    ("Decent but runs a little long", "neutral"),
]


@pytest.fixture(scope="session")
def toy():
    texts, labels = zip(*(TOY * 3))
    return list(texts), list(labels)


@pytest.fixture(scope="session")
def toy_model(toy):
    from csa.models import TfidfLR
    texts, labels = toy
    # min_df=2 needs repeats, which is why `toy` triples the data
    return TfidfLR(C=4.0).fit(texts, labels)
