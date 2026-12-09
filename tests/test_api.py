import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from csa.analyzer import MODEL_PATH, Analyzer


@pytest.fixture
def client(toy_model, monkeypatch):
    an = Analyzer(model=toy_model)
    monkeypatch.setattr(api_main, "analyzer", lambda: an)
    return TestClient(api_main.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_labels_and_aspects(client):
    r = client.post("/predict", json={"texts": ["Terrible cheap fabric, returning it", "Love it, perfect fit"]})
    assert r.status_code == 200
    res = r.json()["results"]
    assert [x["label"] for x in res] == ["negative", "positive"]
    assert any(a["aspect"] == "fabric" for a in res[0]["aspects"])
    assert abs(sum(res[1]["probs"].values()) - 1) < 1e-6


def test_predict_rejects_empty(client):
    assert client.post("/predict", json={"texts": []}).status_code == 422


def test_report_json_and_markdown(client):
    reviews = [{"text": "Cheap fabric, fell apart", "group": "Tops", "rating": 5},
               {"text": "Love the color and the fit", "group": "Dresses", "rating": 5},
               {"text": "Way too tight, awful fit", "group": "Tops", "rating": 1}]
    r = client.post("/report", json={"reviews": reviews}).json()
    assert r["reviews"] == 3 and set(r["groups"]) == {"Tops", "Dresses"}
    md = client.post("/report", json={"reviews": reviews, "markdown": True}).json()["markdown"]
    assert md.startswith("# Review report")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="shipped model not built")
def test_shipped_model_sanity():
    an = Analyzer()
    out = an.predict(["Absolutely love it, fits perfectly", "Cheap, see-through and it ripped on day one"])
    assert [o["label"] for o in out] == ["positive", "negative"]
    asp = {a["aspect"]: a["polarity"] for a in an.aspects("The color is gorgeous but the fabric is see-through")}
    assert asp["color"] == "positive" and asp["fabric"] == "negative"
