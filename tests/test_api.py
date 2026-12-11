"""Phase 3: the HTTP API, with a tiny model swapped in for the real one."""

import pytest
from fastapi.testclient import TestClient

from truthlens import api, model


@pytest.fixture
def client(monkeypatch):
    tiny = model.build_pipeline(min_df=1)
    tiny.fit(["shocking secret share now", "officials said on tuesday"] * 3, [1, 0] * 3)
    monkeypatch.setattr(api, "get_model", lambda: tiny)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"ok": True}


def test_score_batch(client):
    r = client.post("/score", json={"texts": ["SHOCKING secret!", "Officials said on Tuesday.", ""]})
    fake, real, _ = r.json()["scores"]
    assert fake > 0.5 > real


def test_score_empty_list(client):
    assert client.post("/score", json={"texts": []}).json() == {"scores": []}


def test_explain(client):
    body = client.post("/explain", json={"text": "SHOCKING secret", "top_k": 3}).json()
    assert body["score"] > 0.5
    assert {p["text"] for p in body["phrases"]} >= {"shocking", "secret"}
    assert body["phrases"][0]["spans"]


def test_rejects_bad_input(client):
    assert client.post("/score", json={"texts": "not a list"}).status_code == 422
    assert client.post("/explain", json={"text": "x", "top_k": 0}).status_code == 422
