"""Phase 2: explanations, on a tiny model trained in the test."""

import pytest

from truthlens import explain, model

TEXTS = [
    "shocking secret they are hiding share now",
    "you won't believe this shocking trick",
    "officials said the council voted on tuesday",
    "the minister said in a statement on monday",
] * 3
LABELS = [1, 1, 0, 0] * 3


@pytest.fixture(scope="module")
def tiny_model():
    m = model.build_pipeline(min_df=1)
    m.fit(TEXTS, LABELS)
    return m


def test_explain_signs_and_spans(tiny_model):
    text = "SHOCKING news, officials said."
    result = explain.explain(tiny_model, text, top_k=20)
    weights = {p["text"]: p for p in result["phrases"]}

    assert weights["shocking"]["weight"] > 0
    assert weights["said"]["weight"] < 0
    start, end = weights["shocking"]["spans"][0]
    assert text[start:end] == "SHOCKING"
    assert 0 <= result["score"] <= 1


def test_bigram_matches_across_punctuation(tiny_model):
    text = "Share, NOW!"
    result = explain.explain(tiny_model, text, top_k=20)
    share_now = next(p for p in result["phrases"] if p["text"] == "share now")
    assert [text[s:e] for s, e in share_now["spans"]] == ["Share, NOW"]


def test_to_html_marks_and_escapes():
    phrases = [{"text": "bad", "weight": 0.5, "spans": [(0, 3)]},
               {"text": "good", "weight": -0.2, "spans": [(8, 12)]}]
    out = explain.to_html("bad <b> good", phrases)
    assert out.startswith('<mark style="background:rgba(220,38,38,0.80)"')
    assert "&lt;b&gt;" in out
    assert "rgba(22,163,74" in out
