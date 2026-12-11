"""Phase 1: data cleaning and the baseline model, tested on a tiny made-up dataset."""

import json

import pandas as pd
import pytest

from truthlens import data, model, train

FAKE = data.WELFAKE_FAKE_VALUE
REAL = 1 - FAKE


@pytest.fixture
def csv(tmp_path):
    fake = [
        ("SHOCKING: you won't believe what they are hiding", "Insiders say the truth is being covered up. Share before deleted!"),
        ("They don't want you to know this secret", "Sources claim the elites are lying to you. Wake up!"),
        ("BREAKING: miracle cure doctors hate", "This one weird trick is being hidden from you. Share now!"),
    ]
    real = [
        ("Senate passes budget bill", "WASHINGTON (Reuters) - The Senate voted 52-48 on Tuesday to approve the budget, officials said."),
        ("Central bank holds interest rates", "LONDON (Reuters) - The bank kept rates unchanged on Thursday, according to a statement."),
        ("City council approves transit plan", "The council voted on Monday to fund the project, a spokesperson said in a statement."),
    ]
    rows = []
    for i in range(5):  # repeat with a suffix so rows aren't exact duplicates
        rows += [{"title": f"{t} ({i})", "text": f"{b} ({i})", "label": FAKE} for t, b in fake]
        rows += [{"title": f"{t} ({i})", "text": f"{b} ({i})", "label": REAL} for t, b in real]
    rows += [rows[0], {"title": None, "text": None, "label": REAL}]  # a duplicate and an empty row
    path = tmp_path / "welfake.csv"
    pd.DataFrame(rows).to_csv(path)
    return path


def test_clean_text_strips_dateline_and_whitespace():
    assert data.clean_text("WASHINGTON (Reuters) - The  Senate\nvoted.") == "The Senate voted."
    assert data.clean_text("No dateline here.") == "No dateline here."
    assert data.clean_title("Fire Guts Church - The New York Times") == "Fire Guts Church"


def test_clean_text_strips_boilerplate():
    raw = ("Big news in 2016. Follow him on Twitter @someone "
           "See https://t.co/abc pic.twitter.com/xyz Featured image via Getty Images")
    assert data.clean_text(raw) == "Big news in . See"


def test_load_maps_labels_and_drops_dupes_and_empties(csv):
    df = data.load_welfake(csv)
    assert list(df.columns) == ["title", "text", "label"]
    assert len(df) == 30
    assert df["label"].sum() == 15
    assert not df["text"].str.contains("Reuters").any()
    assert df.loc[df["text"].str.startswith("SHOCKING"), "label"].eq(1).all()


def test_load_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"headline": ["x"]}).to_csv(path)
    with pytest.raises(ValueError, match="missing columns"):
        data.load_welfake(path)


def test_split_keeps_article_and_headline_together(csv):
    df = data.load_welfake(csv)
    train_df, test_df = data.split(df)
    assert not set(train_df["title"]) & set(test_df["title"])
    rows = data.training_rows(train_df)
    assert len(rows) == len(train_df) * 2  # every article plus its headline
    assert set(train_df["title"]) <= set(rows["text"])


def test_headlines_excludes_titles_seen_in_training(csv):
    df = data.load_welfake(csv)
    seen = set(df["title"].head(4))
    assert not set(data.headlines(df, exclude=seen)["text"]) & seen


def test_train_end_to_end(csv, tmp_path):
    out = tmp_path / "m.joblib"
    metrics = train.run(str(csv), str(out))

    assert metrics["test"]["articles"]["accuracy"] >= 0.8
    assert metrics["test"]["headlines"]["rows"] > 0
    saved = json.loads(out.with_suffix(".metrics.json").read_text())
    assert saved["test"] == metrics["test"]

    m = model.load(out)
    fake_score, real_score = model.score(m, [
        "SHOCKING secret they are hiding, share before deleted!",
        "The council voted on Tuesday, officials said in a statement.",
    ])
    assert fake_score > 0.5 > real_score
