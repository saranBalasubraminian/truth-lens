"""Load and clean the WELFake dataset into (text, label) rows.

Output label: 1 = misleading-style (fake), 0 = reliable-style (real).
"""

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# WELFake's raw label value that means "fake". Kaggle's description says 0, but the
# data says 1: "(Reuters)" appears in 61% of label-0 articles and none of label-1.
WELFAKE_FAKE_VALUE = 1

# Real articles often start with a wire-service dateline like
# "WASHINGTON (Reuters) - ". That's a source tag, not writing style, and the model
# would learn "Reuters = real" from it, so remove it.
_DATELINE = re.compile(r"^[^()]{0,80}\((?:Reuters|AP)\)\s*[-–—]\s*")


# Many real headlines end with the outlet's name. Also a source tag, not style.
_OUTLET_SUFFIX = re.compile(r"\s+-\s+(?:The New York Times|Breitbart)\s*$")


def clean_title(title: str) -> str:
    return clean_text(_OUTLET_SUFFIX.sub("", title))


# Page leftovers that identify the source site or the date rather than the writing.
# Found by checking the first model's top words ("featured image", "getty images",
# "https co", "follow him", "2016"...).
_BOILERPLATE = [
    re.compile(r"https?://\S+|\b\S+\.(?:com|co|org|net)/\S*|pic\.twitter\.com\S*"),
    re.compile(r"(?i)\b(?:featured image|image via|photo via|image credit|photo credit)\b[^\n]{0,80}"),
    re.compile(r"(?i)\bfollow (?:him|her|them|us) on twitter\b(?:\s+at\b)?"),
    re.compile(r"(?i)\b(?:getty images|reuters|breitbart(?: news)?|the new york times)\b"),
    re.compile(r"(?i)\bhttps?\s*:|\bpic\s*\.?\s*twitter\s*\.?\s*com\S*"),  # broken/spaced links
    re.compile(r"@\w+"),
    re.compile(r"\b(?:19|20)\d{2}\b"),  # years: 2016 vs 2017 tells you the source, not the style
]


def clean_text(text: str) -> str:
    text = _DATELINE.sub("", text)
    for pattern in _BOILERPLATE:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_welfake(path: str | Path) -> pd.DataFrame:
    """Return a DataFrame with columns `title`, `text` (title + body) and `label`, deduplicated."""
    df = pd.read_csv(path)
    missing = {"title", "text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    title = df["title"].fillna("").astype(str).map(clean_title)
    body = df["text"].fillna("").astype(str).map(clean_text)
    out = pd.DataFrame({
        "title": title,
        "text": (title + ". " + body).str.strip(". "),
        "label": (df["label"] == WELFAKE_FAKE_VALUE).astype(int),
    })

    out = out[out["text"].str.len() > 0]
    # WELFake merges several datasets and has many duplicates. Drop them before
    # splitting so the same article can't end up in both train and test.
    out = out.drop_duplicates(subset="text").reset_index(drop=True)
    return out


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Split by article, so an article and its own headline land on the same side."""
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df["label"])


def headlines(df: pd.DataFrame, exclude: set[str] = frozenset()) -> pd.DataFrame:
    """Headline-only rows (`text` = title), deduplicated, minus any titles in `exclude`.

    The extension scores headlines on their own. A model that only ever saw full
    articles learns "no 'said', no 'on Tuesday' = fake", and short real headlines
    have neither, so it also needs to see headlines by themselves.
    """
    h = df.loc[df["title"].str.len() > 0, ["title", "label"]].rename(columns={"title": "text"})
    h = h.drop_duplicates(subset="text")
    return h[~h["text"].isin(exclude)]


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Full articles plus their headlines on their own."""
    return pd.concat([df[["text", "label"]], headlines(df)], ignore_index=True)
