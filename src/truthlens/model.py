"""Baseline model: TF-IDF features + Logistic Regression."""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline(min_df: int = 2) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),   # single words and two-word phrases
            min_df=min_df,        # ignore terms seen in fewer than min_df documents
            max_df=0.9,           # ignore terms in over 90% of documents
            sublinear_tf=True,
            max_features=200_000,
        )),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def save(model: Pipeline, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: str | Path) -> Pipeline:
    return joblib.load(path)


def score(model: Pipeline, texts: list[str]) -> list[float]:
    """Probability (0..1) that each text is misleading-style."""
    from truthlens.data import clean_text  # same cleaning as training

    return model.predict_proba([clean_text(t) for t in texts])[:, 1].tolist()
