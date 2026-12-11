"""Train and evaluate the baseline.

    python -m truthlens.train
    python -m truthlens.train --data data/raw/WELFake_Dataset.csv --out models/baseline.joblib

Trains on full articles plus their headlines on their own, then reports accuracy
separately for full articles and for headlines (what the extension scores).
"""

import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from truthlens import data, model


def _metrics(y_true, pred) -> dict:
    return {
        "rows": len(y_true),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "f1_misleading": round(f1_score(y_true, pred), 4),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),  # [[TN, FP], [FN, TP]]
    }


def run(data_path: str, out_path: str, min_df: int = 2) -> dict:
    df = data.load_welfake(data_path)
    train_df, test_df = data.split(df)
    train_rows = data.training_rows(train_df)

    pipe = model.build_pipeline(min_df=min_df)
    pipe.fit(train_rows["text"], train_rows["label"])

    # A headline that also appears in training (reposted under another article)
    # would be a free answer, so leave those out of the headline test.
    test_heads = data.headlines(test_df, exclude=set(train_df["title"]))
    results = {}
    for name, part in [("articles", test_df), ("headlines", test_heads)]:
        pred = pipe.predict(part["text"])
        results[name] = _metrics(part["label"], pred)
        print(f"== {name} ==")
        print(classification_report(part["label"], pred, target_names=["reliable", "misleading"]))

    metrics = {"articles_after_dedup": len(df), "train_rows": len(train_rows), "test": results}
    model.save(pipe, out_path)
    Path(out_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {out_path}")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/raw/WELFake_Dataset.csv")
    p.add_argument("--out", default="models/baseline.joblib")
    args = p.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
