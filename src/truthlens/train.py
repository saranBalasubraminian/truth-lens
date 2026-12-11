"""Train and evaluate the baseline.

    python -m truthlens.train
    python -m truthlens.train --data data/raw/WELFake_Dataset.csv --out models/baseline.joblib
"""

import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from truthlens import data, model


def run(data_path: str, out_path: str, min_df: int = 2) -> dict:
    df = data.load_welfake(data_path)
    X_train, X_test, y_train, y_test = data.split(df)

    pipe = model.build_pipeline(min_df=min_df)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    metrics = {
        "rows_after_dedup": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "f1_misleading": round(f1_score(y_test, pred), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
    }

    model.save(pipe, out_path)
    Path(out_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))

    print(classification_report(y_test, pred, target_names=["reliable", "misleading"]))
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
