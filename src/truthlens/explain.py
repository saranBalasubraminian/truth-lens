"""Phase 2: which phrases pushed the score up or down, and where they are in the text.

For a linear model this is exact, not an approximation: each phrase's push on the
score is (its TF-IDF value in this text) x (the weight the model learned for it).

    python -m truthlens.explain "SHOCKING: you won't believe what they found"
"""

import argparse
import html
import re

from sklearn.pipeline import Pipeline

from truthlens import model as model_mod
from truthlens.data import clean_text


def explain(model: Pipeline, text: str, top_k: int = 10) -> dict:
    """Score `text` and return its most influential phrases.

    Each phrase has `weight` (> 0 pushes toward misleading, < 0 toward reliable) and
    `spans`: (start, end) character positions in the original `text`.
    """
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    row = tfidf.transform([clean_text(text)])
    vocab = tfidf.get_feature_names_out()
    coef = clf.coef_[0]

    contribs = [(vocab[i], v * coef[i]) for i, v in zip(row.indices, row.data)]
    contribs.sort(key=lambda c: abs(c[1]), reverse=True)

    phrases = []
    for term, weight in contribs[:top_k]:
        spans = [m.span() for m in _term_regex(term).finditer(text)]
        phrases.append({"text": term, "weight": round(float(weight), 4), "spans": spans})

    return {"score": model_mod.score(model, [text])[0], "phrases": phrases}


def _term_regex(term: str) -> re.Pattern:
    # The vectorizer lowercases and splits on non-word characters, so "share now"
    # can appear in the text as "Share, NOW".
    words = [re.escape(w) for w in term.split()]
    return re.compile(r"\b" + r"\W+".join(words) + r"\b", re.IGNORECASE)


def to_html(text: str, phrases: list[dict]) -> str:
    """Wrap influential phrases in <mark>: red pushes toward misleading, green toward reliable.

    Where phrases overlap (a word and a two-word phrase containing it), the
    stronger one wins.
    """
    strength = [0.0] * len(text)
    for p in phrases:
        for start, end in p["spans"]:
            for i in range(start, end):
                if abs(p["weight"]) > abs(strength[i]):
                    strength[i] = p["weight"]

    top = max((abs(s) for s in strength), default=0) or 1.0
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and strength[j] == strength[i]:
            j += 1
        chunk = html.escape(text[i:j])
        w = strength[i]
        if w:
            color = "220,38,38" if w > 0 else "22,163,74"
            alpha = 0.2 + 0.6 * abs(w) / top
            chunk = f'<mark style="background:rgba({color},{alpha:.2f})" title="{w:+.3f}">{chunk}</mark>'
        out.append(chunk)
        i = j
    return "".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text")
    p.add_argument("--model", default="models/baseline.joblib")
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()

    result = explain(model_mod.load(args.model), args.text, args.top)
    print(f"Misleading-style score: {result['score']:.0%}\n")
    for ph in result["phrases"]:
        direction = "misleading" if ph["weight"] > 0 else "reliable"
        print(f"  {ph['weight']:+.3f}  {ph['text']!r:28} -> {direction}")


if __name__ == "__main__":
    main()
