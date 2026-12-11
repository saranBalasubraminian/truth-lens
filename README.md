# Truth Lens

Estimates how *misleading-styled* a news headline or article is, and highlights the phrases that drove the score.

> It scores writing style (clickbait, sensational wording, vague sourcing), not factual truth. It is not a fact-checker.

## Status
- [x] Phase 0: setup
- [x] Phase 1: baseline classifier (TF-IDF + Logistic Regression): 94.0% accuracy on full articles, 86.0% on headlines alone
- [x] Phase 2: highlight influential words
- [x] Phase 3: API + browser extension

## Setup
```bash
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Data
Download [WELFake](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) and put `WELFake_Dataset.csv` in `data/raw/`. Data files are not committed.

## Train the baseline (Phase 1)
```bash
python -m truthlens.train
```
Trains on full articles **and** their headlines on their own, and reports accuracy for each separately. Headline-only rows matter: a model trained only on full articles learns "no 'said', no 'on Tuesday' = fake", so it flagged every short, ordinary headline. The split is done by article first, so a headline never lands in training while its article is in the test set.

Prints accuracy, F1 and a confusion matrix, and saves `models/baseline.joblib` and `models/baseline.metrics.json`.

Cleaning removes source giveaways before training: wire datelines ("(Reuters) -"), outlet names in headlines, image credits, links, @handles and years. Without this the model learns *which site* wrote an article instead of *how* it's written. Note that WELFake's label 1 means fake (the opposite of its Kaggle description).

## Explain a score (Phase 2)
```bash
python -m truthlens.explain "BREAKING: you won't believe what they found"
streamlit run app/streamlit_app.py
```
Each phrase's influence is exact for this linear model: its TF-IDF value in the text times its learned weight. Red pushes toward misleading, green toward reliable.

## API + Chrome extension (Phase 3)
1. Start the API (keep this terminal open):
   ```bash
   uvicorn truthlens.api:app --port 8000
   ```
   Endpoints: `POST /score` (batch of texts), `POST /explain` (one text, top phrases), `GET /health`. Interactive docs at http://localhost:8000/docs.
2. In Chrome, open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and choose the `extension/` folder.
3. On a news site, click the Truth Lens icon, then **Scan headlines on this page**. Each headline gets a badge (red ≥ 70%, amber 40–70%, green < 40%). Click a badge to see the phrases behind it.

The extension only runs when you click Scan, and only sends headline text to your own machine (`localhost:8000`).

## Known limits
- Learns topics as well as style: e.g. "hillary" and "obama" lean misleading because of what the fake-news sites in WELFake wrote about in 2016.
- Trained on 2016–2017 US political news; other topics and eras will score less reliably. For example "gold" and numbers lean misleading (fake sites of that era pushed gold-investment scams), so Indian gold-price articles score higher than they should.
- Headlines are harder than full articles (86% vs 94%): there's less text to go on.
