"""Phase 3: HTTP API used by the browser extension.

    uvicorn truthlens.api:app --port 8000

POST /score    {"texts": ["headline 1", "headline 2"]}  -> {"scores": [0.93, 0.04]}
POST /explain  {"text": "headline", "top_k": 8}          -> {"score": 0.93, "phrases": [...]}
GET  /health                                             -> {"ok": true}
"""

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from truthlens import explain as explain_mod
from truthlens import model as model_mod

MODEL_PATH = os.environ.get("TRUTHLENS_MODEL", "models/baseline.joblib")
MAX_CHARS = 20_000  # longer inputs are cut, so one huge page can't stall the server

app = FastAPI(title="Truth Lens", version="0.1.0")


@lru_cache(maxsize=1)
def get_model():
    return model_mod.load(MODEL_PATH)


class ScoreRequest(BaseModel):
    texts: list[str] = Field(..., max_length=500)


class ExplainRequest(BaseModel):
    text: str
    top_k: int = Field(8, ge=1, le=50)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/score")
def score(req: ScoreRequest):
    texts = [t[:MAX_CHARS] for t in req.texts]
    return {"scores": model_mod.score(get_model(), texts) if texts else []}


@app.post("/explain")
def explain(req: ExplainRequest):
    return explain_mod.explain(get_model(), req.text[:MAX_CHARS], req.top_k)
