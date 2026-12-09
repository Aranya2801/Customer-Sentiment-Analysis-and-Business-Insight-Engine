"""HTTP API.

    uvicorn api.main:app --port 8000
    open http://localhost:8000/docs
"""
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from csa import __version__
from csa.analyzer import Analyzer
from csa.report import to_markdown

app = FastAPI(title="Customer review sentiment and insight API", version=__version__)
MAX_BATCH = 2000


@lru_cache(maxsize=1)
def analyzer():
    return Analyzer()


class Texts(BaseModel):
    texts: list[str] = Field(..., min_length=1, examples=[["Runs small, but the fabric is lovely."]])
    aspects: bool = True


class Review(BaseModel):
    text: str
    group: str | None = None
    rating: float | None = None


class ReportRequest(BaseModel):
    reviews: list[Review] = Field(..., min_length=1)
    title: str = "Review report"
    markdown: bool = False


@app.get("/health")
def health():
    try:
        analyzer()
        return {"status": "ok", "version": __version__}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/predict")
def predict(req: Texts):
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"at most {MAX_BATCH} texts per call")
    an = analyzer()
    out = an.predict(req.texts)
    if req.aspects:
        for row, t in zip(out, req.texts):
            row["aspects"] = an.aspects(t)
    return {"results": out}


@app.post("/report")
def report(req: ReportRequest):
    if len(req.reviews) > MAX_BATCH:
        raise HTTPException(413, f"at most {MAX_BATCH} reviews per call")
    df = pd.DataFrame([r.model_dump() for r in req.reviews])
    has_group = df["group"].notna().any()
    has_rating = df["rating"].notna().any()
    res = analyzer().analyze_frame(df, "text", "group" if has_group else None, "rating" if has_rating else None)
    if req.markdown:
        return {"markdown": to_markdown(res, req.title)}
    return res
