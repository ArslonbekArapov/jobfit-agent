"""FastAPI service: JSON API plus a one-page web UI.

Run:  uvicorn jobfit.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
from importlib.resources import files
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .agent import analyze, llm_available
from .parsing import MAX_INPUT_CHARS, InputError, parse_cv, parse_job_posting
from .scoring import score_fit, skill_gaps

log = logging.getLogger(__name__)

app = FastAPI(
    title="JobFit Agent",
    version=__version__,
    description="Scores how well a CV fits a job posting, explains the gaps, and drafts grounded application material.",
)


class AnalyzeRequest(BaseModel):
    job_text: str = Field(..., min_length=30, max_length=MAX_INPUT_CHARS, description="Full job posting text")
    cv_text: str = Field(..., min_length=30, max_length=MAX_INPUT_CHARS, description="Full CV / resume text")
    mode: Literal["auto", "offline", "claude"] = "auto"


class ScoreRequest(BaseModel):
    job_text: str = Field(..., min_length=30, max_length=MAX_INPUT_CHARS)
    cv_text: str = Field(..., min_length=30, max_length=MAX_INPUT_CHARS)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "llm_configured": llm_available()}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    """Fast path: fit score and gaps only, no text generation."""
    try:
        job, cv = parse_job_posting(req.job_text), parse_cv(req.cv_text)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    fit = score_fit(job, cv)
    return {"fit": fit.to_dict(), "gaps": skill_gaps(fit), "job": job.to_dict(), "cv": cv.to_dict()}


@app.post("/analyze")
def analyze_endpoint(req: AnalyzeRequest) -> dict:
    """Full agent run: score, gaps, tailored bullets, cover letter, trace."""
    try:
        return analyze(req.job_text, req.cv_text, mode=req.mode)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:  # e.g. mode=claude without an API key
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - last-resort guard
        log.exception("analysis failed")
        raise HTTPException(status_code=500, detail="internal error") from exc


@app.get("/example")
def example() -> dict:
    """A sample job posting and CV, used by the 'Load example' button."""
    static = files("jobfit").joinpath("static")
    return {
        "job_text": static.joinpath("example_job.txt").read_text(encoding="utf-8"),
        "cv_text": static.joinpath("example_cv.txt").read_text(encoding="utf-8"),
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return files("jobfit").joinpath("static/index.html").read_text(encoding="utf-8")
