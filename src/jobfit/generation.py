"""Offline (no-LLM) content generation and a grounding check.

Design rule: the tool must **never invent experience**. The offline generator
therefore only *selects and re-orders* bullet points that already exist in the
CV, and builds a cover letter from facts found in the CV. The grounding check
is applied to every generated text, including text written by an LLM.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .parsing import CV, JobPosting
from .scoring import FitResult
from .skills import extract_skills, priority, skill_category


def rank_bullets(job: JobPosting, cv: CV, top_k: int = 5) -> list[dict]:
    """Rank existing CV bullets by relevance to the job.

    relevance = 0.6 * TF-IDF similarity to the posting + 0.4 * share of the
    job's skills the bullet mentions. Returns the top ``top_k`` bullets with
    the job skills each one demonstrates.
    """
    if not cv.bullets:
        return []
    job_skills = job.required_skills | job.preferred_skills

    def skill_weight(skill: str) -> float:
        weight = 1.0 if skill in job.required_skills else 0.5
        if skill_category(skill) in {"practice", "soft"}:
            weight *= 0.5  # git/testing matter, but should not outrank core ML work
        return weight

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform([job.raw_text, *cv.bullets])
        sims = cosine_similarity(matrix[0], matrix[1:])[0]
    except ValueError:
        sims = [0.0] * len(cv.bullets)

    ranked = []
    for bullet, sim in zip(cv.bullets, sims, strict=True):
        shown = sorted(extract_skills(bullet) & job_skills)
        skill_share = sum(skill_weight(s) for s in shown) / 3  # three strong skills = full marks
        relevance = 0.6 * float(sim) + 0.4 * min(1.0, skill_share)
        ranked.append({"bullet": bullet, "relevance": round(relevance, 3), "job_skills_shown": shown})
    ranked.sort(key=lambda b: b["relevance"], reverse=True)
    return ranked[: max(1, top_k)]


def _join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


_DISPLAY = {
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "fastapi": "FastAPI",
    "nlp": "NLP",
    "llm": "LLMs",
    "rag": "RAG",
    "sql": "SQL",
    "aws": "AWS",
    "gcp": "GCP",
    "ci/cd": "CI/CD",
    "mlflow": "MLflow",
    "opencv": "OpenCV",
    "hugging face": "Hugging Face",
    "rest api": "REST APIs",
    "html/css": "HTML/CSS",
    "ios": "iOS",
    "c++": "C++",
    "c#": "C#",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "node.js": "Node.js",
    "onnx": "ONNX",
    "ai agents": "AI agents",
    "numpy": "NumPy",
    "xgboost": "XGBoost",
    "dbt": "dbt",
    "github": "GitHub",
    "graphql": "GraphQL",
    "mongodb": "MongoDB",
    "etl": "ETL",
    "go": "Go",
    "r": "R",
}


def display(skill: str) -> str:
    if skill in _DISPLAY:
        return _DISPLAY[skill]
    # Multi-word concepts read naturally in lower case ("machine learning").
    return skill if (" " in skill or "-" in skill) else skill.capitalize()


def template_cover_letter(
    job: JobPosting, cv: CV, fit: FitResult, bullets: list[dict], tone: str = "professional"
) -> str:
    """Write a short cover letter from facts in the CV only."""
    core = [s for s in fit.required.matched if skill_category(s) not in {"practice", "soft"}]
    strengths = [display(s) for s in sorted(core, key=priority)[:4]]
    learning = [display(s) for s in (fit.required.missing + list(fit.required.related))[:2]]
    company = job.company or "your team"
    opener = "Dear Hiring Team," if tone != "friendly" else "Hello,"

    paragraphs = [opener]
    intro = f"I am applying for the {job.title} position at {company}."
    if strengths:
        intro += f" My experience with {_join(strengths)} matches the core requirements of the role."
    paragraphs.append(intro)

    if bullets:
        evidence = [b["bullet"].rstrip(".") for b in bullets[:2]]
        body = "Relevant work from my background includes: " + "; ".join(evidence) + "."
        paragraphs.append(body)

    if learning:
        paragraphs.append(
            f"I have not yet used {_join(learning)} in a professional setting, and I am actively building "
            "projects to close that gap."
        )
    paragraphs.append("Thank you for your time. I would welcome the chance to discuss how I can contribute.")
    paragraphs.append(f"Sincerely,\n{cv.name}")
    return "\n\n".join(paragraphs)


def grounding_check(text: str, cv: CV, job: JobPosting | None = None) -> dict:
    """Find skills that the text *claims* but the CV does not support.

    A skill mentioned only in a sentence that admits a gap ("I have not yet
    used X") is not a claim. Skills from the job posting that appear in such
    gap sentences are fine.
    """
    if job is not None and job.title:
        # Naming the job title ("applying for the ML Engineer role") is not a claim.
        text = text.replace(job.title, " ")
    unsupported: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if re.search(
            r"\b(not yet|haven'?t|have not|eager to learn|learning|plan to|would like to learn|close that gap)\b",
            sentence,
            re.IGNORECASE,
        ):
            continue
        unsupported |= extract_skills(sentence) - cv.skills
    return {"grounded": not unsupported, "unsupported_skills": sorted(unsupported)}
