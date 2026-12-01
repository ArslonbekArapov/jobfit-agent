"""Explainable job-fit scoring.

The fit score is a weighted sum of four signals, each between 0 and 1:

=====================  ======  ===============================================
signal                 weight  meaning
=====================  ======  ===============================================
required_coverage       0.50   share of required skills the CV has
preferred_coverage      0.15   share of nice-to-have skills the CV has
text_similarity         0.20   TF-IDF cosine similarity of the two documents
experience_match        0.15   CV years / required years (capped at 1)
=====================  ======  ===============================================

A related skill (for example TensorFlow when PyTorch is required) earns half
credit. Every number that goes into the score is returned, so a user can see
*why* they got the score, not only the score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .parsing import CV, JobPosting
from .skills import related_skills, skill_category

DEFAULT_WEIGHTS = {
    "required_coverage": 0.50,
    "preferred_coverage": 0.15,
    "text_similarity": 0.20,
    "experience_match": 0.15,
}
RELATED_CREDIT = 0.5
# Raw TF-IDF cosine between a CV and a posting rarely exceeds ~0.4 even for a
# very good match, so we rescale it: 0.4 or more counts as a full 1.0.
SIMILARITY_SATURATION = 0.4

VERDICTS = [(0.75, "strong fit"), (0.55, "good fit"), (0.35, "partial fit"), (0.0, "weak fit")]


@dataclass
class SkillMatch:
    matched: list[str] = field(default_factory=list)
    related: dict[str, str] = field(default_factory=dict)  # wanted skill -> skill the CV has instead
    missing: list[str] = field(default_factory=list)

    def coverage(self, total: int) -> float:
        if total == 0:
            return 1.0
        return (len(self.matched) + RELATED_CREDIT * len(self.related)) / total


@dataclass
class FitResult:
    score: float
    verdict: str
    components: dict[str, float]
    required: SkillMatch
    preferred: SkillMatch
    cv_years: float
    required_years: float | None

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "score_percent": round(100 * self.score),
            "verdict": self.verdict,
            "components": {k: round(v, 3) for k, v in self.components.items()},
            "required_skills": {
                "matched": self.required.matched,
                "related": self.required.related,
                "missing": self.required.missing,
            },
            "preferred_skills": {
                "matched": self.preferred.matched,
                "related": self.preferred.related,
                "missing": self.preferred.missing,
            },
            "cv_years": self.cv_years,
            "required_years": self.required_years,
        }


def match_skills(wanted: set[str], have: set[str]) -> SkillMatch:
    result = SkillMatch()
    for skill in sorted(wanted):
        if skill in have:
            result.matched.append(skill)
            continue
        substitutes = sorted(related_skills(skill) & have)
        if substitutes:
            result.related[skill] = substitutes[0]
        else:
            result.missing.append(skill)
    return result


def text_similarity(a: str, b: str) -> float:
    """TF-IDF cosine similarity of two documents (0..1)."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform([a, b])
    except ValueError:  # both documents only contain stop words
        return 0.0
    return float(cosine_similarity(matrix[0], matrix[1])[0, 0])


def experience_match(cv_years: float, required_years: float | None) -> float:
    if not required_years:
        return 1.0
    return min(1.0, cv_years / required_years)


def verdict_for(score: float) -> str:
    for threshold, label in VERDICTS:
        if score >= threshold:
            return label
    return VERDICTS[-1][1]


def compute_components(job: JobPosting, cv: CV) -> tuple[dict[str, float], SkillMatch, SkillMatch]:
    required = match_skills(job.required_skills, cv.skills)
    preferred = match_skills(job.preferred_skills, cv.skills)
    raw_sim = text_similarity(job.raw_text, cv.raw_text)
    components = {
        "required_coverage": required.coverage(len(job.required_skills)),
        "preferred_coverage": preferred.coverage(len(job.preferred_skills)),
        "text_similarity": min(1.0, raw_sim / SIMILARITY_SATURATION),
        "experience_match": experience_match(cv.years_experience, job.min_years),
    }
    return components, required, preferred


def score_fit(job: JobPosting, cv: CV, weights: dict[str, float] | None = None) -> FitResult:
    weights = weights or DEFAULT_WEIGHTS
    if set(weights) != set(DEFAULT_WEIGHTS):
        raise ValueError(f"weights must have exactly these keys: {sorted(DEFAULT_WEIGHTS)}")
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive number")

    components, required, preferred = compute_components(job, cv)
    score = sum(weights[k] * components[k] for k in weights) / total_weight
    return FitResult(
        score=score,
        verdict=verdict_for(score),
        components=components,
        required=required,
        preferred=preferred,
        cv_years=cv.years_experience,
        required_years=job.min_years,
    )


LEARNING_HINTS = {
    "language": "Build one small project in it and add it to your GitHub.",
    "ml_framework": "Re-implement one of your existing models with it and compare results.",
    "ml_concept": "Do a focused mini-project and write up the evaluation in the README.",
    "data": "Practise on a public dataset and publish a short analysis notebook.",
    "mlops": "Add it to an existing project (e.g. Dockerfile, CI workflow) so it is visible in code.",
    "cloud": "Deploy one project on the provider's free tier and document the steps.",
    "backend": "Wrap one of your models in a small API using it.",
    "frontend": "Build a simple UI for one of your projects with it.",
    "mobile": "Ship a tiny demo app and add screenshots to the README.",
    "practice": "Show it in your repositories (tests, clean commits, CI).",
    "soft": "Mention concrete examples in your cover letter and interviews.",
    "other": "Study the basics and show it in a project.",
}


def skill_gaps(fit: FitResult) -> list[dict]:
    """Turn missing skills into an ordered, actionable learning list."""
    gaps = []
    for skill in fit.required.missing:
        gaps.append({"skill": skill, "importance": "required", "hint": LEARNING_HINTS[skill_category(skill)]})
    for skill, instead in fit.required.related.items():
        gaps.append(
            {
                "skill": skill,
                "importance": "required (partially covered)",
                "hint": f"You know {instead}; learn the differences and mention transferable experience.",
            }
        )
    for skill in fit.preferred.missing:
        gaps.append({"skill": skill, "importance": "nice to have", "hint": LEARNING_HINTS[skill_category(skill)]})
    if fit.required_years and fit.cv_years < fit.required_years:
        gaps.append(
            {
                "skill": "experience",
                "importance": "required",
                "hint": (
                    f"The role asks for {fit.required_years:g}+ years; the CV shows about {fit.cv_years:g}. "
                    "Highlight internships, open-source and substantial projects."
                ),
            }
        )
    return gaps
