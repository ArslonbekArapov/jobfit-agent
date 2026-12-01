from jobfit.generation import grounding_check, rank_bullets, template_cover_letter
from jobfit.parsing import parse_cv, parse_job_posting
from jobfit.scoring import score_fit


def test_ranked_bullets_come_from_the_cv(ml_job, student_cv):
    job, cv = parse_job_posting(ml_job), parse_cv(student_cv)
    ranked = rank_bullets(job, cv, top_k=3)
    assert len(ranked) == 3
    assert all(b["bullet"] in cv.bullets for b in ranked)
    assert ranked[0]["relevance"] >= ranked[-1]["relevance"]


def test_cv_without_bullets():
    cv = parse_cv("Sam Lee\nPython developer with SQL and Docker experience, no bullet points here.")
    job = parse_job_posting("Python Developer\nRequirements\n- Python and SQL\n")
    assert rank_bullets(job, cv) == []


def test_template_letter_is_grounded(ml_job, student_cv):
    job, cv = parse_job_posting(ml_job), parse_cv(student_cv)
    fit = score_fit(job, cv)
    letter = template_cover_letter(job, cv, fit, rank_bullets(job, cv))
    assert cv.name in letter and "Northwind Analytics" in letter
    assert grounding_check(letter, cv, job)["grounded"]


def test_grounding_flags_invented_skill(student_cv):
    cv = parse_cv(student_cv)
    result = grounding_check("I have shipped Kubernetes clusters and written Rust services.", cv)
    assert not result["grounded"]
    assert "kubernetes" in result["unsupported_skills"]


def test_admitting_a_gap_is_not_a_claim(student_cv):
    cv = parse_cv(student_cv)
    assert grounding_check("I have not yet used Kubernetes, but I am learning it.", cv)["grounded"]
