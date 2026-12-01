import pytest

from jobfit.parsing import parse_cv, parse_job_posting
from jobfit.scoring import match_skills, score_fit, skill_gaps, verdict_for


def test_good_match_beats_unrelated_job(ml_job, frontend_job, student_cv):
    cv = parse_cv(student_cv)
    ml = score_fit(parse_job_posting(ml_job), cv)
    fe = score_fit(parse_job_posting(frontend_job), cv)
    assert ml.score > 0.55
    assert fe.score < 0.35
    assert ml.verdict in {"good fit", "strong fit"}
    assert fe.verdict == "weak fit"


def test_components_are_bounded(ml_job, student_cv):
    fit = score_fit(parse_job_posting(ml_job), parse_cv(student_cv))
    assert all(0.0 <= v <= 1.0 for v in fit.components.values())
    assert 0.0 <= fit.score <= 1.0


def test_related_skill_gets_partial_credit():
    m = match_skills({"tensorflow", "kubernetes"}, {"pytorch"})
    assert m.related == {"tensorflow": "pytorch"}
    assert m.missing == ["kubernetes"]
    assert m.coverage(2) == pytest.approx(0.25)


def test_removing_skills_lowers_score(ml_job, student_cv):
    job = parse_job_posting(ml_job)
    full = score_fit(job, parse_cv(student_cv)).score
    weaker_text = student_cv.replace("PyTorch", "").replace("scikit-learn", "").replace("SQL", "")
    weaker = score_fit(job, parse_cv(weaker_text)).score
    assert weaker < full


def test_custom_weights_validation(ml_job, student_cv):
    job, cv = parse_job_posting(ml_job), parse_cv(student_cv)
    with pytest.raises(ValueError):
        score_fit(job, cv, {"required_coverage": 1.0})
    only_req = {"required_coverage": 1, "preferred_coverage": 0, "text_similarity": 0, "experience_match": 0}
    fit = score_fit(job, cv, only_req)
    assert fit.score == pytest.approx(fit.components["required_coverage"])


def test_verdict_thresholds():
    assert verdict_for(0.9) == "strong fit"
    assert verdict_for(0.6) == "good fit"
    assert verdict_for(0.4) == "partial fit"
    assert verdict_for(0.0) == "weak fit"


def test_gaps_include_experience(frontend_job, student_cv):
    gaps = skill_gaps(score_fit(parse_job_posting(frontend_job), parse_cv(student_cv)))
    names = [g["skill"] for g in gaps]
    assert "react" in names and "experience" in names
    assert names.index("react") < names.index("experience") or gaps[0]["importance"] == "required"
