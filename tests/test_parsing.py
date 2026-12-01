from datetime import date

import pytest

from jobfit.parsing import InputError, estimate_years_experience, parse_cv, parse_job_posting


def test_job_required_and_preferred(ml_job):
    job = parse_job_posting(ml_job)
    assert job.title.startswith("Junior Machine Learning Engineer")
    assert job.company == "Northwind Analytics"
    assert {"python", "pytorch", "scikit-learn", "sql"} <= job.required_skills
    assert {"aws", "kubernetes"} <= job.preferred_skills
    assert not job.required_skills & job.preferred_skills
    assert job.min_years == 1
    assert any("FastAPI" in r for r in job.responsibilities)


def test_benefits_section_is_ignored():
    text = "Data Analyst\nRequirements\n- SQL and Excel\nBenefits\n- Free Docker stickers and Python books\n"
    job = parse_job_posting(text)
    assert "docker" not in job.required_skills | job.preferred_skills


def test_inline_plus_marks_preferred():
    job = parse_job_posting("Backend Developer\n- Java and Spring Boot required\n- Kafka is a plus\n")
    assert "kafka" in job.preferred_skills
    assert "java" in job.required_skills


def test_years_takes_headline_requirement():
    job = parse_job_posting("Engineer\n- 3-5 years of experience with Python\n- 1 year of experience with AWS\n")
    assert job.min_years == 3


def test_cv_fields(student_cv):
    cv = parse_cv(student_cv)
    assert cv.name == "Alex Kim"
    assert {"python", "pytorch", "docker"} <= cv.skills
    assert len(cv.bullets) >= 5


def test_years_merges_overlaps_and_ignores_education():
    text = """Someone
Job A (Jan 2020 - Jan 2022)
Job B (Jan 2021 - Jan 2023)
Education
B.Sc. (2010 - 2014)
"""
    assert estimate_years_experience(text, today=date(2025, 1, 1)) == 3.0


def test_present_uses_today():
    assert estimate_years_experience("Dev (Jan 2023 - Present)", today=date(2025, 1, 1)) == 2.0


def test_explicit_years_statement():
    assert estimate_years_experience("I have 4 years of professional experience in ML.") == 4.0


@pytest.mark.parametrize("bad", ["", "too short", "   "])
def test_rejects_short_input(bad):
    with pytest.raises(InputError):
        parse_cv(bad)


def test_rejects_huge_input():
    with pytest.raises(InputError):
        parse_job_posting("x" * 60_000)


def test_rejects_non_string():
    with pytest.raises(InputError):
        parse_cv(None)  # type: ignore[arg-type]
