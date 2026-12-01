from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def ml_job() -> str:
    return (DATA / "samples" / "job_ml_engineer.txt").read_text(encoding="utf-8")


@pytest.fixture
def student_cv() -> str:
    return (DATA / "samples" / "cv_student.txt").read_text(encoding="utf-8")


@pytest.fixture
def frontend_job() -> str:
    return (DATA / "samples" / "job_frontend.txt").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """Tests must never call a paid API by accident."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
