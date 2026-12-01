from fastapi.testclient import TestClient

from jobfit.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["llm_configured"] is False


def test_score(ml_job, student_cv):
    r = client.post("/score", json={"job_text": ml_job, "cv_text": student_cv})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fit"]["score"] <= 1
    assert isinstance(body["gaps"], list)


def test_analyze_offline(ml_job, student_cv):
    r = client.post("/analyze", json={"job_text": ml_job, "cv_text": student_cv, "mode": "offline"})
    assert r.status_code == 200
    assert r.json()["cover_letter"]


def test_validation_errors(ml_job):
    assert client.post("/analyze", json={"job_text": ml_job, "cv_text": "short"}).status_code == 422
    assert client.post("/analyze", json={"job_text": ml_job}).status_code == 422
    bad_mode = {"job_text": ml_job, "cv_text": ml_job, "mode": "gpt"}
    assert client.post("/analyze", json=bad_mode).status_code == 422


def test_claude_mode_without_key_is_400(ml_job, student_cv):
    r = client.post("/analyze", json={"job_text": ml_job, "cv_text": student_cv, "mode": "claude"})
    assert r.status_code == 400


def test_whitespace_padded_input_rejected(ml_job):
    r = client.post("/score", json={"job_text": ml_job, "cv_text": " " * 40 + "hi"})
    assert r.status_code == 422


def test_index_page():
    r = client.get("/")
    assert r.status_code == 200 and "JobFit Agent" in r.text


def test_example_endpoint_matches_sample_files():
    from .conftest import DATA

    body = client.get("/example").json()
    assert body["job_text"] == (DATA / "samples" / "job_ml_engineer.txt").read_text(encoding="utf-8")
    assert body["cv_text"] == (DATA / "samples" / "cv_student.txt").read_text(encoding="utf-8")
