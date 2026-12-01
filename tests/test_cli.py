import json

from jobfit.cli import main

from .conftest import DATA

JOB = str(DATA / "samples" / "job_ml_engineer.txt")
CV = str(DATA / "samples" / "cv_student.txt")


def test_cli_text_output(capsys):
    assert main(["analyze", "--job", JOB, "--cv", CV, "--mode", "offline"]) == 0
    out = capsys.readouterr().out
    assert "Fit:" in out and "Cover letter draft" in out


def test_cli_json_output(capsys):
    assert main(["analyze", "--job", JOB, "--cv", CV, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "offline"


def test_cli_missing_file():
    try:
        main(["analyze", "--job", "nope.txt", "--cv", CV])
    except SystemExit as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
