"""Command-line interface.

Examples:
    jobfit analyze --job data/samples/job_ml_engineer.txt --cv data/samples/cv_student.txt
    jobfit analyze --job job.txt --cv cv.txt --json > report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import analyze
from .parsing import InputError


def _read(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"error: file not found: {path}")
    return p.read_text(encoding="utf-8")


def _print_report(r: dict) -> None:
    f = r["fit"]
    print(f"\n{r['job']['title']}  <-  {r['cv']['name']}")
    print(f"Fit: {f['score_percent']}% ({f['verdict']})   [mode: {r['mode']}]")
    for name, value in f["components"].items():
        print(f"  {name:<20} {'#' * round(value * 20):<20} {value:.2f}")
    print("\nMatched:", ", ".join(f["required_skills"]["matched"]) or "-")
    if f["required_skills"]["related"]:
        print("Related:", ", ".join(f"{k} (have {v})" for k, v in f["required_skills"]["related"].items()))
    print("Missing:", ", ".join(f["required_skills"]["missing"]) or "-")
    if r["gaps"]:
        print("\nGaps:")
        for g in r["gaps"]:
            print(f"  - {g['skill']} [{g['importance']}]: {g['hint']}")
    if r["tailored_bullets"]:
        print("\nMost relevant CV bullets:")
        for b in r["tailored_bullets"]:
            print(f"  * {b['bullet']}")
    if r["cover_letter"]:
        print("\nCover letter draft:\n" + "-" * 60 + "\n" + r["cover_letter"] + "\n" + "-" * 60)
    print("\n" + (r["summary"] or ""))
    for w in r["warnings"]:
        print("WARNING:", w, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobfit", description="AI job-application agent")
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="analyse a CV against a job posting")
    a.add_argument("--job", required=True, help="path to job posting text file")
    a.add_argument("--cv", required=True, help="path to CV text file")
    a.add_argument("--mode", choices=["auto", "offline", "claude"], default="auto")
    a.add_argument("--json", action="store_true", help="print the full JSON report")
    args = parser.parse_args(argv)

    try:
        report = analyze(_read(args.job), _read(args.cv), mode=args.mode)
    except (InputError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
