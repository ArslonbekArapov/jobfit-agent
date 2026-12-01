"""Turn free-text job postings and CVs into structured objects.

Both parsers are rule-based on purpose: they never call an LLM, so the core of
the system works offline, is fast, and gives the same answer every time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from .skills import extract_skills

MAX_INPUT_CHARS = 50_000

_PREFERRED_HEADERS = re.compile(
    r"^\s*(nice[- ]to[- ]have|preferred|bonus|pluses|good to have|optional|"
    r"preferred qualifications|it'?s a plus|extra credit)\b",
    re.IGNORECASE,
)
_REQUIRED_HEADERS = re.compile(
    r"^\s*(requirements|required|must[- ]have|qualifications|minimum qualifications|"
    r"what you('| wi)ll need|what we('re| are) looking for|you have|skills|about you|who you are)\b",
    re.IGNORECASE,
)
_RESPONSIBILITY_HEADERS = re.compile(
    r"^\s*(responsibilities|what you('| wi)ll do|the role|your role|duties|in this role)\b",
    re.IGNORECASE,
)
_OTHER_HEADERS = re.compile(
    r"^\s*(benefits|perks|about us|about the company|why join|compensation|salary|how to apply|equal opportunity)\b",
    re.IGNORECASE,
)
_PREFERRED_INLINE = re.compile(
    r"\b(nice to have|is a plus|a plus|preferred|bonus|ideally|good to have)\b", re.IGNORECASE
)
_BULLET = re.compile(r"^\s*(?:[-*•▪◦]|\d+[.)])\s+")
_YEARS_REQ = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:(?:-|–|to)\s*\d{1,2}\s*)?(?:years?|yrs?)\b[^.\n]{0,40}?experience",
    re.IGNORECASE,
)

_MONTHS = {
    m: i
    for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)
}
_DATE = r"(?:(?P<m{n}>[A-Za-z]{{3}})[a-z]*\.?\s+)?(?P<y{n}>(?:19|20)\d{{2}})"
_DATE_RANGE = re.compile(
    _DATE.format(n=1) + r"\s*(?:-|–|—|to)\s*(?:" + _DATE.format(n=2) + r"|(?P<present>present|now|current))",
    re.IGNORECASE,
)
_EXPLICIT_YEARS = re.compile(
    r"(\d{1,2}(?:\.\d)?)\s*\+?\s*years?\s+(?:of\s+)?(?:professional\s+|industry\s+|work\s+)?experience", re.IGNORECASE
)


class InputError(ValueError):
    """Raised when a job posting or CV is empty or obviously invalid."""


def _validate(text: str, what: str) -> str:
    if not isinstance(text, str):
        raise InputError(f"{what} must be a string")
    text = text.strip()
    if len(text) < 30:
        raise InputError(f"{what} is too short (need at least 30 characters)")
    if len(text) > MAX_INPUT_CHARS:
        raise InputError(f"{what} is too long (max {MAX_INPUT_CHARS} characters)")
    return text


def _clean_bullet(line: str) -> str:
    return _BULLET.sub("", line).strip()


@dataclass
class JobPosting:
    title: str
    company: str | None
    required_skills: set[str]
    preferred_skills: set[str]
    min_years: float | None
    responsibilities: list[str]
    raw_text: str = field(repr=False)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "company": self.company,
            "required_skills": sorted(self.required_skills),
            "preferred_skills": sorted(self.preferred_skills),
            "min_years": self.min_years,
            "responsibilities": self.responsibilities,
        }


@dataclass
class CV:
    name: str
    skills: set[str]
    years_experience: float
    bullets: list[str]
    raw_text: str = field(repr=False)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "skills": sorted(self.skills),
            "years_experience": self.years_experience,
            "bullets": self.bullets,
        }


def _first_meaningful_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip().strip("#").strip()
        if line:
            return line[:120]
    return "Unknown"


def parse_job_posting(text: str) -> JobPosting:
    """Parse a job posting into required/preferred skills, years and duties.

    Strategy:
    1. Walk the posting line by line and track which *section* we are in
       (requirements, nice-to-have, responsibilities, other) using headers.
    2. Skills found in a nice-to-have section, or in a sentence containing
       "a plus" / "preferred", are *preferred*. Everything else is *required*.
    3. A skill that is both required and preferred counts as required.
    """
    text = _validate(text, "Job posting")
    lines = text.splitlines()
    title = _first_meaningful_line(text)

    company = None
    m = re.search(r"^\s*company\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if m:
        company = m.group(1).strip()[:80]

    section = "general"
    required: set[str] = set()
    preferred: set[str] = set()
    responsibilities: list[str] = []
    for raw_line in lines[1:]:
        line = raw_line.strip()
        if not line:
            continue
        header_text = line.rstrip(":").strip("#* ").strip()
        is_short = len(header_text) <= 60 and not _BULLET.match(line)
        if is_short and _PREFERRED_HEADERS.match(header_text):
            section = "preferred"
            continue
        if is_short and _RESPONSIBILITY_HEADERS.match(header_text):
            section = "responsibilities"
            continue
        if is_short and _REQUIRED_HEADERS.match(header_text):
            section = "required"
            continue
        if is_short and _OTHER_HEADERS.match(header_text):
            section = "other"
            continue
        if section == "other":
            continue

        skills = extract_skills(line)
        if section == "preferred" or _PREFERRED_INLINE.search(line):
            preferred |= skills
        else:
            required |= skills
        if section == "responsibilities" and _BULLET.match(raw_line):
            responsibilities.append(_clean_bullet(raw_line))

    preferred -= required

    min_years = None
    years = [float(y) for y in _YEARS_REQ.findall(text) if 0 < int(y) <= 20]
    if years:
        # "3+ years of Python, 1 year of Docker" -> the headline bar is 3.
        min_years = max(years)

    return JobPosting(title, company, required, preferred, min_years, responsibilities, text)


def _date_value(month: str | None, year: str) -> float:
    m = _MONTHS.get((month or "jan")[:3].lower(), 1)
    return int(year) + (m - 1) / 12


def estimate_years_experience(text: str, today: date | None = None) -> float:
    """Estimate total work experience from date ranges or explicit statements.

    Overlapping ranges are merged so that two parallel jobs are not counted
    twice. Ranges in an *Education* section are ignored.
    """
    today = today or date.today()
    now = today.year + (today.month - 1) / 12

    explicit = [float(x) for x in _EXPLICIT_YEARS.findall(text)]

    # Drop the education section so degree dates are not counted as work.
    work_text = re.split(r"\n\s*#*\s*education\b", text, flags=re.IGNORECASE)[0]
    intervals = []
    for m in _DATE_RANGE.finditer(work_text):
        start = _date_value(m.group("m1"), m.group("y1"))
        end = now if m.group("present") else _date_value(m.group("m2"), m.group("y2"))
        if end > start:
            intervals.append((start, min(end, now)))
    intervals.sort()
    total, cur_start, cur_end = 0.0, None, None
    for start, end in intervals:
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start

    best = max([total] + explicit)
    return round(best, 1)


def parse_cv(text: str, today: date | None = None) -> CV:
    """Parse a CV/resume into skills, years of experience and bullet points."""
    text = _validate(text, "CV")
    name = _first_meaningful_line(text)
    bullets = [_clean_bullet(line) for line in text.splitlines() if _BULLET.match(line)]
    bullets = [b for b in bullets if len(b) >= 15]
    return CV(
        name=name,
        skills=extract_skills(text),
        years_experience=estimate_years_experience(text, today),
        bullets=bullets,
        raw_text=text,
    )
