"""The job-application agent.

Two "brains" share one set of tools:

* ``OfflineAgent`` - a deterministic rule-based planner. It needs no API key,
  costs nothing, and is what the tests and the evaluation use.
* ``ClaudeAgent`` - a real tool-using LLM agent (Anthropic Messages API). The
  model decides which tools to call and writes the cover letter itself; every
  text it writes is passed through the same grounding check.

``analyze()`` picks the brain: Claude when ``ANTHROPIC_API_KEY`` is set and the
``anthropic`` package is installed, otherwise offline. If the Claude run fails
for any reason, it falls back to the offline agent and records a warning.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .generation import grounding_check, rank_bullets, template_cover_letter
from .parsing import CV, JobPosting, parse_cv, parse_job_posting
from .scoring import FitResult, score_fit, skill_gaps

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
# Models that accept the server-side refusal fallback parameter.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}
MAX_AGENT_STEPS = 12


# --------------------------------------------------------------------------- #
# Shared state and tools
# --------------------------------------------------------------------------- #
@dataclass
class AgentState:
    job_text: str
    cv_text: str
    job: JobPosting | None = None
    cv: CV | None = None
    fit: FitResult | None = None
    gaps: list[dict] | None = None
    bullets: list[dict] | None = None
    cover_letter: str | None = None
    summary: str | None = None
    trace: list[dict] = field(default_factory=list)

    def require_parsed(self) -> tuple[JobPosting, CV]:
        if self.job is None:
            self.job = parse_job_posting(self.job_text)
        if self.cv is None:
            self.cv = parse_cv(self.cv_text)
        return self.job, self.cv

    def require_fit(self) -> FitResult:
        job, cv = self.require_parsed()
        if self.fit is None:
            self.fit = score_fit(job, cv)
        return self.fit


def tool_parse_job_posting(state: AgentState, _: dict) -> dict:
    state.job = parse_job_posting(state.job_text)
    return state.job.to_dict()


def tool_parse_cv(state: AgentState, _: dict) -> dict:
    state.cv = parse_cv(state.cv_text)
    return state.cv.to_dict()


def tool_score_fit(state: AgentState, _: dict) -> dict:
    return state.require_fit().to_dict()


def tool_find_skill_gaps(state: AgentState, _: dict) -> dict:
    state.gaps = skill_gaps(state.require_fit())
    return {"gaps": state.gaps}


def tool_rank_cv_bullets(state: AgentState, args: dict) -> dict:
    job, cv = state.require_parsed()
    top_k = int(args.get("top_k", 5))
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    state.bullets = rank_bullets(job, cv, top_k)
    return {"bullets": state.bullets}


def tool_check_grounding(state: AgentState, args: dict) -> dict:
    text = args.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' must be a non-empty string")
    job, cv = state.require_parsed()
    return grounding_check(text, cv, job)


def tool_draft_cover_letter_template(state: AgentState, args: dict) -> dict:
    job, cv = state.require_parsed()
    fit = state.require_fit()
    bullets = state.bullets or rank_bullets(job, cv, 3)
    letter = template_cover_letter(job, cv, fit, bullets, args.get("tone", "professional"))
    state.cover_letter = letter
    return {"cover_letter": letter}


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[[AgentState, dict], dict]
    input_schema: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}, "additionalProperties": False}
    )

    def to_api(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "parse_job_posting",
            "Parse the loaded job posting into title, required skills, preferred skills, "
            "minimum years of experience and responsibilities.",
            tool_parse_job_posting,
        ),
        Tool(
            "parse_cv",
            "Parse the loaded CV into name, skills, estimated years of experience and bullet points.",
            tool_parse_cv,
        ),
        Tool(
            "score_fit",
            "Compute an explainable 0-1 fit score between the CV and the job, with matched, related "
            "and missing skills and each score component.",
            tool_score_fit,
        ),
        Tool(
            "find_skill_gaps",
            "List missing or partially covered skills in priority order with a learning hint for each.",
            tool_find_skill_gaps,
        ),
        Tool(
            "rank_cv_bullets",
            "Rank the CV's existing bullet points by relevance to the job. Use these as the only "
            "evidence when tailoring the CV or writing a cover letter.",
            tool_rank_cv_bullets,
            {
                "type": "object",
                "properties": {"top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
                "additionalProperties": False,
            },
        ),
        Tool(
            "check_grounding",
            "Check a draft text for skills it claims that the CV does not support. Call this on "
            "every cover letter and tailored bullet list before submitting.",
            tool_check_grounding,
            {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        ),
    ]
}

SUBMIT_TOOL = {
    "name": "submit_report",
    "description": "Submit the final application package. Call exactly once, as your last action.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "2-4 sentence assessment for the candidate."},
            "tailored_bullets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "3-5 CV bullets rewritten for this job, using only facts from the CV.",
            },
            "cover_letter": {"type": "string", "description": "Cover letter, or empty string if not advisable."},
        },
        "required": ["summary", "tailored_bullets", "cover_letter"],
        "additionalProperties": False,
    },
}


def run_tool(state: AgentState, name: str, args: dict, registry: dict[str, Tool] | None = None) -> tuple[dict, bool]:
    """Run a tool by name. Returns (result, is_error). Never raises."""
    tool = (registry if registry is not None else TOOLS).get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'"}, True
    try:
        return tool.fn(state, args or {}), False
    except Exception as exc:  # report errors to the agent instead of crashing
        log.warning("tool %s failed: %s", name, exc)
        return {"error": f"{type(exc).__name__}: {exc}"}, True


def _summarize(result: dict) -> str:
    text = json.dumps(result, ensure_ascii=False)
    return text if len(text) <= 160 else text[:157] + "..."


# --------------------------------------------------------------------------- #
# Offline agent
# --------------------------------------------------------------------------- #
RECOMMENDATIONS = {
    "strong fit": "Apply now. Lead with the matched skills and the top-ranked CV bullets.",
    "good fit": "Apply. Tailor your CV with the ranked bullets and address the listed gaps honestly.",
    "partial fit": "Apply only if you can show related projects; spend a week closing the top gaps first.",
    "weak fit": "Do not apply yet. Use the gap list as a learning plan or look for a closer role.",
}


class OfflineAgent:
    """A deterministic planner: observe -> decide -> act, with no LLM."""

    mode = "offline"

    def run(self, state: AgentState) -> AgentState:
        def step(tool: str, reason: str, args: dict | None = None) -> dict:
            result, is_error = run_tool(state, tool, args or {}, OFFLINE_TOOLS)
            state.trace.append({"tool": tool, "reason": reason, "ok": not is_error, "result": _summarize(result)})
            if is_error:
                raise RuntimeError(result["error"])
            return result

        step("parse_job_posting", "Understand what the employer asks for.")
        step("parse_cv", "Understand what the candidate offers.")
        fit = step("score_fit", "Measure the match before writing anything.")
        step("find_skill_gaps", "Find what is missing so the advice is actionable.")

        # Decision point: don't spend effort on a cover letter for a weak match.
        if fit["verdict"] == "weak fit":
            state.trace.append(
                {
                    "tool": None,
                    "reason": "Score is low, so skip the cover letter and return a learning plan instead.",
                    "ok": True,
                    "result": "",
                }
            )
            state.bullets = []
            state.cover_letter = ""
        else:
            step("rank_cv_bullets", "Pick the CV evidence most relevant to this job.", {"top_k": 5})
            letter = step("draft_cover_letter", "Draft a letter from CV facts only.")["cover_letter"]
            check = step("check_grounding", "Verify the letter makes no unsupported claims.", {"text": letter})
            if not check["grounded"]:
                raise RuntimeError(f"offline letter claims unsupported skills: {check['unsupported_skills']}")
        state.summary = (
            f"{state.cv.name} is a {fit['verdict']} for {state.job.title} "
            f"({fit['score_percent']}%). {RECOMMENDATIONS[fit['verdict']]}"
        )
        return state


# The template writer is only offered to the offline planner; the LLM agent
# writes its own letter.
OFFLINE_TOOLS = dict(TOOLS)
OFFLINE_TOOLS["draft_cover_letter"] = Tool(
    "draft_cover_letter", "Template cover letter.", tool_draft_cover_letter_template
)


# --------------------------------------------------------------------------- #
# Claude agent
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are a careful career assistant helping a candidate apply for one job.
A job posting and the candidate's CV are already loaded; read them only through your tools.

Work like this:
1. Parse both documents, score the fit and find the skill gaps.
2. Rank the CV bullets. Rewrite the best 3-5 so they speak to this job.
3. If the fit is not weak, write a concise cover letter (under 250 words).
4. Run check_grounding on the cover letter and on the bullets (joined as one text). If it reports
   unsupported skills, remove those claims and check again.
5. Call submit_report once with the summary, bullets and cover letter.

Hard rule: never claim a skill, employer, title, metric or result that is not in the CV. You may say the
candidate is learning a missing skill. Be honest about gaps."""


class ClaudeAgent:
    mode = "claude"

    def __init__(self, model: str | None = None, client: Any = None, max_steps: int = MAX_AGENT_STEPS):
        self.model = model or os.environ.get("JOBFIT_MODEL", DEFAULT_MODEL)
        self.max_steps = max_steps
        if client is None:
            import anthropic  # optional dependency

            client = anthropic.Anthropic()
        self.client = client

    def _create(self, messages: list) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=[t.to_api() for t in TOOLS.values()] + [SUBMIT_TOOL],
            messages=messages,
            output_config={"effort": "medium"},
        )
        if self.model in _FALLBACK_MODELS:
            # Retry on a fallback model automatically if a request is refused.
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            return self.client.beta.messages.create(**kwargs)
        return self.client.messages.create(**kwargs)

    def run(self, state: AgentState) -> AgentState:
        messages: list = [{"role": "user", "content": "Analyse my application for this job and prepare it."}]
        for _ in range(self.max_steps):
            response = self._create(messages)
            stop = response.stop_reason
            if stop == "refusal":
                raise RuntimeError("model refused the request")
            if stop == "max_tokens":
                raise RuntimeError("model response was cut off (max_tokens)")
            messages.append({"role": "assistant", "content": response.content})
            if stop == "pause_turn":
                continue
            tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                raise RuntimeError("model stopped without calling submit_report")

            results = []
            submitted = None
            for block in tool_uses:
                args = block.input if isinstance(block.input, dict) else {}
                if block.name == SUBMIT_TOOL["name"]:
                    submitted = args
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": "received"})
                    state.trace.append(
                        {"tool": "submit_report", "reason": "model finished", "ok": True, "result": _summarize(args)}
                    )
                    continue
                result, is_error = run_tool(state, block.name, args)
                state.trace.append(
                    {"tool": block.name, "reason": "chosen by model", "ok": not is_error, "result": _summarize(result)}
                )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result, ensure_ascii=False),
                        "is_error": is_error,
                    }
                )
            if submitted is not None:
                self._accept(state, submitted)
                return state
            messages.append({"role": "user", "content": results})
        raise RuntimeError(f"agent did not finish within {self.max_steps} steps")

    @staticmethod
    def _accept(state: AgentState, report: dict) -> None:
        state.require_fit()
        if state.gaps is None:
            state.gaps = skill_gaps(state.fit)
        bullets = [b for b in report.get("tailored_bullets", []) if isinstance(b, str) and b.strip()]
        state.bullets = [{"bullet": b} for b in bullets]
        state.cover_letter = str(report.get("cover_letter", ""))
        state.summary = str(report.get("summary", ""))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def llm_available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def analyze(job_text: str, cv_text: str, mode: str = "auto", agent: Any = None) -> dict:
    """Run the full pipeline and return a JSON-serialisable report.

    mode: "auto" (Claude if configured, else offline), "offline" or "claude".
    Input errors (empty/too long text) raise ``parsing.InputError``.
    """
    if mode not in {"auto", "offline", "claude"}:
        raise ValueError("mode must be 'auto', 'offline' or 'claude'")
    # Validate inputs up front so bad input fails fast with a clear message.
    parse_job_posting(job_text)
    parse_cv(cv_text)

    warnings: list[str] = []
    if agent is None:
        use_llm = mode == "claude" or (mode == "auto" and llm_available())
        if use_llm and not llm_available() and mode == "claude":
            raise RuntimeError("mode='claude' needs ANTHROPIC_API_KEY and the 'anthropic' package")
        agent = ClaudeAgent() if use_llm else OfflineAgent()

    state = AgentState(job_text, cv_text)
    try:
        agent.run(state)
    except Exception as exc:
        if isinstance(agent, OfflineAgent):
            raise
        log.warning("LLM agent failed, falling back to offline: %s", exc)
        warnings.append(f"LLM agent failed ({exc}); used the offline agent instead.")
        failed_trace = state.trace
        state = AgentState(job_text, cv_text, trace=failed_trace)
        agent = OfflineAgent()
        agent.run(state)

    return _build_report(state, agent, warnings)


def _build_report(state: AgentState, agent: Any, warnings: list[str]) -> dict:
    job, cv = state.require_parsed()
    fit = state.require_fit()
    gaps = state.gaps if state.gaps is not None else skill_gaps(fit)
    bullets_text = "\n".join(b["bullet"] for b in state.bullets or [])
    grounding = {
        "cover_letter": grounding_check(state.cover_letter, cv, job) if state.cover_letter else None,
        "tailored_bullets": grounding_check(bullets_text, cv, job) if bullets_text else None,
    }
    for name, check in grounding.items():
        if check and not check["grounded"]:
            warnings.append(f"{name} mentions skills not found in the CV: {', '.join(check['unsupported_skills'])}")
    return {
        "mode": agent.mode,
        "model": getattr(agent, "model", None),
        "summary": state.summary,
        "recommendation": RECOMMENDATIONS[fit.verdict],
        "job": job.to_dict(),
        "cv": cv.to_dict(),
        "fit": fit.to_dict(),
        "gaps": gaps,
        "tailored_bullets": state.bullets or [],
        "cover_letter": state.cover_letter or "",
        "grounding": grounding,
        "trace": state.trace,
        "warnings": warnings,
    }
