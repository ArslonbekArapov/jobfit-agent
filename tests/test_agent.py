from types import SimpleNamespace

import pytest

from jobfit.agent import AgentState, ClaudeAgent, OfflineAgent, analyze, run_tool


def block(name, input=None, id="t1"):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input or {})


def response(*blocks, stop="tool_use"):
    return SimpleNamespace(stop_reason=stop, content=list(blocks))


class FakeClient:
    """Plays back scripted model responses and records each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        if not self.responses:
            raise RuntimeError("no more scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_offline_agent_full_run(ml_job, student_cv):
    report = analyze(ml_job, student_cv, mode="offline")
    assert report["mode"] == "offline"
    tools = [t["tool"] for t in report["trace"]]
    assert tools == [
        "parse_job_posting",
        "parse_cv",
        "score_fit",
        "find_skill_gaps",
        "rank_cv_bullets",
        "draft_cover_letter",
        "check_grounding",
    ]
    assert report["cover_letter"]
    assert report["grounding"]["cover_letter"]["grounded"]
    assert report["warnings"] == []


def test_offline_agent_skips_letter_for_weak_fit(frontend_job, student_cv):
    report = analyze(frontend_job, student_cv, mode="offline")
    assert report["fit"]["verdict"] == "weak fit"
    assert report["cover_letter"] == ""
    assert any(t["tool"] is None for t in report["trace"])  # the decision step
    assert "Do not apply yet" in report["recommendation"]


def test_auto_mode_without_key_is_offline(ml_job, student_cv):
    assert analyze(ml_job, student_cv)["mode"] == "offline"


def test_claude_mode_without_key_errors(ml_job, student_cv):
    with pytest.raises(RuntimeError):
        analyze(ml_job, student_cv, mode="claude")


def test_bad_mode(ml_job, student_cv):
    with pytest.raises(ValueError):
        analyze(ml_job, student_cv, mode="magic")


def test_unknown_tool_returns_error_instead_of_raising(ml_job, student_cv):
    result, is_error = run_tool(AgentState(ml_job, student_cv), "delete_everything", {})
    assert is_error and "unknown tool" in result["error"]


def test_tool_argument_validation(ml_job, student_cv):
    result, is_error = run_tool(AgentState(ml_job, student_cv), "rank_cv_bullets", {"top_k": 99})
    assert is_error


def test_claude_agent_tool_loop(ml_job, student_cv):
    letter = "Dear team, I built a FastAPI service with Docker and trained PyTorch models. I am learning MLflow."
    client = FakeClient(
        [
            response(block("parse_job_posting", id="a"), block("parse_cv", id="b")),
            response(block("score_fit", id="c")),
            response(block("check_grounding", {"text": letter}, id="d")),
            response(
                block(
                    "submit_report",
                    {"summary": "Good fit.", "tailored_bullets": ["Built a FastAPI service"], "cover_letter": letter},
                    id="e",
                )
            ),
        ]
    )
    report = analyze(ml_job, student_cv, agent=ClaudeAgent(model="claude-opus-5-5", client=client))
    assert report["mode"] == "claude"
    assert report["summary"] == "Good fit."
    assert report["cover_letter"] == letter
    assert report["grounding"]["cover_letter"]["grounded"]
    assert report["warnings"] == []
    # tool results are sent back with matching ids, all in one user message
    second = client.requests[1]["messages"][-1]
    assert second["role"] == "user" and [r["tool_use_id"] for r in second["content"]] == ["a", "b"]
    # the refusal fallback is requested for models that support it
    assert client.requests[0]["fallbacks"] == "default"


def test_claude_agent_hallucination_is_flagged(ml_job, student_cv):
    client = FakeClient(
        [
            response(
                block(
                    "submit_report",
                    {
                        "summary": "Great.",
                        "tailored_bullets": [],
                        "cover_letter": "I ran Kubernetes and Terraform in production.",
                    },
                )
            )
        ]
    )
    report = analyze(ml_job, student_cv, agent=ClaudeAgent(model="claude-haiku-5-5", client=client))
    assert not report["grounding"]["cover_letter"]["grounded"]
    assert any("not found in the CV" in w for w in report["warnings"])
    assert "fallbacks" not in client.requests[0]


def test_claude_failure_falls_back_to_offline(ml_job, student_cv):
    client = FakeClient([ConnectionError("network down")])
    report = analyze(ml_job, student_cv, agent=ClaudeAgent(client=client))
    assert report["mode"] == "offline"
    assert report["cover_letter"]
    assert any("network down" in w for w in report["warnings"])


def test_claude_refusal_falls_back(ml_job, student_cv):
    client = FakeClient([response(stop="refusal")])
    report = analyze(ml_job, student_cv, agent=ClaudeAgent(client=client))
    assert report["mode"] == "offline"
    assert any("refused" in w for w in report["warnings"])


def test_claude_step_limit(ml_job, student_cv):
    client = FakeClient([response(block("score_fit", id=str(i))) for i in range(3)])
    state = AgentState(ml_job, student_cv)
    with pytest.raises(RuntimeError, match="did not finish"):
        ClaudeAgent(client=client, max_steps=3).run(state)


def test_offline_agent_is_deterministic(ml_job, student_cv):
    a = analyze(ml_job, student_cv, mode="offline")
    b = analyze(ml_job, student_cv, mode="offline")
    assert a == b
    assert isinstance(OfflineAgent().mode, str)
