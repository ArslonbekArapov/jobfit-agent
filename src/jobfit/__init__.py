"""JobFit Agent: an explainable AI agent that prepares job applications."""

from .agent import analyze
from .parsing import InputError, parse_cv, parse_job_posting
from .scoring import score_fit

__all__ = ["analyze", "parse_job_posting", "parse_cv", "score_fit", "InputError"]
__version__ = "0.1.0"
