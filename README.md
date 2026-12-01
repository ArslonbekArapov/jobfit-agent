# JobFit Agent

**An explainable AI agent that reads a job posting and a CV, scores the fit, explains the skill gaps, and drafts application material that never invents experience.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Tests](https://img.shields.io/badge/tests-58%20passing-brightgreen)

![Web UI](docs/images/web_ui.png)

## Why this project

Applying for jobs is a ranking and writing problem: *which roles fit me, what am I missing, and how do I present what I have?* Most "AI resume" tools are a single prompt to an LLM. They give a score you cannot check and happily add skills you do not have.

JobFit Agent is built the other way round:

- **The core is deterministic and explainable.** Skill extraction, fit scoring and bullet ranking are plain Python + scikit-learn. Every score comes with the numbers that produced it.
- **The LLM is optional.** With an `ANTHROPIC_API_KEY`, a Claude model drives the same tools as a real tool-using agent and writes the cover letter. Without a key, a rule-based planner runs the same pipeline for free.
- **Every generated text is checked for grounding.** If a cover letter claims a skill the CV doesn't show, the report says so.

## Features

- Parse job postings into **required** vs **nice-to-have** skills, minimum years and responsibilities
- Parse CVs into skills, years of experience (overlapping jobs are merged, education dates are ignored) and bullet points
- **Fit score (0-100%)** with four visible components and a verdict (strong / good / partial / weak)
- **Related-skill credit**: a PyTorch user gets half credit for a TensorFlow requirement
- **Gap analysis** with a concrete learning action for each missing skill
- **Bullet ranking**: picks the CV bullets that best match the job (TF-IDF + skill overlap)
- **Cover letter draft** built only from CV facts, honest about gaps
- **Agent with a decision point**: it skips the cover letter and returns a learning plan when the fit is weak
- **Grounding check** on all generated text, including LLM output
- **Automatic fallback**: if the LLM call fails, is refused or loops, the offline agent finishes the job and a warning is added
- FastAPI service with a one-page web UI, a CLI, a Docker image and GitHub Actions CI

## Architecture

```mermaid
flowchart LR
    U[User<br/>web UI / CLI / API] --> A[analyze]
    A -->|API key set| C[ClaudeAgent<br/>tool-use loop]
    A -->|no key or LLM error| O[OfflineAgent<br/>rule-based planner]
    subgraph Tools [Shared tools]
        T1[parse_job_posting]
        T2[parse_cv]
        T3[score_fit]
        T4[find_skill_gaps]
        T5[rank_cv_bullets]
        T6[check_grounding]
    end
    C --> Tools
    O --> Tools
    Tools --> S[(skills taxonomy<br/>+ TF-IDF)]
    C --> R[Report]
    O --> R
    R --> G{grounding check}
    G -->|claims not in CV| W[warning in report]
    G --> U
```

How one request flows:

1. **Parse.** Both documents are split into sections by their headings. Skills are matched against a taxonomy of 83 canonical skills and their aliases (`sklearn` → `scikit-learn`, `k8s` → `kubernetes`). Skills under "Nice to have" or in sentences like "X is a plus" are preferred; the rest are required.
2. **Score.** `score = 0.50·required_coverage + 0.15·preferred_coverage + 0.20·text_similarity + 0.15·experience_match`.
3. **Decide.** The agent picks the next step from what it observed. The offline planner uses a fixed rule (weak fit → no cover letter). The Claude agent chooses its own tool calls and must finish with `submit_report`.
4. **Generate and verify.** Bullets are ranked, the letter is written, then `check_grounding` looks for claimed skills that are not in the CV.

## Project structure

```
jobfit-agent/
├── src/jobfit/
│   ├── skills.py        # skill taxonomy, aliases, related skills, extraction
│   ├── parsing.py       # job posting + CV parsers, years-of-experience estimate
│   ├── scoring.py       # explainable fit score and gap analysis
│   ├── generation.py    # bullet ranking, template cover letter, grounding check
│   ├── agent.py         # tools, OfflineAgent, ClaudeAgent, analyze()
│   ├── api.py           # FastAPI app
│   ├── cli.py           # `jobfit analyze ...`
│   └── static/          # web UI + example texts
├── tests/               # 58 pytest tests (no network, no API key needed)
├── eval/                # dataset builder, evaluation script, results
├── data/                # sample and evaluation texts (synthetic)
├── docs/                # learning guide, screenshots
├── Dockerfile
└── .github/workflows/ci.yml
```

## Installation

```bash
git clone https://github.com/ArslonbekArapov/jobfit-agent.git
cd jobfit-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # add ,llm to use Claude: pip install -e ".[dev,llm]"
```

### Optional: enable the Claude agent

```bash
cp .env.example .env               # .env is git-ignored
export ANTHROPIC_API_KEY=sk-ant-...  # never commit this
export JOBFIT_MODEL=claude-haiku-5-5 # optional; default is claude-opus-5-5
```

The project works fully without a key. With a key, each analysis makes several API calls and costs money (roughly a few cents with Opus; less with Haiku). Check current prices before using it heavily.

## Usage

### CLI

```bash
jobfit analyze --job data/samples/job_ml_engineer.txt --cv data/samples/cv_student.txt
```

```
Junior Machine Learning Engineer (Remote)  <-  Alex Kim
Fit: 73% (good fit)   [mode: offline]
  required_coverage    ###################  0.94
  preferred_coverage   ##########           0.50
  text_similarity      #######              0.34
  experience_match     ################     0.80

Missing: mlflow
Gaps:
  - mlflow [required]: Add it to an existing project (e.g. Dockerfile, CI workflow) so it is visible in code.
  - experience [required]: The role asks for 1+ years; the CV shows about 0.8. ...
```

Add `--json` for the full report, or `--mode offline|claude` to force a mode.

### Web UI and API

```bash
uvicorn jobfit.api:app --reload
# open http://127.0.0.1:8000  (click "Load example")
# API docs: http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{"job_text": "...", "cv_text": "..."}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | status and whether an LLM is configured |
| `POST /score` | fast: fit score, gaps, parsed job and CV |
| `POST /analyze` | full agent run: score, gaps, bullets, cover letter, grounding, trace |
| `GET /example` | sample job posting and CV |

Invalid input (empty, under 30 or over 50,000 characters) returns `422`.

### Docker

```bash
docker build -t jobfit-agent .
docker run -p 8000:8000 jobfit-agent
# with Claude: docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY jobfit-agent
```

## Results and evaluation

Run `python eval/evaluate.py`. Full output: [eval/results.md](eval/results.md).

**Dataset.** 8 job postings in different role families (ML, NLP/LLM, computer vision, data analyst, Java backend, frontend, DevOps, iOS) and 16 CVs (a senior and a junior per family), giving 128 labelled CV-job pairs. Labels: 2 = same role family, 1 = adjacent family, 0 = unrelated. **All documents were written by hand for this project and the people and companies are fictional.**

Skill extraction against hand-annotated skills in the 8 postings:

| metric | value |
|---|---|
| precision | 0.92 |
| recall | 1.00 |
| required vs. nice-to-have correctly assigned | 0.99 |

Ranking CVs for jobs:

| method | NDCG@3 | top-1 accuracy | AUC (same vs unrelated) |
|---|---|---|---|
| **JobFit score (default weights)** | 0.904 | 0.938 | 0.992 |
| baseline: TF-IDF similarity only | 0.946 | 1.000 | 1.000 |
| baseline: required-skill coverage only | 0.925 | 0.938 | 0.979 |
| logistic regression on the 4 components (leave-one-job-out) | 0.866 | 0.938 | 0.984 |

Mean fit score: unrelated pairs 0.18, adjacent 0.28, same role 0.69. Scoring takes about 2 ms per pair on one CPU.

**How to read these numbers honestly:**

- **On this small synthetic set, plain TF-IDF similarity ranks slightly better than the combined score.** The CVs were written with the same vocabulary as the postings, which makes word overlap unusually strong. The combined score's value is not raw ranking. It is that every point of the score can be explained and turned into a gap list, which TF-IDF cannot do.
- **Recall of 1.0 is optimistic.** I wrote the skill taxonomy and the postings, so the vocabulary matches. Real postings will contain skills that are not in the taxonomy (for example, ROS in the computer vision posting is not detected). Most "extra" skills are by design: `PyTorch` implies `deep learning`.
- **Known failure:** the junior Node.js backend CV scores slightly higher for the iOS job (42%) than for the Java backend job (40%), because the iOS posting has only four required skills and two of them (REST APIs, unit testing) are generic. Short requirement lists make coverage noisy.
- The learned weights did not beat the hand-set ones with leave-one-job-out validation; 128 pairs are too few to learn weights reliably.
- The Claude agent was tested with a scripted fake client (tool loop, tool-result ids, refusal, network failure, step limit, hallucinated skills). **It has not been run against the live API in this repository's tests**, and its output quality has not been measured.

## Testing

```bash
pytest                       # 58 tests incl. doctests, ~2 s, no network
ruff check src tests eval
```

Tests cover skill extraction edge cases (`C++`, `Java` vs `JavaScript`, "the rest of the team" is not REST), parsing, score properties (bounded, removing skills lowers the score), grounding, the offline agent's decision, the Claude agent loop with a fake client and its fallbacks, the API (including validation errors) and the CLI. An autouse fixture removes `ANTHROPIC_API_KEY` so tests can never spend money.

## Limitations and next steps

- Rule-based extraction misses skills outside the taxonomy. Next step: add an embedding model (e.g. `sentence-transformers`) to match unseen skills and paraphrases.
- Plain-text input only. Next step: PDF/DOCX CV parsing.
- The evaluation set is small and synthetic. Next step: evaluate on a public, labelled resume-job dataset and report the results next to these.
- Weights are hand-set. With a larger labelled dataset they could be learned and calibrated.
- Track experiments with MLflow when tuning weights.

## What I learned

See [docs/LEARNING.md](docs/LEARNING.md) for an explanation of how every part works, why each tool was chosen, and interview questions about this project.

## License

[MIT](LICENSE)
